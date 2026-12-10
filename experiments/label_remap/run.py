"""Run the label-remapping development probe and save prompt- and family-level data."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np

from design import CATEGORIES, LETTERS, make_families, validated_prompts


class LexicalEncoder:
    def __init__(self, texts):
        tokens = [set(self.tokens(text)) for text in texts]
        counts = Counter(token for document in tokens for token in document)
        self.idf = {token: np.log((1 + len(tokens)) / (1 + count)) + 1
                    for token, count in counts.items()}
        self.vocab = {term: i for i, term in enumerate(sorted(self.idf))}

    @staticmethod
    def tokens(text):
        terms = re.findall(r"\w+", text.lower())
        return terms + [" ".join(pair) for pair in zip(terms, terms[1:])]

    def encode(self, texts):
        matrix = np.zeros((len(texts), len(self.vocab)))
        for i, text in enumerate(texts):
            for term, count in Counter(self.tokens(text)).items():
                matrix[i, self.vocab[term]] = count * self.idf[term]
        return {"tfidf_word_1_2gram": matrix / np.linalg.norm(matrix, axis=1, keepdims=True)}, []


class DecoderEncoder:
    def __init__(self, args):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.args = args
        torch.set_num_threads(args.threads)
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=dtype, local_files_only=args.local_files_only, attn_implementation="sdpa",
        ).to(args.device).eval()
        self.backbone = self.model.base_model
        layers = self.backbone.layers
        start = (3 * len(layers)) // 4
        self.layers = list(range(start, len(layers)))
        self.pooled = {}
        for index in self.layers:
            layers[index].self_attn.v_proj.register_forward_hook(self.capture_value(index))
        last = layers[-1]
        last.input_layernorm.register_forward_pre_hook(
            lambda _module, inputs: self.capture("last_block_input", inputs[0])
        )
        last.self_attn.o_proj.register_forward_hook(
            lambda _module, _inputs, output: self.capture("last_block_attention", output)
        )

    def capture_value(self, index):
        def hook(_module, _inputs, output):
            mean, last = self.pool(output)
            self.pooled[f"v{index}_mean"] = mean
            if index == self.layers[-1]:
                self.pooled["last_block_value_last"] = last
                self.pooled["last_block_value_mean"] = mean
        return hook

    def capture(self, name, hidden):
        self.pooled[f"{name}_mean"], self.pooled[f"{name}_last"] = self.pool(hidden)

    def pool(self, hidden):
        hidden = hidden.float()
        mask = self.mask.unsqueeze(-1)
        mean = (hidden * mask).sum(dim=1) / self.lengths.unsqueeze(-1)
        last = hidden[self.rows, self.lengths - 1]
        return mean, last

    def continuation_ids(self, text, prefix):
        ids = []
        for letter in LETTERS:
            full = self.tokenizer.encode(f"{text} {letter}")
            if full[:-1] != prefix or len(full) != len(prefix) + 1:
                raise ValueError(f"Expected a prefix-preserving one-token continuation for {letter}")
            ids.append(full[-1])
        if len(set(ids)) != 4:
            raise ValueError("Answer token IDs must be distinct")
        return ids

    def encode(self, texts):
        torch = self.torch
        vectors = defaultdict(list)
        behavior = []
        for start in range(0, len(texts), self.args.batch):
            batch = texts[start:start + self.args.batch]
            padded = self.tokenizer(batch, padding=True, return_tensors="pt").to(self.args.device)
            self.mask = padded.attention_mask
            self.lengths = self.mask.sum(dim=1)
            self.rows = torch.arange(len(batch), device=self.args.device)
            prefixes = [padded.input_ids[i, :length].tolist()
                        for i, length in enumerate(self.lengths.tolist())]
            ids = [self.continuation_ids(text, prefix) for text, prefix in zip(batch, prefixes)]
            with torch.inference_mode():
                self.pooled.clear()
                hidden = self.backbone(**padded, use_cache=False).last_hidden_state
                self.capture("final_hidden", hidden)
                self.pooled["value_top_quarter_mean"] = torch.stack(
                    [self.pooled.pop(f"v{i}_mean") for i in self.layers]
                ).mean(dim=0)
                for name, tensor in self.pooled.items():
                    vectors[name].append(torch.nn.functional.normalize(tensor, dim=-1).cpu().numpy())
                logits = self.model.get_output_embeddings()(hidden[self.rows, self.lengths - 1]).float()
                candidate_logits = logits.gather(1, torch.tensor(ids, device=logits.device))
                full_probs = (candidate_logits - logits.logsumexp(1, keepdim=True)).exp().tolist()
                candidate_probs = candidate_logits.softmax(1).tolist()
                greedy = self.tokenizer.batch_decode(logits.argmax(1).unsqueeze(1).tolist())
            for length, token_ids, probs, closed, raw in zip(
                self.lengths.tolist(), ids, full_probs, candidate_probs, greedy
            ):
                behavior.append({
                    "token_count": length,
                    "answer_token_ids": token_ids,
                    "full_vocab_probs": probs,
                    "candidate_probs": closed,
                    "candidate_prediction": LETTERS[int(np.argmax(closed))],
                    "greedy_token": raw,
                })
        return {name: np.concatenate(parts) for name, parts in vectors.items()}, behavior


def score_family(prompts, contrasts, vectors, behavior):
    index = {condition: i for i, condition in enumerate(prompts)}
    metrics = defaultdict(list)
    if behavior:
        for condition, (_, gold) in prompts.items():
            row = behavior[index[condition]]
            greedy = row["greedy_token"].strip()
            metrics["behavior_candidate_accuracy"].append(row["candidate_prediction"] == gold)
            metrics["behavior_greedy_letter_rate"].append(greedy in tuple(LETTERS))
            metrics["behavior_greedy_accuracy"].append(greedy == gold)
            metrics["behavior_gold_candidate_prob"].append(row["candidate_probs"][LETTERS.index(gold)])
            metrics["behavior_gold_full_prob"].append(row["full_vocab_probs"][LETTERS.index(gold)])
    for kind, anchor, variant, control in contrasts:
        a, b = index[anchor], index[variant]
        c = index[control] if control is not None else None
        if behavior and kind == "swap":
            metrics["behavior_both_correct_gold_swap"].append(all(
                behavior[i]["candidate_prediction"] == prompts[key][1]
                for i, key in ((a, anchor), (b, variant))
            ))
        for name, matrix in vectors.items():
            ab = float(matrix[a] @ matrix[b])
            prefix = f"{name}/{kind}"
            if kind == "position":
                metrics[prefix + "/drift"].append(1 - ab)
                continue
            ac = float(matrix[a] @ matrix[c])
            if kind == "swap":
                metrics[prefix + "/gold_drift"].append(1 - ab)
                metrics[prefix + "/control_drift"].append(1 - ac)
                metrics[prefix + "/excess"].append(ac - ab)
            else:
                margin = ab - ac
                metrics[prefix + "/margin"].append(margin)
                metrics[prefix + "/accuracy"].append(
                    0.5 if abs(margin) <= 1e-7 else float(margin > 0)
                )
    return {name: float(np.mean(values)) for name, values in metrics.items()}


def summarize(rows, seed):
    rng = np.random.default_rng(seed)
    categories = sorted({row["category"] for row in rows})
    groups = [[row for row in rows if row["category"] == cat] for cat in categories]
    can_resample = all(len(group) >= 2 for group in groups)
    draws = [rng.integers(len(group), size=(5000, len(group))) for group in groups] if can_resample else []
    summary = {}
    for key in sorted(rows[0]["metrics"]):
        values = [np.array([row["metrics"][key] for row in group]) for group in groups]
        interval = None
        if can_resample:
            resamples = np.mean([val[idx].mean(axis=1) for val, idx in zip(values, draws)], axis=0)
            interval = np.quantile(resamples, [0.025, 0.975]).tolist()
        summary[key] = {
            "mean": float(np.mean([val.mean() for val in values])),
            "ci95": interval,
            "by_category": {cat: float(val.mean()) for cat, val in zip(categories, values)},
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scope", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--per-category", default=5, type=int)
    parser.add_argument("--style", choices=("mapping", "direct"), default="mapping")
    parser.add_argument("--balanced-wording", action="store_true",
                        help="Use the alternate wording for both candidates in each ranking.")
    parser.add_argument("--model", help="HF id or local checkpoint. With no model, run TF-IDF.")
    parser.add_argument("--local-files-only", action="store_true",
                        help="Only load checkpoints already present on disk.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", default=8, type=int)
    parser.add_argument("--threads", default=8, type=int)
    args = parser.parse_args()
    args.local_files_only = bool(getattr(args, 'local_files_only', False))
    if not 1 <= args.per_category <= 30 or args.batch < 1 or args.threads < 1:
        parser.error("per-category must be 1–30, and batch and threads must be positive")
    families = [f for f in make_families() if int(f.id.rsplit("-", 1)[-1]) < args.per_category]
    assert len(families) == len(CATEGORIES) * args.per_category
    assert len({f.context for f in families}) == len(families)
    prepared = [validated_prompts(f, args.scope, args.style, args.balanced_wording) for f in families]
    texts = [text for prompts, _ in prepared for text, _ in prompts.values()]
    args.out.mkdir(parents=True, exist_ok=False)
    config = vars(args) | {
        "out": str(args.out), "families": len(families), "conditions": len(texts),
        "unique_prompts": len(set(texts)),
    }
    config["dataset_sha256"] = hashlib.sha256("\0".join(texts).encode()).hexdigest()
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    encoder = DecoderEncoder(args) if args.model else LexicalEncoder(texts)
    if args.model:
        import transformers

        config["torch"] = encoder.torch.__version__
        config["transformers"] = transformers.__version__
        config["dtype"] = str(encoder.model.dtype)
        config["va_layers_zero_indexed"] = encoder.layers
        config["model_config_sha256"] = hashlib.sha256(
            (Path(args.model) / "config.json").read_bytes()
        ).hexdigest()
        (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        if args.batch >= 2:
            sample = min(texts, key=len)
            single, _ = encoder.encode([sample])
            batched, _ = encoder.encode([sample, max(texts, key=len)])
            for key in single:
                np.testing.assert_allclose(single[key][0], batched[key][0], atol=0.003, rtol=0)
    rows = []
    started = time.monotonic()
    with (args.out / "families.jsonl").open("w") as family_file, (
        args.out / "prompts.jsonl"
    ).open("w") as prompt_file:
        for family, (prompts, contrasts) in zip(families, prepared):
            unique = dict.fromkeys(text for text, _ in prompts.values())
            indices = {text: i for i, text in enumerate(unique)}
            order = [indices[text] for text, _ in prompts.values()]
            vectors, behavior = encoder.encode(list(unique))
            vectors = {name: matrix[order] for name, matrix in vectors.items()}
            if behavior:
                behavior = [behavior[i] for i in order]
            scores = score_family(prompts, contrasts, vectors, behavior)
            row = asdict(family) | {"metrics": scores}
            rows.append(row)
            print(json.dumps(row), file=family_file, flush=True)
            for i, (condition, (prompt, gold)) in enumerate(prompts.items()):
                item = {"family": family.id, "condition": condition._asdict(), "prompt": prompt,
                        "gold_letter": gold}
                print(json.dumps(item | (behavior[i] if behavior else {})), file=prompt_file)
            prompt_file.flush()
            print(f"{len(rows)}/{len(families)} {family.id} {time.monotonic() - started:.1f}s", flush=True)
    (args.out / "summary.json").write_text(json.dumps(summarize(rows, 20261210), indent=2) + "\n")


if __name__ == "__main__":
    main()
