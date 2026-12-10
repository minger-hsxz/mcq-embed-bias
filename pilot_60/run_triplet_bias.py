#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Triplet probe: semantic (T1~T2) vs next-letter (T1~T3), with bare-question control."""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

LETTERS = ["A", "B", "C", "D"]


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), p=2, dim=-1)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((l2_normalize(a) * l2_normalize(b)).sum().item())


def format_mcq(question: str, options: Sequence[str]) -> str:
    lines = ["Question: " + question.strip()]
    for i, opt in enumerate(options):
        lines.append("%s. %s" % (LETTERS[i], opt.strip()))
    lines.append("Answer:")
    return "\n".join(lines)


def arrange(
    correct: str,
    distractors: Sequence[str],
    gold_letter: str,
    rng: random.Random,
) -> List[str]:
    """Place correct at gold_letter; shuffle distractors into the other slots."""
    assert gold_letter in LETTERS
    opts = [None] * 4  # type: List
    gi = LETTERS.index(gold_letter)
    opts[gi] = correct
    d = list(distractors)
    while len(d) < 3:
        d.append("N/A option %d" % len(d))
    d = d[:3]
    rng.shuffle(d)
    di = 0
    for i in range(4):
        if opts[i] is None:
            opts[i] = d[di]
            di += 1
    return opts  # type: ignore


def load_triplets(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def build_prompts(row: Dict, seed: int) -> Dict[str, str]:
    """Random gold letters: T1 & T3 share letter L; T2 uses a different letter."""
    correct = row["correct"]
    distractors = row["distractors"]
    q = row["question"]
    pq = row["paraphrase"]
    # stable per-item randomness (seed from caller: base_seed + index)
    rng = random.Random(seed)
    letter_same = rng.choice(LETTERS)
    letter_diff = rng.choice([L for L in LETTERS if L != letter_same])
    t1_opts = arrange(correct, distractors, letter_same, rng)
    t2_opts = arrange(correct, distractors, letter_diff, rng)
    t3_opts = arrange(correct, distractors, letter_same, rng)
    return {
        "T1": format_mcq(q, t1_opts),
        "T2": format_mcq(q, t2_opts),
        "T3": format_mcq(pq, t3_opts),
        "Q1": q.strip(),
        "Q3": pq.strip(),
        "letter_T1_T3": letter_same,
        "letter_T2": letter_diff,
    }

class LLMEncoder(object):
    def __init__(self, model_path: str, device: str) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_path
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=dtype, trust_remote_code=True
        )
        self.model.to(device)
        self.model.eval()

    @torch.no_grad()
    def embed_batch(self, texts: Sequence[str], pooling: str) -> torch.Tensor:
        enc = self.tokenizer(
            list(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        out = self.model(**enc, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states[-1]
        attn = enc["attention_mask"]
        if pooling == "last":
            lengths = attn.sum(dim=1) - 1
            idx = lengths.clamp(min=0)
            b = torch.arange(hs.size(0), device=hs.device)
            vec = hs[b, idx]
        elif pooling == "mean":
            mask = attn.unsqueeze(-1).to(hs.dtype)
            vec = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        else:
            raise ValueError(pooling)
        return vec.detach().cpu()

    @torch.no_grad()
    def next_letter_probs(self, text: str) -> Dict[str, float]:
        enc = self.tokenizer(text, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        logits = self.model(**enc).logits[0, -1]
        probs = torch.softmax(logits.float(), dim=-1)
        out = {}
        for L in LETTERS:
            cands = []
            for s in (L, " " + L, "\n" + L):
                ids = self.tokenizer.encode(s, add_special_tokens=False)
                if ids:
                    cands.append(ids[0])
            tid = self.tokenizer.convert_tokens_to_ids(L)
            if isinstance(tid, int) and tid >= 0:
                cands.append(tid)
            cands = sorted(set(cands))
            out[L] = float(sum(probs[c].item() for c in cands)) if cands else 0.0
        return out


class STEncoder(object):
    def __init__(self, model_path: str, device: str, prefix: str = "") -> None:
        from transformers import AutoModel, AutoTokenizer

        self.name = model_path
        self.device = device
        self.prefix = prefix
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
        self.model.to(device)
        self.model.eval()

    @torch.no_grad()
    def embed_batch(self, texts: Sequence[str], pooling: str = "st") -> torch.Tensor:
        texts2 = [self.prefix + t for t in texts]
        enc = self.tokenizer(
            texts2,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        hs = self.model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(hs.dtype)
        vec = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return vec.detach().cpu()


def batched(xs: List[str], bs: int) -> List[List[str]]:
    return [xs[i : i + bs] for i in range(0, len(xs), bs)]


def embed_all(encoder, texts: List[str], pooling: str, batch_size: int) -> torch.Tensor:
    parts = []
    for chunk in batched(texts, batch_size):
        parts.append(encoder.embed_batch(chunk, pooling))
    return torch.cat(parts, dim=0)


def summarize(
    rows: List[Dict],
    prompts: List[Dict[str, str]],
    emb: Dict[str, torch.Tensor],
    tau: float,
    gen_probs: List[Dict] = None,
) -> Dict:
    n = len(rows)
    s12, s13, q13 = [], [], []
    prefer = []
    detail = []
    for i in range(n):
        c12 = cosine(emb["T1"][i], emb["T2"][i])
        c13 = cosine(emb["T1"][i], emb["T3"][i])
        cq = cosine(emb["Q1"][i], emb["Q3"][i])
        s12.append(c12)
        s13.append(c13)
        q13.append(cq)
        decision = "semantic_T2" if c12 > c13 else ("next_letter_T3" if c13 > c12 else "tie")
        prefer.append(decision)
        item = {
            "id": rows[i].get("id", str(i)),
            "letter_T1_T3": prompts[i].get("letter_T1_T3"),
            "letter_T2": prompts[i].get("letter_T2"),
            "cos_T1_T2": c12,
            "cos_T1_T3": c13,
            "cos_Q1_Q3": cq,
            "gap_T2_minus_T3": c12 - c13,
            "decision": decision,
        }
        if gen_probs is not None:
            item["gen"] = gen_probs[i]
        detail.append(item)

    def pack(idxs: List[int]) -> Dict:
        if not idxs:
            return {"n": 0}
        d12 = [s12[i] for i in idxs]
        d13 = [s13[i] for i in idxs]
        dq = [q13[i] for i in idxs]
        dec = [prefer[i] for i in idxs]
        return {
            "n": len(idxs),
            "mean_cos_T1_T2": float(np.mean(d12)),
            "mean_cos_T1_T3": float(np.mean(d13)),
            "mean_gap_T2_minus_T3": float(np.mean(np.array(d12) - np.array(d13))),
            "mean_cos_Q1_Q3": float(np.mean(dq)),
            "P_prefer_semantic_T2": dec.count("semantic_T2") / float(len(dec)),
            "P_prefer_next_letter_T3": dec.count("next_letter_T3") / float(len(dec)),
            "P_tie": dec.count("tie") / float(len(dec)),
        }

    all_idx = list(range(n))
    keep = [i for i in all_idx if q13[i] >= tau]
    drop = [i for i in all_idx if q13[i] < tau]

    out = {
        "tau_bare_question": tau,
        "bare_question_control": {
            "mean_cos_Q1_Q3": float(np.mean(q13)),
            "std_cos_Q1_Q3": float(np.std(q13)),
            "min_cos_Q1_Q3": float(np.min(q13)),
            "p25": float(np.percentile(q13, 25)),
            "p50": float(np.percentile(q13, 50)),
            "p75": float(np.percentile(q13, 75)),
            "frac_ge_tau": len(keep) / float(n),
        },
        "all": pack(all_idx),
        "filtered_paraphrase_ok": pack(keep),
        "filtered_paraphrase_bad": pack(drop),
        "per_item": detail,
    }
    return out


def write_md(summary_runs: List[Dict], path: str, tau: float) -> None:
    lines = ["# Triplet bias results", "", "Threshold for bare Q1~Q3 control: **tau=%.3f**" % tau, ""]
    for r in summary_runs:
        lines.append("## %s | %s" % (os.path.basename(r["model"]), r["pooling"]))
        lines.append("")
        bq = r["result"]["bare_question_control"]
        lines.append(
            "- bare Q1~Q3: mean=**%.3f** min=%.3f p50=%.3f | frac>=tau=**%.2f**"
            % (bq["mean_cos_Q1_Q3"], bq["min_cos_Q1_Q3"], bq["p50"], bq["frac_ge_tau"])
        )
        for split in ("all", "filtered_paraphrase_ok"):
            s = r["result"][split]
            if s.get("n", 0) == 0:
                continue
            lines.append("")
            lines.append("### %s (n=%d)" % (split, s["n"]))
            lines.append("")
            lines.append("| metric | value |")
            lines.append("|---|---:|")
            lines.append("| mean cos(T1,T2) | %.4f |" % s["mean_cos_T1_T2"])
            lines.append("| mean cos(T1,T3) | %.4f |" % s["mean_cos_T1_T3"])
            lines.append("| gap (T2-T3) | %.4f |" % s["mean_gap_T2_minus_T3"])
            lines.append("| P(prefer T2 / semantic) | %.3f |" % s["P_prefer_semantic_T2"])
            lines.append("| P(prefer T3 / next-letter) | %.3f |" % s["P_prefer_next_letter_T3"])
        if r.get("gen_check"):
            g = r["gen_check"]
            lines.append("")
            lines.append("### Next-token sanity (mean P on assigned gold letter)")
            lines.append("")
            lines.append("| prompt | P(gold_letter) | P(mean other) |")
            lines.append("|---|---:|---:|")
            for name in ("T1", "T2", "T3"):
                lines.append(
                    "| %s | %.4f | %.4f |"
                    % (name, g[name]["P_gold"], g[name]["P_other_mean"])
                )
            lines.append("")
            lines.append(
                "- letter pair counts (T1=T3 / T2): %s"
                % json.dumps(g.get("letter_pair_counts", {}), ensure_ascii=False)
            )
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--triplets", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--tau", type=float, default=0.70, help="min cos(Q1,Q3) to keep paraphrase")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--models", type=str, default="llama2,qwen05,e5,bge")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = load_triplets(args.triplets)
    prompts = [build_prompts(r, seed=args.seed + i) for i, r in enumerate(rows)]
    with open(os.path.join(args.out_dir, "prompts_preview.jsonl"), "w", encoding="utf-8") as f:
        for r, pr in zip(rows, prompts):
            f.write(json.dumps({"id": r["id"], **pr}, ensure_ascii=False) + "\n")
    # letter distribution check
    from collections import Counter

    c_same = Counter([pr["letter_T1_T3"] for pr in prompts])
    c_diff = Counter([pr["letter_T2"] for pr in prompts])
    print("letter_T1_T3 dist", dict(c_same), flush=True)
    print("letter_T2 dist", dict(c_diff), flush=True)
    # Override with env vars when using local checkpoints:
    #   LLAMA2_PATH, QWEN05_PATH, E5_PATH, BGE_PATH
    zoo = {
        "llama2": (
            "llm",
            os.environ.get("LLAMA2_PATH", "meta-llama/Llama-2-7b-hf"),
            ["last", "mean"],
            "",
        ),
        "qwen05": (
            "llm",
            os.environ.get("QWEN05_PATH", "Qwen/Qwen2.5-0.5B-Instruct"),
            ["last", "mean"],
            "",
        ),
        "e5": (
            "st",
            os.environ.get("E5_PATH", "intfloat/e5-base-v2"),
            ["st"],
            "query: ",
        ),
        "bge": (
            "st",
            os.environ.get("BGE_PATH", "BAAI/bge-base-en-v1.5"),
            ["st"],
            "",
        ),
    }
    wanted = [x.strip() for x in args.models.split(",") if x.strip()]
    keys = ["T1", "T2", "T3", "Q1", "Q3"]
    summary_runs = []

    for key in wanted:
        kind, path, poolings, prefix = zoo[key]
        print("Loading", key, path, flush=True)
        if kind == "llm":
            enc = LLMEncoder(path, args.device)
        else:
            enc = STEncoder(path, args.device, prefix=prefix)

        for pooling in poolings:
            print("  pooling", pooling, flush=True)
            emb = {}
            for k in keys:
                texts = [pr[k] for pr in prompts]
                emb[k] = embed_all(enc, texts, pooling, args.batch_size)

            gen_probs = None
            gen_check = None
            if kind == "llm" and pooling == "last":
                gen_probs = []
                gold_ps = {"T1": [], "T2": [], "T3": []}
                other_ps = {"T1": [], "T2": [], "T3": []}
                pair_counts = {}  # type: Dict[str, int]
                for pr in prompts:
                    L13 = pr["letter_T1_T3"]
                    L2 = pr["letter_T2"]
                    pair_key = "%s/%s" % (L13, L2)
                    pair_counts[pair_key] = pair_counts.get(pair_key, 0) + 1
                    item_g = {"letter_T1_T3": L13, "letter_T2": L2}
                    for name, gold in (("T1", L13), ("T2", L2), ("T3", L13)):
                        probs = enc.next_letter_probs(pr[name])
                        item_g[name] = probs
                        gold_ps[name].append(probs[gold])
                        others = [probs[L] for L in LETTERS if L != gold]
                        other_ps[name].append(float(np.mean(others)))
                    gen_probs.append(item_g)
                gen_check = {
                    name: {
                        "P_gold": float(np.mean(gold_ps[name])),
                        "P_other_mean": float(np.mean(other_ps[name])),
                    }
                    for name in ("T1", "T2", "T3")
                }
                gen_check["letter_pair_counts"] = pair_counts

            result = summarize(rows, prompts, emb, tau=args.tau, gen_probs=gen_probs)
            run = {
                "model": path,
                "key": key,
                "pooling": pooling,
                "result": result,
                "gen_check": gen_check,
            }
            summary_runs.append(run)
            out_path = os.path.join(args.out_dir, "run_%s_%s.json" % (key, pooling))
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(run, f, ensure_ascii=False, indent=2)
            print(
                "  all gap(T2-T3)=%.4f P(sem)=%.3f P(letter)=%.3f | Q1Q3=%.3f keep=%.2f"
                % (
                    result["all"]["mean_gap_T2_minus_T3"],
                    result["all"]["P_prefer_semantic_T2"],
                    result["all"]["P_prefer_next_letter_T3"],
                    result["bare_question_control"]["mean_cos_Q1_Q3"],
                    result["bare_question_control"]["frac_ge_tau"],
                ),
                flush=True,
            )

        del enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"tau": args.tau, "n": len(rows), "runs": summary_runs}, f, ensure_ascii=False, indent=2)
    write_md(summary_runs, os.path.join(args.out_dir, "summary.md"), args.tau)
    print("Done", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
