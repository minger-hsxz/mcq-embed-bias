"""Paired development-run comparisons and answer-content consistency."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from design import Condition, LETTERS, comparisons, make_families, mapping_for, render
from run import summarize


READOUTS = ("final_hidden_last", "final_hidden_mean", "last_block_value_last",
            "last_block_value_mean", "last_block_attention_last", "value_top_quarter_mean")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def content_probs(family, condition, row):
    labels = mapping_for(family, condition)
    return np.array([row["candidate_probs"][LETTERS.index(letter)] for letter in labels])


def js_divergence(p, q):
    mid = (p + q) / 2
    p, q, mid = [np.clip(arr, np.finfo(float).tiny, 1) for arr in (p, q, mid)]
    return float(0.5 * (p @ np.log2(p / mid) + q @ np.log2(q / mid)))


def behavior_by_family(path, families):
    config = json.loads((path / "config.json").read_text())
    rows = defaultdict(dict)
    for row in read_rows(path / "prompts.jsonl"):
        condition = Condition(**row["condition"])
        family = families[row["family"]]
        assert (row["prompt"], row["gold_letter"]) == render(family, condition, config["style"])
        rows[family.id][condition] = row
    behavior = {}
    for fid, records in rows.items():
        family = families[fid]
        scores = defaultdict(list)
        for kind, a, g, d in comparisons(family, config["scope"]):
            if kind != "swap":
                continue
            anchor = records[a]
            for label, variant in (("gold_swap", g), ("distractor_swap", d)):
                changed = records[variant]
                p = content_probs(family, a, anchor)
                q = content_probs(family, variant, changed)
                scores[f"{label}/js_content_bits"].append(js_divergence(p, q))
                scores[f"{label}/content_choice_flip"].append(
                    mapping_for(family, a).index(anchor["candidate_prediction"])
                    != mapping_for(family, variant).index(changed["candidate_prediction"])
                )
                scores[f"{label}/same_symbol"].append(
                    anchor["candidate_prediction"] == changed["candidate_prediction"]
                )
                scores[f"{label}/both_correct"].append(
                    anchor["candidate_prediction"] == anchor["gold_letter"]
                    and changed["candidate_prediction"] == changed["gold_letter"]
                )
        behavior[fid] = {k: float(np.mean(v)) for k, v in scores.items()}
    return behavior


def load_run(path, families):
    config = json.loads((path / "config.json").read_text())
    if not (path / "summary.json").is_file():
        raise ValueError(f"Run has not finished: {path}")
    rows = {row["id"]: row for row in read_rows(path / "families.jsonl")}
    behavior = behavior_by_family(path, families)
    if len(rows) != config["families"] or rows.keys() != behavior.keys():
        raise ValueError(f"Family and prediction records do not match: {path}")
    for fid, metrics in behavior.items():
        rows[fid]["metrics"].update(metrics)
    return rows


def paired_comparison(a, b):
    matched = sorted(a.keys() & b.keys())
    if not matched:
        raise ValueError("No matched families")
    rows = []
    for fid in matched:
        assert a[fid]["category"] == b[fid]["category"]
        a_metrics, b_metrics = a[fid]["metrics"], b[fid]["metrics"]
        rows.append({
            "category": a[fid]["category"],
            "metrics": {k: b_metrics[k] - a_metrics[k] for k in a_metrics.keys() & b_metrics.keys()},
        })
    return {
        "families": len(matched),
        "left": summarize([a[fid] for fid in matched], 20261210),
        "right": summarize([b[fid] for fid in matched], 20261210),
        "right_minus_left": summarize(rows, 20261210),
    }


def summarize_run(rows):
    contrasts = []
    for row in rows.values():
        m = row["metrics"]
        diff = {}
        for readout in READOUTS:
            for metric in ("swap/excess", "ranking/accuracy", "ranking/margin"):
                diff[f"{readout}_minus_HS_last/{metric}"] = (
                    m[f"{readout}/{metric}"] - m[f"final_hidden_last/{metric}"]
                )
            diff[f"{readout}/remap_minus_fixed/accuracy"] = (
                m[f"{readout}/ranking/accuracy"] - m[f"{readout}/ranking_no_remap/accuracy"]
            )
        for metric in ("js_content_bits", "content_choice_flip", "both_correct"):
            diff[f"gold_minus_distractor/{metric}"] = (
                m[f"gold_swap/{metric}"] - m[f"distractor_swap/{metric}"]
            )
        contrasts.append({"category": row["category"], "metrics": diff})
    return {
        "families": len(rows),
        "summary": summarize(list(rows.values()), 20261210),
        "paired_readout_differences": summarize(contrasts, 20261210),
        "without_arrival": summarize(
            [row for row in rows.values() if row["category"] != "arrival"], 20261210
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Completed model runs; first is comparison anchor")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    families = {f.id: f for f in make_families()}
    runs = {p.name: load_run(p, families) for p in args.runs}
    baseline = args.runs[0].name
    result = {
        "runs": {name: summarize_run(rows) for name, rows in runs.items()},
        "paired_vs": baseline,
        "paired_comparisons": {
            name: paired_comparison(runs[baseline], rows) for name, rows in runs.items()
            if name != baseline
        },
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
