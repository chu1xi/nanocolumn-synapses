"""Rebuild the main comparisons from archived runs, optionally checking fresh results."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "results"
SEEDS = list(range(3101, 3106))


def load(folder, name):
    return json.loads((folder / f"{name}.json").read_text(encoding="utf8"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def same(a, b, label):
    check(math.isclose(a, b, abs_tol=1e-5, rel_tol=1e-6), f"{label}: {a} vs {b}")


def evaluate(folder):
    summary = load(ARCHIVE, "summary")
    by_protocol = {
        "skew": load(folder, "final_results") + load(folder, "final_budget_results"),
        "balanced": load(folder, "balanced_results"),
    }
    intervention = load(
        folder if folder == ARCHIVE else folder / "data", "misalignment_results"
    )
    for protocol, runs in by_protocol.items():
        matched = {}
        print(protocol)
        for method in ("fixed", "nano", "budget", "independent"):
            group = sorted(
                (r for r in runs if r["method"] == method), key=lambda r: r["seed"]
            )
            check([r["seed"] for r in group] == SEEDS, method)
            scores = {}
            for metric in ("matched_acc", "uniform_acc", "reversed_acc"):
                values = [r[metric] for r in group]
                scores[metric] = mean(values)
                ref = summary[protocol][method][metric]
                same(mean(values), ref["mean"], method + " " + metric)
                same(stdev(values), ref["sd"], method + " SD")
            print(
                f"  {method:12s}  matched {scores['matched_acc']:.2f}  uniform {scores['uniform_acc']:.2f}  reversed {scores['reversed_acc']:.2f}"
            )
            matched[method] = [r["uniform_acc"] for r in group]
        diffs = [x - y for x, y in zip(matched["nano"], matched["budget"])]
        label = (
            "paired_balanced_advantage"
            if protocol == "balanced"
            else "paired_uniform_advantage"
        )
        same(mean(diffs), summary[label]["mean_pp"], "paired mean")
        print(f"  Position minus allocation on uniform test {mean(diffs):+.3f} pp")
        for delta in (0.0, 0.1, 0.2, 0.3):
            items = [r for r in intervention["rows"] if r["protocol"] == protocol]
            check(sorted(r["seed"] for r in items) == SEEDS, "intervention seeds")
            values = [
                v["acc"] for r in items for v in r["curve"] if v["delta"] == delta
            ]
            check(len(values) == len(SEEDS), "displacement grid")
            same(
                mean(values),
                summary["misalignment"][protocol][str(delta)]["mean"],
                "displacement",
            )


def check_rerun():
    folder = ROOT / "runs"
    check(
        load(folder, "validation_selected") == load(ARCHIVE, "validation_selected"),
        "learning rates",
    )
    check(load(folder / "data", "split") == load(ARCHIVE, "split"), "data partition")
    for stage in (
        "validation",
        "validation_budget",
        "final",
        "final_budget",
        "balanced",
    ):
        file = stage + "_results"
        old, new = load(ARCHIVE, file), load(folder, file)
        check(len(old) == len(new), file)
        for ref, run in zip(old, new):
            for key in ("method", "seed", "lr", "epochs", "n_train", "parameters"):
                check(ref[key] == run[key], file + " " + key)
            for key in (
                "val_ce",
                "val_acc",
                "matched_acc",
                "uniform_acc",
                "reversed_acc",
                "matched_ce",
                "reversed_ce",
            ):
                if key in ref:
                    same(ref[key], run[key], file + " " + key)
            for x, y in zip(
                ref.get("release_scan", []), run.get("release_scan", []), strict=True
            ):
                for field in ("rho", "acc", "ce"):
                    same(x[field], y[field], file + " release_scan")
        print(f"{stage}  {len(old)} runs checked")
    evaluate(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Compare runs/ and results/ after all training and displacement stages.",
    )
    args = parser.parse_args()
    if args.rerun:
        check_rerun()
    else:
        evaluate(ARCHIVE)
