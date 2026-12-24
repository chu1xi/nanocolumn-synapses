"""Post-training coordinate intervention; no retraining or task retuning.

The grid and the displayed intervention (delta=.2) are fixed before running.
Each connection's three clusters move together by +delta or -delta, selected
once with an independent seeded stream. Release positions, mass and all
trained parameters remain unchanged. Delta is dimensionless, not nanometres.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from experiment import (
    Network,
    dataset,
    evaluate,
    RELEASE,
    RANGE,
    WIDTH,
    GAIN,
    M,
    HIDDEN,
)


class DisplacedNetwork(Network):
    def geometry(self):
        pos = RANGE * self.location.tanh() + getattr(self, "displacement", 0.0)
        distance = RELEASE.view(1, 1, M, 1) - pos.unsqueeze(-2)
        return GAIN * torch.exp(-0.5 * (distance / WIDTH) ** 2).mean(-1)


def main():
    root = Path(__file__).resolve().parent / "runs"
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, default=root / "data")
    args = parser.parse_args()
    data, _ = dataset()
    grid = [0.0, 0.1, 0.2, 0.3]
    rows = []
    errors = []
    for protocol in ["skew", "balanced"]:
        source = root / (
            "final_results.json" if protocol == "skew" else "balanced_results.json"
        )
        reference = {
            r["seed"]: r["matched_acc"]
            for r in json.loads(source.read_text())
            if r["method"] == "nano"
        }
        probs = (
            torch.tensor([0.8, 0.1, 0.1]) if protocol == "skew" else torch.ones(3) / 3
        )
        for seed in range(3101, 3106):
            prefix = "balanced_" if protocol == "balanced" else ""
            model = DisplacedNetwork("nano", seed)
            original = torch.load(
                args.checkpoints / f"{prefix}nano_s{seed}.pt",
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(original)
            model.eval()
            rng = np.random.default_rng(seed + 60000)
            direction = torch.tensor(
                rng.choice([-1.0, 1.0], (HIDDEN, 64, 1)), dtype=torch.float32
            )
            curve = []
            for delta in grid:
                model.displacement = delta * direction
                accuracy, ce = evaluate(model, data[2], probs, 19379, repeats=16)
                curve.append({"delta": delta, "acc": accuracy, "ce": ce})
            errors.append(abs(curve[0]["acc"] - reference[seed]))
            assert all(
                torch.equal(value, original[name])
                for name, value in model.state_dict().items()
            )
            rows.append({"protocol": protocol, "seed": seed, "curve": curve})
    assert max(errors) < 1e-5, errors
    output = {
        "design": {
            "delta_grid": grid,
            "main_table_delta": 0.2,
            "repeats": 16,
            "direction_seed_offset": 60000,
            "shared_shift_within_connection": True,
            "no_retraining": True,
            "mass_per_connection": 1.0,
            "no_coordinate_clipping": True,
        },
        "zero_shift_reproduction_max_error_pp": max(errors),
        "rows": rows,
    }
    (root / "data" / "misalignment_results.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    for protocol in ["skew", "balanced"]:
        a = np.array(
            [[p["acc"] for p in r["curve"]] for r in rows if r["protocol"] == protocol]
        )
        print(
            protocol,
            {
                "mean": a.mean(0).tolist(),
                "sd": a.std(0, ddof=1).tolist(),
                "paired_drop_at_02": (a[:, 0] - a[:, 2]).tolist(),
            },
            flush=True,
        )
    print("zero_shift_max_error_pp", max(errors), flush=True)


if __name__ == "__main__":
    main()
