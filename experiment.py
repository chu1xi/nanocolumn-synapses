"""Nanocolumn-inspired stochastic synapses: pilot and held-out experiments.

The geometry is an algorithmic abstraction, not a molecular simulation.
No free multiplicative weight is learned on top of receptor alignment.
The independent-site baseline matches the number of trainable parameters,
the initial site responses, signs, release draws, data order and optimizer.
"""

from __future__ import annotations
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent / "runs"
M = 3
RELEASE = torch.tensor([-0.6, 0.0, 0.6])
WIDTH = 0.35
RANGE = 1.2
HIDDEN = 48
GAIN = 4.0 / math.sqrt(64)


class Network(nn.Module):
    def __init__(self, method: str, seed: int):
        super().__init__()
        self.method = method
        rng = np.random.default_rng(seed)
        # Same fixed sign and initial transfer function for both mechanisms.
        self.register_buffer(
            "sign",
            torch.tensor(rng.choice([-1.0, 1.0], (HIDDEN, 64)), dtype=torch.float32),
        )
        pos = rng.uniform(-0.9, 0.9, (HIDDEN, 64, M)).astype("float32")
        z = torch.tensor(np.arctanh(pos / RANGE))
        self.location = nn.Parameter(z, requires_grad=method not in ["fixed"])
        with torch.no_grad():
            response = self.geometry()
        if method == "independent":
            self.amplitude = nn.Parameter(
                torch.logit((response / GAIN).clamp(1e-5, 1 - 1e-5))
            )
            self.location.requires_grad_(False)
        if method == "budget":
            # Same receptor budget, site kernel, initial locations and response.
            # Only the allocation among the original receptor locations can change.
            self.allocation = nn.Parameter(torch.zeros(HIDDEN, 64, M))
            self.location.requires_grad_(False)
        if method == "scalar":
            self.scalar = nn.Parameter(self.sign * response.mean(-1))
            self.location.requires_grad_(False)
        self.bias = nn.Parameter(torch.zeros(HIDDEN))
        self.out = nn.Linear(HIDDEN, 10)
        torch.manual_seed(seed + 9000)
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def geometry(self):
        # [hidden,input,release,receptor]. Total receptor mass is fixed at 1.
        pos = RANGE * self.location.tanh()
        distance = RELEASE.view(1, 1, M, 1) - pos.unsqueeze(-2)
        return GAIN * torch.exp(-0.5 * (distance / WIDTH) ** 2).mean(-1)

    def sites(self):
        if self.method == "independent":
            return GAIN * self.amplitude.sigmoid()
        if self.method == "budget":
            pos = RANGE * self.location.tanh()
            distance = RELEASE.view(1, 1, M, 1) - pos.unsqueeze(-2)
            kernel = torch.exp(-0.5 * (distance / WIDTH) ** 2)
            return GAIN * (kernel * self.allocation.softmax(-1).unsqueeze(-2)).sum(-1)
        return self.geometry()

    def forward(self, x, probabilities=None, generator=None):
        if self.method == "scalar":
            hidden = x @ self.scalar.T + self.bias
        else:
            sites = self.sites() * self.sign.unsqueeze(-1)
            if probabilities is None or self.method == "mean":
                probs = torch.ones(M) / M if probabilities is None else probabilities
                hidden = x @ (sites * probs).sum(-1).T + self.bias
            else:
                # Each example and connection independently selects a release site.
                u = torch.rand((len(x), HIDDEN, 64), generator=generator)
                cdf = probabilities.cumsum(0)
                index = (
                    (u.unsqueeze(-1) > cdf.view(1, 1, 1, M)).sum(-1).clamp_max(M - 1)
                )
                selected = torch.gather(
                    sites.unsqueeze(0).expand(len(x), -1, -1, -1),
                    -1,
                    index.unsqueeze(-1),
                ).squeeze(-1)
                hidden = (selected * x.unsqueeze(1)).sum(-1) + self.bias
        return self.out(torch.tanh(hidden))


def dataset(n_train=800):
    data = load_digits()
    ids = np.arange(len(data.target))
    pool, test = train_test_split(
        ids, test_size=0.25, random_state=721, stratify=data.target
    )
    train, valid = train_test_split(
        pool, test_size=300, random_state=722, stratify=data.target[pool]
    )
    if n_train < len(train):
        train, _ = train_test_split(
            train, train_size=n_train, random_state=723, stratify=data.target[train]
        )
    # Centered firing-rate deviations; statistics only use the training split.
    mu = (data.data[train] / 16).mean(0)
    x = torch.tensor(data.data / 16 - mu, dtype=torch.float32)
    y = torch.tensor(data.target, dtype=torch.long)
    return [(x[k], y[k]) for k in [train, valid, test]], {
        "train": train.tolist(),
        "validation": valid.tolist(),
        "test": test.tolist(),
    }


def evaluate(model, data, probs, seed, repeats=8):
    x, y = data
    acc, losses = [], []
    with torch.no_grad():
        for r in range(
            repeats
            if probs is not None and model.method not in ["scalar", "mean"]
            else 1
        ):
            generator = torch.Generator().manual_seed(seed + 100003 * r)
            predictions = []
            for i in range(0, len(y), 128):
                predictions.append(model(x[i : i + 128], probs, generator))
            logits = torch.cat(predictions)
            acc.append((logits.argmax(-1) == y).float().mean().item() * 100)
            losses.append(nn.functional.cross_entropy(logits, y).item())
    return float(np.mean(acc)), float(np.mean(losses))


def run(method, seed, lr, epochs=50, n_train=800, final=False, protocol="skew"):
    data, split = dataset(n_train)
    model = Network(method, seed)
    parameters = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(parameters, lr=lr)
    rng = np.random.default_rng(seed + 100)
    generator = torch.Generator().manual_seed(seed + 200)
    train_probs = (
        torch.ones(3) / 3 if protocol == "balanced" else torch.tensor([0.8, 0.1, 0.1])
    )
    trajectory = []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(data[0][1]))
        for i in range(0, len(order), 64):
            k = order[i : i + 64]
            x, y = data[0][0][k], data[0][1][k]
            opt.zero_grad()
            logits = model(x, train_probs, generator)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            opt.step()
        if (epoch + 1) % 10 == 0 or epoch == 0:
            model.eval()
            a, l = evaluate(model, data[1], train_probs, 8181, repeats=2)
            trajectory.append({"epoch": epoch + 1, "val_acc": a, "val_ce": l})
    model.eval()
    val_a, val_l = evaluate(model, data[1], train_probs, 9171, repeats=8)
    result = {
        "method": method,
        "seed": seed,
        "lr": lr,
        "epochs": epochs,
        "n_train": n_train,
        "protocol": protocol,
        "parameters": sum(p.numel() for p in parameters),
        "val_acc": val_a,
        "val_ce": val_l,
        "trajectory": trajectory,
    }
    if final:
        scenarios = {
            "expected": None,
            "matched": train_probs,
            "uniform": torch.ones(3) / 3,
            "reversed": torch.tensor([0.1, 0.1, 0.8]),
        }
        for name, probs in scenarios.items():
            a, l = evaluate(model, data[2], probs, 19379, repeats=16)
            result[name + "_acc"] = a
            result[name + "_ce"] = l
        if method in ["nano", "independent", "budget"]:
            result["release_scan"] = []
            for rho in [0.1, 0.2, 0.4, 0.6, 0.8]:
                probs = torch.tensor([rho, 0.1, 0.9 - rho])
                a, l = evaluate(model, data[2], probs, 19379, repeats=16)
                result["release_scan"].append({"rho": rho, "acc": a, "ce": l})
        if method != "scalar":
            sites = model.sites().detach().numpy()
            p = train_probs.numpy()
            mean = (sites * p).sum(-1)
            var = ((sites - mean[:, :, None]) ** 2 * p).sum(-1)
            result["site_std"] = float(np.sqrt(var).mean())
            result["site_spread"] = float(
                np.abs(sites[:, :, 0] - sites[:, :, 2]).mean()
            )
            result["site_means"] = sites.mean((0, 1)).tolist()
            if method not in ["independent"]:
                result["receptor_positions"] = (
                    (RANGE * model.location.tanh())
                    .detach()
                    .numpy()
                    .reshape(-1)
                    .tolist()
                )
        dest = ROOT / "data"
        dest.mkdir(exist_ok=True)
        prefix = "balanced_" if protocol == "balanced" else ""
        torch.save(model.state_dict(), dest / f"{prefix}{method}_s{seed}.pt")
        (dest / "split.json").write_text(json.dumps(split), encoding="utf-8")
    return result


def main():
    ROOT.mkdir(exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=[
            "pilot",
            "validation",
            "final",
            "validation_budget",
            "final_budget",
            "balanced",
        ],
        default="pilot",
    )
    args = parser.parse_args()
    if args.stage == "pilot":
        jobs = [
            (m, 1101, 0.01) for m in ["nano", "independent", "scalar", "mean", "fixed"]
        ]
        epochs = 40
    elif args.stage in ["validation", "validation_budget"]:
        methods = (
            ["budget"]
            if args.stage == "validation_budget"
            else ["nano", "independent", "scalar", "mean"]
        )
        jobs = [
            (m, s, lr)
            for m in methods
            for lr in [0.003, 0.01, 0.03]
            for s in [1101, 1102]
        ]
        epochs = 60
    else:
        chosen_file = ROOT / "validation_selected.json"
        if not chosen_file.exists():
            chosen_file = ROOT.parent / "results/validation_selected.json"
        chosen = json.loads(chosen_file.read_text())
        methods = (
            ["nano", "budget", "independent", "fixed"]
            if args.stage == "balanced"
            else (
                ["budget"]
                if args.stage == "final_budget"
                else ["nano", "independent", "scalar", "mean", "fixed"]
            )
        )
        if "budget" in methods and "budget" not in chosen:
            parser.error(
                "Run --stage validation_budget before budget or balanced stages."
            )
        jobs = [(m, s, chosen.get(m, 0.01)) for m in methods for s in range(3101, 3106)]
        epochs = 60
    all_results = []
    start = time.time()
    for m, s, lr in jobs:
        r = run(
            m,
            s,
            lr,
            epochs=epochs,
            final=args.stage in ["final", "final_budget", "balanced"],
            protocol="balanced" if args.stage == "balanced" else "skew",
        )
        all_results.append(r)
        print(
            json.dumps(
                {k: r[k] for k in ["method", "seed", "lr", "val_acc", "val_ce"]}
                | {"seconds": round(time.time() - start, 1)},
                ensure_ascii=False,
            ),
            flush=True,
        )
        (ROOT / f"{args.stage}_results.json").write_text(
            json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if args.stage in ["validation", "validation_budget"]:
        if (
            args.stage == "validation_budget"
            and not (ROOT / "validation_selected.json").exists()
        ):
            parser.error("Run --stage validation first.")
        selected = (
            json.loads((ROOT / "validation_selected.json").read_text())
            if args.stage == "validation_budget"
            else {}
        )
        for method in methods:
            scores = {
                lr: np.mean(
                    [
                        r["val_ce"]
                        for r in all_results
                        if r["method"] == method and r["lr"] == lr
                    ]
                )
                for lr in [0.003, 0.01, 0.03]
            }
            selected[method] = min(scores, key=scores.get)
        (ROOT / "validation_selected.json").write_text(
            json.dumps(selected, indent=2), encoding="utf-8"
        )
        print("selected", selected, flush=True)


if __name__ == "__main__":
    main()
