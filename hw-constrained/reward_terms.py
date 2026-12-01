#!/usr/bin/env python3
"""reward_terms.py - Which reward terms do the agents gain and lose on?

The return is a sum over epochs of six weighted terms (reward_functions.compute_reward, energy
preset: energy 0.35, throughput 0.20, airtime 0.20, queue 0.10, drops 0.10, channel 0.05).
evaluation.run_episodes now stores each term summed over the episode (row["reward_terms"],
keys w_* weighted and raw_* unweighted). This script averages them per policy and shows each
policy's difference from the best fixed schedule, term by term.

Agents: mean over runs of each run's mean over episodes (std over runs in brackets).
Baselines: mean over episodes.

    python evaluate.py --seeds test --n 10 --out results/test_terms.jsonl \\
        --policy "runs:runs/*_seed*[0-9]" --policy best-fixed --policy md1
    python reward_terms.py --in results/test_terms.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
TERMS = ["energy", "throughput", "airtime", "queue", "drops", "channel"]
WEIGHTS = {"energy": 0.35, "throughput": 0.20, "airtime": 0.20, "queue": 0.10, "drops": 0.10, "channel": 0.05}


def group_of(label: str) -> tuple:
    """('LSTM-PPO-HW', run id) for agents, (label, None) for baselines."""
    m = re.match(r"^(.*-PPO-HW) seed (\d+)$", label)
    return (m.group(1), m.group(2)) if m else (label, None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", default=os.path.join(_THIS_DIR, "results", "test_terms.jsonl"))
    p.add_argument("--out-dir", default=os.path.join(_THIS_DIR, "results", "report"))
    p.add_argument("--reference", default=None, help="Label of the reference policy (default: the fixed schedule)")
    a = p.parse_args(argv)

    rows = [json.loads(l) for l in open(a.inp) if l.strip()]
    rows = [r for r in rows if r.get("ok") and r.get("reward_terms")]
    if not rows:
        raise SystemExit(f"{a.inp}: no finished rows with reward_terms (re-run evaluate.py with this version)")

    # policy -> run -> list of per-episode dicts {term: weighted, raw_term: raw, return, mismatch}
    data = defaultdict(lambda: defaultdict(list))
    worst_gap = 0.0
    for r in rows:
        g, run = group_of(r["label"])
        t = r["reward_terms"]
        ep = {k: t.get(f"w_{k}", 0.0) for k in TERMS}
        ep.update({f"raw_{k}": t.get(f"raw_{k}", 0.0) for k in TERMS})
        ep["sum"] = sum(ep[k] for k in TERMS)
        ep["return"] = r.get("return", float("nan"))
        worst_gap = max(worst_gap, abs(ep["sum"] - ep["return"]))
        data[g][run or f"ep{r['seed']}"].append(ep)

    def summarise(runs: dict, key: str):
        per_run = [np.mean([e[key] for e in eps]) for eps in runs.values()]
        return float(np.mean(per_run)), float(np.std(per_run)) if len(per_run) > 1 and all(len(v) > 1 for v in runs.values()) else None

    stats = {}
    for g, runs in data.items():
        is_agent = g.endswith("-PPO-HW")
        stats[g] = {"agent": is_agent, "n_runs": len(runs) if is_agent else None,
                    "n_episodes": sum(len(v) for v in runs.values())}
        for key in TERMS + [f"raw_{k}" for k in TERMS] + ["sum", "return"]:
            if is_agent:
                m, s = summarise(runs, key)
            else:
                vals = [e[key] for eps in runs.values() for e in eps]
                m, s = float(np.mean(vals)), None
            stats[g][key] = m
            stats[g][key + "_sd"] = s

    ref = a.reference or next((g for g in stats if g.startswith("fixed")), None)
    order = sorted(stats, key=lambda g: (not stats[g]["agent"], g))

    md = ["# Reward breakdown by term (energy preset)\n",
          f"Source: `{os.path.relpath(a.inp, _THIS_DIR)}`. Each cell is the term's contribution to the "
          "episode return (weight × term, summed over the 20 epochs). Agents: mean over runs of each run's "
          "mean; baselines: mean over episodes.\n",
          f"Check: weighted terms add up to the logged return to within {worst_gap:.2e} per episode.\n",
          "## Weighted contributions to the return\n",
          "| Policy | episodes | " + " | ".join(f"{k} ({WEIGHTS[k]})" for k in TERMS) + " | return |",
          "|---|---|" + "---|" * (len(TERMS) + 1)]
    for g in order:
        s = stats[g]
        md.append(f"| {g} | {s['n_episodes']} | " + " | ".join(f"{s[k]:.3f}" for k in TERMS) + f" | {s['sum']:.3f} |")

    if ref:
        md += [f"\n## Difference from {ref} (positive = more reward than the fixed schedule)\n",
               "| Policy | " + " | ".join(TERMS) + " | return |",
               "|---|" + "---|" * (len(TERMS) + 1)]
        for g in order:
            if g == ref:
                continue
            d = {k: stats[g][k] - stats[ref][k] for k in TERMS + ["sum"]}
            md.append(f"| {g} | " + " | ".join(f"{d[k]:+.3f}" for k in TERMS) + f" | {d['sum']:+.3f} |")
        md.append("\nReading it: a term with a large positive difference is where the policy earns its extra "
                  "return; a negative one is what it gives up (the energy term going negative means more energy "
                  "used than the fixed schedule, as scored by the reward).")

    md += ["\n## Unweighted terms (per episode, before the preset weights)\n",
           "| Policy | " + " | ".join(TERMS) + " |", "|---|" + "---|" * len(TERMS)]
    for g in order:
        md.append(f"| {g} | " + " | ".join(f"{stats[g]['raw_' + k]:.3f}" for k in TERMS) + " |")

    os.makedirs(a.out_dir, exist_ok=True)
    out_md = os.path.join(a.out_dir, "reward_terms.md")
    with open(out_md, "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(a.out_dir, "reward_terms.json"), "w") as f:
        json.dump({"reference": ref, "stats": stats}, f, indent=2)

    if ref:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            others = [g for g in order if g != ref]
            x = np.arange(len(TERMS))
            w = 0.8 / max(1, len(others))
            fig, ax = plt.subplots(figsize=(10, 4.5))
            for i, g in enumerate(others):
                ax.bar(x + (i - (len(others) - 1) / 2) * w, [stats[g][k] - stats[ref][k] for k in TERMS], w, label=g)
            ax.axhline(0, color="#14213D", lw=1)
            ax.set_xticks(x, [f"{k}\n(w={WEIGHTS[k]})" for k in TERMS])
            ax.set_ylabel(f"Return contribution minus {ref}")
            ax.set_title("Where each policy gains or loses reward, relative to the best fixed schedule")
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(os.path.join(a.out_dir, "reward_terms.png"), dpi=150)
        except Exception as e:  # noqa: BLE001
            print(f"(no figure: {e})")

    print("\n".join(md))
    print(f"\nWrote {out_md}, reward_terms.json, reward_terms.png")


if __name__ == "__main__":
    main()
