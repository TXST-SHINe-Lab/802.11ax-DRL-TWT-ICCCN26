#!/usr/bin/env python3
"""compare_recal.py - Energy per delivered packet: recalibrated agents vs the existing results.

Reads results/test.jsonl (the original 50-episode test: best fixed, M/D/1, old-reward runs) and
results/test_recal.jsonl (runs trained on the recalibrated energy term), and prints each group's
mean energy per delivered packet with a 95% bootstrap CI over episodes, then one line per new run.

    python compare_recal.py
"""

import argparse
import json
import os

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def rows(path):
    out = []
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            if r.get("ok"):
                out.append(r)
    return out


def epp(r):
    return r.get("energy_per_delivered_packet_mj")


def delivered(r):
    for k in ("packets_rx_ap", "delivered_packets", "packets_delivered"):
        if r.get(k) is not None:
            return float(r[k])
    return float("nan")


def summary(name, rs, boot=2000):
    v = np.array([epp(r) for r in rs if epp(r) is not None], dtype=float)
    if not len(v):
        print(f"{name:<34} no episodes")
        return None
    rng = np.random.default_rng(0)
    means = [rng.choice(v, len(v)).mean() for _ in range(boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    d = np.nanmean([delivered(r) for r in rs])
    print(f"{name:<34} {v.mean():.3f} mJ/pkt  95% CI [{lo:.3f}, {hi:.3f}]  delivered {d:,.0f}  n={len(v)}")
    return v.mean(), lo, hi


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old", default=os.path.join(_THIS_DIR, "results", "test.jsonl"))
    p.add_argument("--new", default=os.path.join(_THIS_DIR, "results", "test_recal.jsonl"))
    a = p.parse_args()
    old, new = rows(a.old), rows(a.new)

    fixed = summary("Best fixed s9 a4", [r for r in old if r.get("label", "").startswith("fixed s9 a4")])
    summary("M/D/1", [r for r in old if r.get("label") == "M/D/1"])
    summary("LSTM, old reward", [r for r in old if r.get("label", "").startswith("LSTM")])
    rec = summary("LSTM, recalibrated reward", new)

    print("\nPer run (recalibrated):")
    for s in sorted({r["label"] for r in new}, key=lambda x: int(x.split()[-1]) if x.split()[-1].isdigit() else 0):
        rs = [r for r in new if r["label"] == s]
        print(f"  {s:<24} {np.mean([epp(r) for r in rs]):.3f} mJ/pkt   return {np.mean([r['return'] for r in rs]):.2f}"
              f"   delivered {np.nanmean([delivered(r) for r in rs]):,.0f}")

    if fixed and rec:
        diff = (rec[0] / fixed[0] - 1) * 100
        if rec[2] < fixed[1]:
            verdict = "BELOW the best fixed schedule (CIs do not overlap)"
        elif rec[1] > fixed[2]:
            verdict = "ABOVE the best fixed schedule (CIs do not overlap)"
        else:
            verdict = "not distinguishable from the best fixed schedule (CIs overlap)"
        print(f"\nRecalibrated LSTM vs best fixed: {diff:+.1f}% energy per packet, {verdict}.")


if __name__ == "__main__":
    main()
