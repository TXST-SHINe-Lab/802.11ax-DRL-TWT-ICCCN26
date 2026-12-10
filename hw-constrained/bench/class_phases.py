#!/usr/bin/env python3
"""class_phases.py - per-phase delivery and agent picks for a block run on the device classes.

    python3 ~/probe/class_phases.py ~/probe/runs/block_<date>_<time>/

For stations on cli_standalone_v4_bsr2_classes_queue2.bin (agent/firmware/README.md,
*Device classes*), with their cycles started together. Each 25 s decision interval is put in
the phase of the 600 s cycle whose video station(s) sent the most: phase 0 has sta4 on video,
1 sta3, 2 sta2, 3 sta1 and sta5. An interval that spans a class change is counted as "mixed".
For each episode kind (agent, fixed, fixed-9-14, cfg1, ...) and phase it prints the packets
delivered as a share of those offered, per class, the retries per second, and the agent's
picks (applied in agent episodes, only logged in the others).

It ends with a check on the stations' own traffic. A sensor's load is light and steady (96-103%
of it arrived in the agent's episodes on 2026-12-09 afternoon), so when the sensors fall short
under every arm, the stations sent less than their classes say, and the arms are being compared
on less traffic than intended (agent/bench/README.md, "If every class falls short").
"""
import collections
import glob
import json
import os
import sys

# Offered packets/s per class, on and off phases included, and each station's first class
OFFER = {"sensor": 51000 / 1600, "camera": 400000 / 11680, "voice": 64000 / 1280 * 0.4,
         "video": 1000000 / 11200 * 5 / 6}
ORDER = ["sensor", "camera", "voice", "video"]
START = {"sta1": 0, "sta2": 1, "sta3": 2, "sta4": 3, "sta5": 0}
MARGIN = 6.0  # packets/s the video station(s) must lead every other station by
SENSOR_FLOOR = 0.94  # the sensors' share of their offer below which the traffic itself fell short


def classes(phase):
    return {s: ORDER[(k + phase) % 4] for s, k in START.items()}


def main(block_dir):
    out = collections.defaultdict(lambda: {"n": 0, "deliv": collections.Counter(),
                                           "picks": collections.Counter(), "retries": 0.0})
    for f in sorted(glob.glob(os.path.join(block_dir, "*.jsonl"))):
        arm = os.path.basename(f).rsplit("_", 1)[0]
        prev = None
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not isinstance(r, dict) or "decision" not in r or not r.get("inputs"):
                continue
            now = ({n: (x.get("unique", 0), x.get("retries", x.get("errors", 0)))
                    for n, x in zip(r["slots"], r["inputs"])}, r["seconds"])
            if prev:
                dt = (now[1] - prev[1]) or 1
                rate = {n: (now[0][n][0] - prev[0][n][0]) / dt
                        for n in now[0] if n in START and n in prev[0]}
                best, margin = None, -1e9
                for ph in range(4):
                    cl = classes(ph)
                    vid = [rate.get(s, 0) for s in START if cl[s] == "video"]
                    rest = [rate.get(s, 0) for s in START if cl[s] != "video"]
                    m = min(vid) - max(rest)
                    if m > margin:
                        best, margin = ph, m
                key = (arm, best if margin >= MARGIN else "mixed")
                o = out[key]
                o["n"] += 1
                if key[1] != "mixed":
                    for s, c in classes(best).items():
                        o["deliv"][c] += rate.get(s, 0)
                o["picks"][tuple(r.get("agent_action") or r.get("action") or [])] += 1
                o["retries"] += sum(now[0][n][1] - prev[0][n][1] for n in now[0] if n in prev[0]) / dt
            prev = now
    print("phase: 0 = sta4 on video, 1 = sta3, 2 = sta2, 3 = sta1 and sta5. "
          "Delivered as % of offered, per class.")
    for (arm, ph), o in sorted(out.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        picks = " ".join(f"({a[0]},{a[1]})x{c}" for a, c in o["picks"].most_common()) if o["picks"] else "-"
        if ph == "mixed":
            print(f"{arm:<10} mixed    {o['n']:3d} intervals (a class change inside)  agent picks {picks}")
            continue
        cl = classes(ph)
        offered = {c: sum(OFFER[c] for s in START if cl[s] == c) for c in ORDER}
        tot_d = sum(o["deliv"].values()) / o["n"]
        tot_o = sum(offered.values())
        pct = "  ".join(f"{c} {100 * o['deliv'][c] / o['n'] / offered[c]:3.0f}%" for c in ORDER)
        print(f"{arm:<10} phase {ph}  {o['n']:3d} intervals  {tot_d:6.1f} of {tot_o:6.1f} pkt/s "
              f"({100 * tot_d / tot_o:3.0f}%)  {pct}  retries {o['retries'] / o['n']:5.1f}/s  agent picks {picks}")
    sensors = collections.defaultdict(lambda: [0.0, 0.0])  # per kind: delivered, offered
    for (arm, ph), o in out.items():
        if ph != "mixed":
            sensors[arm][0] += o["deliv"]["sensor"]
            sensors[arm][1] += o["n"] * OFFER["sensor"] * list(classes(ph).values()).count("sensor")
    share = {arm: d / off for arm, (d, off) in sensors.items() if off}
    if share and max(share.values()) < SENSOR_FLOOR:
        print("\ncheck: the sensors got " + ", ".join(f"{100 * v:.0f}% ({a})" for a, v in sorted(share.items()))
              + " of their offer. Short under every arm, so the stations sent less than their classes"
              " say: see agent/bench/README.md, 'If every class falls short'.")


if __name__ == "__main__":
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        sys.exit(__doc__)
    main(sys.argv[1])
