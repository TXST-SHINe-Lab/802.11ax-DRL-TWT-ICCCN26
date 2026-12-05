#!/usr/bin/env python3
"""score_runs.py - Score bench episodes from agent_runner.py's logs.

    python3 ~/probe/score_runs.py ~/probe/runs/*.jsonl
    python3 ~/probe/score_runs.py --by-station ~/probe/runs/agent_1.jsonl

Each log is one episode. It is scored from its first decision, where ns-3's episode totals
also start (after the warmup epochs), to its last record: in a live run the extra epoch after
the last decision, in a dry run the last decision.

  delivered   distinct data packets the AP received from each station (the probe's sequence
              numbers); data frames if a station restarted and its numbers can't be followed
  energy      an ESTIMATE, from ns-3's own radio current model (twt-constants.h, carried in the
              log's header or in agent.json; the ICCCN'26 values otherwise) applied to what
              the AP saw and commanded:
                transmit  the air time of the station's PPDUs the AP received, at the TX current
                awake     the rest of the wake windows it was commanded, at the idle current
                asleep    the rest of the episode, at the sleep current
              It leaves out everything a power meter would add: the processor, waking up, and
              listening outside the windows. Compare episodes with it, not with a meter.
  mJ/packet   energy / delivered, the quantity ns-3's evaluation reports per episode

Episodes are grouped by what ran: the agent (live), a fixed schedule (agent_runner.py
--fixed), or the AP's own schedule (a dry run; "cfg1" when that is what the AP held).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional

F = 13
ICCCN_MODEL = {"idle_ma": 50.0, "cca_busy_ma": 50.0, "rx_ma": 66.0, "tx_ma": 232.0, "sleep_ma": 0.12, "voltage_v": 3.0}
CFG1 = (1000000, 65280)  # every station's wake interval and duration in cfg1 (config/live/cfg1.conf)


def read_log(path: str) -> Dict:
    header, decisions, final = None, [], None
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("header"):
            header = r
        elif r.get("final"):
            final = r
        elif "decision" in r:
            decisions.append(r)
    return {"path": path, "header": header, "decisions": decisions, "final": final}


def label_of(log: Dict) -> str:
    h = log["header"] or {}
    if h.get("mode") == "fixed" or any(r.get("mode") == "fixed" for r in log["decisions"]):
        fx = h.get("fixed") or log["decisions"][0].get("action")
        return f"fixed {fx[0]},{fx[1]}"
    if h.get("mode") == "live" or any(r.get("applied") for r in log["decisions"]):
        return "agent"
    agr = [tuple(v[1:]) for r in log["decisions"] for v in (r.get("agreements") or {}).values() if v]
    if agr and all(a == CFG1 for a in agr):
        return "cfg1"
    return "AP's schedule"


def model_for(log: Dict, agent_json: Optional[str]) -> Dict[str, float]:
    m = (log["header"] or {}).get("energy_model")
    if not m and agent_json:
        try:
            m = json.load(open(agent_json)).get("energy_model")
        except (OSError, ValueError):
            m = None
    return m or ICCCN_MODEL


def score(log: Dict, model: Dict[str, float]) -> Optional[Dict]:
    """Totals over the episode window, per station and summed."""
    if not log["decisions"]:
        return None
    first = log["decisions"][0]
    later = log["decisions"][1:] + ([log["final"]] if log["final"] else [])
    if not later:
        return None
    last = later[-1]
    window_s = sum(r.get("elapsed_ms", 0.0) for r in later) / 1000.0
    v = model["voltage_v"]
    stations, notes = [], []
    for i, name in enumerate(first["slots"]):
        a, b = first["inputs"][i], last["inputs"][i]
        d = {k: (b.get(k, 0) or 0) - (a.get(k, 0) or 0) for k in ("airtime", "frames", "qos", "retries", "data",
                                                                    "null", "unique", "never_heard")}
        if "data" in b:
            delivered = d["unique"] if (d["unique"] > 0 or d["data"] == 0) else d["data"]
            if delivered != d["unique"]:
                notes.append(f"{name}: its sequence numbers can't be followed (it restarted?); counted data frames")
        else:
            delivered = d["qos"]
            notes.append(f"{name}: this log has no data counts (older runner); counted QoS frames, nulls included")
        tx = d["airtime"] / 1e6
        awake = last["raw"][i * F + 5] / 1000.0  # commanded, cumulative from the first decision
        asleep = last["raw"][i * F + 6] / 1000.0
        on = max(awake, tx)
        energy = v * (model["tx_ma"] * tx + model["idle_ma"] * (on - tx) + model["sleep_ma"] * max(0.0, awake + asleep - on))
        sent = d["unique"] + d["never_heard"]
        stations.append({"station": name, "delivered": delivered, "energy_mj": energy, "tx_s": tx, "awake_s": awake,
                         "asleep_s": asleep, "duty": awake / (awake + asleep) if awake + asleep else 0.0,
                         "retries": d["retries"], "never_heard": d["never_heard"],
                         "loss": d["never_heard"] / sent if sent else 0.0, "kbit_s": delivered * 1460 * 8 / 1000 / window_s
                         if window_s else 0.0})
    delivered = sum(s["delivered"] for s in stations)
    energy = sum(s["energy_mj"] for s in stations)
    return {"episode": os.path.basename(log["path"]), "label": label_of(log), "epochs": len(later),
            "window_s": window_s, "delivered": delivered, "energy_mj": energy,
            "mj_per_packet": energy / delivered if delivered else math.nan,
            "packets_s": delivered / window_s if window_s else math.nan,
            "duty": sum(s["duty"] for s in stations) / len(stations),
            "retries": sum(s["retries"] for s in stations), "never_heard": sum(s["never_heard"] for s in stations),
            "actions": sorted({tuple(r["action"]) for r in log["decisions"]}),
            "stations": stations, "notes": notes}


def mean_sd(xs: List[float]):
    xs = [x for x in xs if not math.isnan(x)]
    if not xs:
        return math.nan, math.nan
    m = sum(xs) / len(xs)
    return m, (math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="+", help="agent_runner.py JSON-lines logs, one episode each")
    p.add_argument("--agent", default=None, help="agent.json, for the current model if a log carries none")
    p.add_argument("--by-station", action="store_true", help="also print each station's numbers")
    p.add_argument("--json", default=None, help="write every score here")
    a = p.parse_args(argv)

    scores = []
    for path in a.logs:
        log = read_log(path)
        s = score(log, model_for(log, a.agent))
        if s is None:
            print(f"{os.path.basename(path)}: fewer than two decisions, not scored", file=sys.stderr)
            continue
        scores.append(s)
    if not scores:
        raise SystemExit("nothing to score")

    hdr = (f"{'episode':<24}{'ran':<14}{'epochs':>7}{'window s':>10}{'delivered':>10}{'pkt/s':>8}"
           f"{'energy mJ':>11}{'mJ/pkt':>8}{'duty':>7}{'retries':>8}{'lost':>6}")
    print(hdr)
    print("-" * len(hdr))
    for s in scores:
        print(f"{s['episode']:<24}{s['label']:<14}{s['epochs']:>7}{s['window_s']:>10.1f}{s['delivered']:>10}"
              f"{s['packets_s']:>8.2f}{s['energy_mj']:>11.1f}{s['mj_per_packet']:>8.3f}{100 * s['duty']:>6.1f}%"
              f"{s['retries']:>8}{s['never_heard']:>6}")
        if a.by_station:
            for st in s["stations"]:
                print(f"    {st['station']:<8} delivered {st['delivered']:>6} ({st['kbit_s']:.1f} kbit/s)  energy "
                      f"{st['energy_mj']:8.1f} mJ  transmit {st['tx_s']:6.2f} s  awake {st['awake_s']:6.1f} s "
                      f"({100 * st['duty']:.1f}%)  retries {st['retries']}  lost {st['never_heard']}")
        for n in s["notes"]:
            print(f"    note: {n}")

    print("\nby what ran (mean +- sd over episodes):")
    for label in sorted({s["label"] for s in scores}):
        group = [s for s in scores if s["label"] == label]
        mpp = mean_sd([s["mj_per_packet"] for s in group])
        pps = mean_sd([s["packets_s"] for s in group])
        eps = mean_sd([s["energy_mj"] / s["window_s"] for s in group])
        duty = mean_sd([s["duty"] for s in group])
        print(f"  {label:<14} {len(group)} episode(s): {mpp[0]:.3f} +- {mpp[1]:.3f} mJ/packet, "
              f"{pps[0]:.2f} +- {pps[1]:.2f} packets/s, {eps[0]:.1f} +- {eps[1]:.1f} mJ/s, "
              f"awake {100 * duty[0]:.1f}%")
    print("\nenergy is an estimate from ns-3's radio current model on the AP's measurements (see --help).")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(scores, f, indent=1, default=list)


if __name__ == "__main__":
    main()
