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
--fixed), or the AP's own schedule (a dry run; "cfg1" when that is what the AP held). The
agent's episodes in which stations reported their queue size and the agent used it (firmware
built with BSR=1, no --standin-bsr) form "agent, real queue size"; plain "agent" had the
training average for that input.

Two kinds of episode are kept out of the group means:
  partial     it stopped before its last decision (or a live one before its final epoch)
and one kind gets a group of its own:
  bad clock   the agent's "last heard" input was on the chip's clock, not the episode's
              (runner c64625a and older, when a run started before the probe's first frame).
              What the AP measured is unaffected; what the agent decided may not be:
              agent_runner.py --replay says whether its picks would have changed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from typing import Dict, List, Optional, Tuple

F = 13
LAST = 4  # "last heard" among a station's 13 inputs, microseconds on the episode's clock
ICCCN_MODEL = {"idle_ma": 50.0, "cca_busy_ma": 50.0, "rx_ma": 66.0, "tx_ma": 232.0, "sleep_ma": 0.12, "voltage_v": 3.0}
CFG1 = (1000000, 65280)  # every station's wake interval and duration in cfg1 (config/live/cfg1.conf)
# Training's timeline, for logs whose header doesn't carry it: ns-3's first observation at
# 90 x 102.4 ms, 2 warmup epochs, 20 decisions 244 beacon intervals apart.
TRAINING = {"first_update_s": 9.216, "warmup_steps": 2, "epoch_s": 24.9856, "num_epochs": 20}
# A live run's start (the warmup schedule going on) takes seconds; the clock fault was hours.
CLOCK_FAULT_S = 600.0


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


def queue_used(log: Dict) -> bool:
    """Whether a decision gave the agent a queue size a station reported (not the training average)."""
    return any(not r.get("standin_bsr") and any(x.get("bsr") is not None for x in r.get("inputs") or [])
               for r in log["decisions"])


def timing(log: Dict, timeline: Optional[Dict] = None) -> Tuple[float, int, float, int]:
    """(first observation s, warmup epochs, epoch s, decisions) of the episode: its header, else
    agent.json's timeline, else training's."""
    t = {**TRAINING, **(timeline or {})}
    h = log["header"] or {}
    return (float(h.get("first_update_s", t["first_update_s"])), int(h.get("warmup", t["warmup_steps"])),
            float(h.get("epoch_s", t["epoch_s"])), int(h.get("epochs", t["num_epochs"])))


def clock_offset_us(log: Dict, first_s: float, warmup: int, epoch_s: float) -> float:
    """How far the logged "last heard" inputs sit on the chip's clock instead of the episode's, in
    microseconds; 0 when they don't. A run's read for decision d was due at first_s + (d + warmup
    - 1) epochs on the episode's clock, and the station heard most recently was heard just before
    it. The median over decisions of how far the newest "last heard" lies past that is a few
    seconds in a sound log (the warmup schedule going on), the chip's uptime in a faulty one."""
    if (log["header"] or {}).get("base_clock_us"):
        return 0.0  # runners that write it start the clock at a frame, so it can't happen
    gaps = []
    for r in log["decisions"]:
        raw, n = r.get("raw") or [], len(r.get("slots") or [])
        lasts = [raw[i * F + LAST] for i in range(n) if i * F + LAST < len(raw) and raw[i * F + LAST] > 0]
        if lasts and "decision" in r:
            gaps.append(max(lasts) - (first_s + (r["decision"] + warmup - 1) * epoch_s) * 1e6)
    if not gaps:
        return 0.0
    mid = sorted(gaps)[len(gaps) // 2]
    return mid if mid > CLOCK_FAULT_S * 1e6 else 0.0


def model_for(log: Dict, agent_json: Optional[str]) -> Dict[str, float]:
    m = (log["header"] or {}).get("energy_model")
    if not m and agent_json:
        try:
            m = json.load(open(agent_json)).get("energy_model")
        except (OSError, ValueError):
            m = None
    return m or ICCCN_MODEL


def score(log: Dict, model: Dict[str, float], timeline: Optional[Dict] = None) -> Optional[Dict]:
    """Totals over the episode window, per station and summed."""
    if not log["decisions"]:
        return None
    first_s, warmup, epoch_s, planned = timing(log, timeline)
    label = label_of(log)
    offset_s = clock_offset_us(log, first_s, warmup, epoch_s) / 1e6
    live = label != "cfg1" and label != "AP's schedule"
    last_decision = max(r.get("decision", 0) for r in log["decisions"])
    partial = last_decision < planned or (live and log["final"] is None)
    applied = Counter(tuple(r["action"]) for r in log["decisions"] if r.get("applied"))
    pick = "-"
    if live and applied:
        (s_, a_), count = applied.most_common(1)[0]
        pick = f"{s_},{a_} x{count}"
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
    return {"episode": os.path.basename(log["path"]), "label": label, "epochs": len(later),
            "group": label + (", bad clock" if label == "agent" and offset_s else "")
                     + (", real queue size" if label == "agent" and queue_used(log) else ""),
            "clock_offset_s": offset_s, "partial": partial, "planned": planned, "last_decision": last_decision,
            "pick": pick, "has_final": log["final"] is not None, "window_s": window_s, "delivered": delivered,
            "energy_mj": energy,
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

    timeline = None
    if a.agent:
        try:
            timeline = json.load(open(a.agent)).get("timeline")
        except (OSError, ValueError):
            timeline = None
    scores = []
    for path in a.logs:
        log = read_log(path)
        s = score(log, model_for(log, a.agent), timeline)
        if s is None:
            print(f"{os.path.basename(path)}: fewer than two decisions, not scored", file=sys.stderr)
            continue
        scores.append(s)
    if not scores:
        raise SystemExit("nothing to score")

    w = max([18] + [len(s["group"]) + 1 for s in scores])  # "agent, real queue size" is wider than the rest
    hdr = (f"{'episode':<24}{'ran':<{w}}{'epochs':>7}{'delivered':>10}{'pkt/s':>8}{'energy mJ':>11}{'mJ/pkt':>8}"
           f"{'duty':>7}{'retries':>8}{'lost':>6}  {'mostly':<10}")
    print(hdr)
    print("-" * len(hdr))
    for s in scores:
        print(f"{s['episode']:<24}{s['group']:<{w}}{s['epochs']:>7}{s['delivered']:>10}"
              f"{s['packets_s']:>8.2f}{s['energy_mj']:>11.1f}{s['mj_per_packet']:>8.3f}{100 * s['duty']:>6.1f}%"
              f"{s['retries']:>8}{s['never_heard']:>6}  {s['pick']:<10}" + ("  PARTIAL" if s["partial"] else ""))
        if a.by_station:
            for st in s["stations"]:
                print(f"    {st['station']:<8} delivered {st['delivered']:>6} ({st['kbit_s']:.1f} kbit/s)  energy "
                      f"{st['energy_mj']:8.1f} mJ  transmit {st['tx_s']:6.2f} s  awake {st['awake_s']:6.1f} s "
                      f"({100 * st['duty']:.1f}%)  retries {st['retries']}  lost {st['never_heard']}")
        for n in s["notes"]:
            print(f"    note: {n}")

    print("\nby what ran (mean +- sd over complete episodes):")
    whole = [s for s in scores if not s["partial"]]
    for label in sorted({s["group"] for s in whole}):
        group = [s for s in whole if s["group"] == label]
        mpp = mean_sd([s["mj_per_packet"] for s in group])
        pps = mean_sd([s["packets_s"] for s in group])
        eps = mean_sd([s["energy_mj"] / s["window_s"] for s in group])
        duty = mean_sd([s["duty"] for s in group])
        lost = mean_sd([s["never_heard"] / s["window_s"] for s in group])
        print(f"  {label:<{w}} {len(group)} episode(s): {mpp[0]:.3f} +- {mpp[1]:.3f} mJ/packet, "
              f"{pps[0]:.2f} +- {pps[1]:.2f} packets/s, {eps[0]:.1f} +- {eps[1]:.1f} mJ/s, "
              f"awake {100 * duty[0]:.1f}%, lost {lost[0]:.2f}/s")
    for s in scores:
        if s["partial"]:
            print(f"  left out: {s['episode']}, partial (its last decision is {s['last_decision']} of {s['planned']}"
                  + (", and no final epoch" if s["label"] not in ("cfg1", "AP's schedule") and not s["has_final"]
                     else "") + ")")
    if any(s["group"].endswith("bad clock") for s in scores):
        print("\nbad clock: the agent's 'last heard' input was on the chip's clock, not the episode's (runs started "
              "before the probe's first frame).\n  The measurements are unaffected. Whether the agent's picks were: "
              "agent_runner.py --agent agent.json --replay LOGS")
    print("\nlost: sequence numbers a station used that never reached the AP. mostly: the schedule applied most often.")
    print("energy is an estimate from ns-3's radio current model on the AP's measurements (see --help).")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(scores, f, indent=1, default=list)


if __name__ == "__main__":
    main()
