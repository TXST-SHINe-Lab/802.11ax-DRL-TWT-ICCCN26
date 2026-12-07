#!/usr/bin/env python3
"""agent_runner.py - The trained TWT agent on the bench's own measurements.

Runs on the bench host (cnc-rpi) with the Python standard library alone. Every epoch it reads
the AP's driver probe (901-sta-probe), builds the agent's observation the way training built
it, runs the agent, and prints the schedule the agent picks.

    python3 ~/probe/agent_runner.py --agent ~/probe/agent.json --roster config/stations.conf
    python3 ~/probe/agent_runner.py --agent ~/probe/agent.json --roster config/stations.conf --live

By default it is a dry run: nothing is sent to the AP, and the schedule there stays whatever it
is. --live runs the episode as training did, and changes the AP's schedule, so it needs Ahmed's
OK: the warmup schedule for the warmup epochs, then the agent's schedule every epoch, one more
epoch to see the last one's effect, and cfg1 back at the end (also after an error or Ctrl-C).
Every schedule goes through the hardware repo's scripts/apply_twt_config.sh, the same path as
every other schedule change on the bench, so live/commanded_cfg (what twt_health.sh --repair
enforces) always names the schedule in force.

--fixed S,A (or --fixed best, the best fixed schedule best_fixed.py found in ns-3) runs the
same live episode with that schedule every epoch instead of the agent's: a baseline, scored
the same way (score_runs.py). The agent still runs alongside and its picks are logged.

--replay LOG... needs no AP: it runs the agent again over logged episodes, as logged and with a
'last heard' clock fault corrected (runs started before the probe's first frame, runner c64625a
and older), and says whether the agent's picks would have changed. With --standin-bsr it also
runs them with the training average in place of every queue size the stations reported.

--standin-bsr gives the agent the training average for input 1 even where stations report a
queue size: the same input as on stations that report none, for A/B episodes on one firmware.
The log still records what each station reported.

agent.json comes from export_agent.py on the machine that trained the agent (LSTM-PPO-HW or
MLP-PPO-HW, whichever goes to the bench). Before acting,
this replays the reference steps stored in it and stops if its own arithmetic does not give
the trained policy's actions.

Everything the agent sees is measured at the AP, as in training:
  1 queue size        the Queue Size the station last reported in a QoS Data frame (its
                      buffered traffic, in 256-byte units), as ns-3's stations reported it.
                      A station that reports none (firmware built without BSR=1) gets the
                      training average (network input 0), as does every station with
                      --standin-bsr
  2 air time          the S1G duration of every PPDU the AP received from the station
  3 errors            the chip hands over no damaged frames; retries the AP saw stand in
                      (each one means an earlier attempt failed)
  4 frames received   every frame the AP received from the station
  5 last heard        time of its last frame, on the episode's clock
  9 QoS packets       data and null frames, as ns-3 counted them
  6-8, 11-12          the wake windows the AP has installed (its TWT agreements)
Counts run from the start of the run, which stands for the moment ns-3 sent its first
observation; the first decision comes after the same warmup epochs as in training. In a live
run, inputs 6-8 and 11-12 come from the schedule the runner wrote, as ns-3's came from the
schedule it was told (and the AP's agreements are checked against it every epoch); in a dry
run, from the agreements the AP has.
"""

from __future__ import annotations

import argparse
import array
import base64
import json
import math
import operator
import os
import re
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ap_probe as app  # noqa: E402
import frame_probe as fp  # noqa: E402
import live_probe as lp  # noqa: E402

FORMAT = "twt-agent-export/2"
F = 13  # features per station
NAMES = ["queue size", "air time", "errors", "frames", "last heard", "awake (cum)", "asleep (cum)",
         "duty", "QoS packets", "d air time", "d awake", "d asleep", "d QoS packets"]
AGREEMENT_RE = re.compile(r"Flow ID: 0, Wake Interval: (\d+) us, Wake Time: (\d+) us, Wake Duration: (\d+) us")
REQUESTER_RE = re.compile(r"Requester: ([0-9a-fA-F:]{17})")


# --- the agent ----------------------------------------------------------------------------


def _floats(d: Dict) -> Tuple[List[int], List[float]]:
    arr = array.array("f")
    arr.frombytes(base64.b64decode(d["f32"]))
    if sys.byteorder != "little":
        arr.byteswap()
    return d["shape"], arr.tolist()


def _matrix(d: Dict) -> List[List[float]]:
    (rows, cols), flat = _floats(d)
    return [flat[r * cols:(r + 1) * cols] for r in range(rows)]


def _vector(d: Dict) -> List[float]:
    return _floats(d)[1]


def _f32(values: Sequence[float]) -> List[float]:
    """Round to float32, as training's arrays did at the same points."""
    return array.array("f", values).tolist()


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _matvec(m: List[List[float]], x: List[float], b: List[float]) -> List[float]:
    mul = operator.mul
    return [sum(map(mul, row, x)) + bi for row, bi in zip(m, b)]


def _gelu(x: float) -> float:
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


def _gelu_tanh(x: float) -> float:
    return 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


def _layernorm(x: List[float], w: List[float], b: List[float], eps: float) -> List[float]:
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean) ** 2 for v in x) / n
    inv = 1.0 / math.sqrt(var + eps)
    return [(v - mean) * inv * wi + bi for v, wi, bi in zip(x, w, b)]


class Agent:
    """The exported actor: scaling, then its layers in order, then the masked action head."""

    def __init__(self, export: Dict):
        if export.get("format") != FORMAT:
            raise SystemExit(f"agent file format {export.get('format')!r}, this runner reads {FORMAT}")
        self.x = export
        obs = export["observation"]
        self.max_sta, self.dim = obs["max_sta"], obs["max_sta"] * obs["per_sta"]
        fz = export["fixed_zscore"]
        self.fz_mean, self.fz_den = fz["mean"], [s + fz["eps"] for s in fz["std"]]
        vn = export["vecnormalize"]
        self.vn_on, self.vn_mean = vn["norm_obs"], vn["mean"]
        self.vn_den = [math.sqrt(v + vn["epsilon"]) for v in vn["var"]]
        self.clip = vn["clip_obs"]
        pol = export["policy"]
        self.algo = pol.get("algo", "lstm")
        self.ops = []
        for op in pol["ops"]:
            kind = op["op"]
            if kind == "linear":
                self.ops.append((kind, _matrix(op["W"]), _vector(op["b"])))
            elif kind == "layernorm":
                self.ops.append((kind, _vector(op["w"]), _vector(op["b"]), op["eps"]))
            elif kind == "lstm":
                b = [x + y for x, y in zip(_vector(op["b_ih"]), _vector(op["b_hh"]))]
                self.ops.append((kind, _matrix(op["W_ih"]), _matrix(op["W_hh"]), b, op["hidden"]))
            elif kind in ("tanh", "relu", "gelu", "gelu_tanh"):
                self.ops.append((kind,))
            else:
                raise SystemExit(f"agent file has a '{kind}' layer this runner does not know")
        self.bias = pol["logit_bias"]
        self.dims = pol["action_dims"]
        self.masked = [b < -1e6 for b in self.bias]
        self.reset()

    def reset(self) -> None:
        """Start of an episode: the LSTM's memory goes back to zero (SB3 does this on episode_start)."""
        self.state = {i: ([0.0] * op[4], [0.0] * op[4]) for i, op in enumerate(self.ops) if op[0] == "lstm"}

    def scale(self, raw: Sequence[float], num_sta: int, neutral: Sequence[int] = ()) -> Tuple[List[float], List[float]]:
        """raw -> (FixedZScore output, network input). `neutral` slots get network input 0."""
        z = [0.0] * self.dim
        for i in range(num_sta):
            for k in range(F):
                j = i * F + k
                z[j] = (raw[j] - self.fz_mean[k]) / self.fz_den[k]
        for j in neutral:
            z[j] = self.vn_mean[j] if self.vn_on else 0.0
        z = _f32(z)
        if not self.vn_on:
            return z, z
        net = [min(self.clip, max(-self.clip, (z[j] - self.vn_mean[j]) / self.vn_den[j])) for j in range(self.dim)]
        return z, _f32(net)

    def _lstm(self, i: int, x: List[float], w_ih, w_hh, b, hd: int) -> List[float]:
        h, c = self.state[i]
        gates = [u + v for u, v in zip(_matvec(w_ih, x, b), _matvec(w_hh, h, [0.0] * len(b)))]
        c2, h2 = [], []
        for k in range(hd):  # PyTorch's gate order: input, forget, cell, output
            i_g, f_g = _sigmoid(gates[k]), _sigmoid(gates[hd + k])
            g_g, o_g = math.tanh(gates[2 * hd + k]), _sigmoid(gates[3 * hd + k])
            ck = f_g * c[k] + i_g * g_g
            c2.append(ck)
            h2.append(o_g * math.tanh(ck))
        self.state[i] = (h2, c2)
        return h2

    def step(self, net: List[float]) -> Tuple[List[float], List[int]]:
        """One decision: masked logits and the deterministic action (argmax per head)."""
        x = list(net)
        for i, op in enumerate(self.ops):
            kind = op[0]
            if kind == "linear":
                x = _matvec(op[1], x, op[2])
            elif kind == "lstm":
                x = self._lstm(i, x, op[1], op[2], op[3], op[4])
            elif kind == "layernorm":
                x = _layernorm(x, op[1], op[2], op[3])
            elif kind == "tanh":
                x = [math.tanh(v) for v in x]
            elif kind == "relu":
                x = [v if v > 0 else 0.0 for v in x]
            elif kind == "gelu":
                x = [_gelu(v) for v in x]
            elif kind == "gelu_tanh":
                x = [_gelu_tanh(v) for v in x]
        logits = [v + m for v, m in zip(x, self.bias)]
        action, at = [], 0
        for d in self.dims:
            seg = logits[at:at + d]
            action.append(max(range(d), key=seg.__getitem__))
            at += d
        return logits, action

    def probabilities(self, logits: List[float]) -> List[List[float]]:
        out, at = [], 0
        for d in self.dims:
            seg = [v for v in logits[at:at + d]]
            top = max(seg)
            e = [0.0 if self.masked[at + k] else math.exp(v - top) for k, v in enumerate(seg)]
            s = sum(e)
            out.append([v / s for v in e])
            at += d
        return out

    def self_check(self) -> Tuple[int, int, float, float]:
        """Replay the export's reference steps: (actions matched, steps, max input diff, max logit diff)."""
        ok = total = 0
        d_in = d_logit = 0.0
        for chk in self.x["checks"]:
            self.reset()
            n = chk["num_sta"]
            for raw, want_net, want_logits, want_action in zip(chk["raw"], chk["net"], chk["logits"], chk["actions"]):
                _, net = self.scale(raw, n)
                d_in = max(d_in, max(abs(a - b) for a, b in zip(net, want_net)))
                logits, action = self.step(want_net)
                d_logit = max(d_logit, max(abs(a - b) for a, b, m in zip(logits, want_logits, self.masked) if not m))
                ok += action == want_action
                total += 1
        self.reset()
        return ok, total, d_in, d_logit


# --- what the AP measured -----------------------------------------------------------------


def parse_agreements(text: str) -> Dict[str, Tuple[int, int, int]]:
    """MAC -> (wake time, wake interval, wake duration) in us, flow 0, from twt_sta_agreements."""
    out, cur = {}, None
    for line in (text or "").splitlines():
        m = REQUESTER_RE.search(line)
        if m:
            cur = m.group(1).lower()
        m = AGREEMENT_RE.search(line)
        if m and cur and int(m.group(1)) > 0:
            out[cur] = (int(m.group(2)), int(m.group(1)), int(m.group(3)))
    return out


def natural(name: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


class BenchObservation:
    """ap_observation.APObservationBuilder, fed by the AP's probe and agreements."""

    def __init__(self, slots: List[Tuple[str, str]], max_sta: int, first_update_us: float):
        self.slots, self.max_sta, self.first_us = slots, max_sta, first_update_us
        self.n = len(slots)
        self.prev: Optional[List[Dict]] = None
        self.cum_awake = [0.0] * self.n
        self.cum_sleep = [0.0] * self.n
        self.duty = [0.0] * self.n

    def realistic(self, snap: Dict) -> List[Dict]:
        """Per slot, the AP-side counters since the run started, in ns-3's units."""
        out = []
        for name, _ in self.slots:
            s = snap["stations"].get(name, {"heard": False})
            if not s.get("heard"):
                out.append({"bsr": None, "airtime": 0.0, "errors": 0.0, "frames": 0.0, "last": 0.0, "qos": 0.0,
                            "retries": 0, "probe_err": 0, "data": 0, "null": 0, "unique": 0, "never_heard": 0,
                            "ppdus": 0})
                continue
            bsr = s["bsr_queue_ac_be"]
            out.append({
                # for scoring, not for the agent: what was delivered, and what never arrived
                "data": s["data_frames"], "null": s["null_frames"], "unique": s["unique_msdus"],
                "never_heard": s["seq_never_heard"], "ppdus": s["ppdus"],
                "bsr": None if bsr is None else float(min(int(bsr) // 256, 255)),  # ns-3: 256-byte units, 0-255
                "airtime": float(s["airtime_used_us"]),
                "errors": float(s["fcs_error_count"] + s["retries"]),  # stand-in: retries the AP saw
                "frames": float(s["rx_fragment_count"]),
                "last": float(s["last_rx_timestamp_us"] + self.first_us) if s["last_rx_timestamp_us"] > 0 else 0.0,
                "qos": float(s["data_frames"] + s["null_frames"]),
                "retries": s["retries"], "probe_err": s["fcs_error_count"],
            })
        return out

    @staticmethod
    def duties(agreements: Dict[str, Tuple[int, int, int]], slots) -> List[Optional[float]]:
        out = []
        for _, mac in slots:
            a = agreements.get(mac)
            out.append(None if a is None else max(0.0, min(1.0, a[2] / a[1])))
        return out

    def first(self, real: List[Dict], duty: List[float]) -> List[float]:
        self.cum_awake, self.cum_sleep, self.duty = [0.0] * self.n, [0.0] * self.n, list(duty)
        zeros = [0.0] * self.n
        self.prev_out = self._assemble(real, None, zeros, zeros)
        self.prev = real
        return self.prev_out

    def update(self, real: List[Dict], elapsed_ms: float, duty_in_force: List[float]) -> List[float]:
        d_awake = [elapsed_ms * d for d in duty_in_force]
        d_sleep = [elapsed_ms - a for a in d_awake]
        self.cum_awake = [a + b for a, b in zip(self.cum_awake, d_awake)]
        self.cum_sleep = [a + b for a, b in zip(self.cum_sleep, d_sleep)]
        self.duty = list(duty_in_force)
        out = self._assemble(real, self.prev, d_awake, d_sleep)
        self.prev = real
        return out

    def _assemble(self, cur, prev, d_awake, d_sleep) -> List[float]:
        raw = [0.0] * (self.max_sta * F)
        for i, c in enumerate(cur):
            p = prev[i] if prev else None
            raw[i * F:(i + 1) * F] = [
                c["bsr"] or 0.0, c["airtime"], c["errors"], c["frames"], c["last"],
                self.cum_awake[i], self.cum_sleep[i], self.duty[i], c["qos"],
                max(0.0, c["airtime"] - p["airtime"]) if p else 0.0, d_awake[i], d_sleep[i],
                max(0.0, c["qos"] - p["qos"]) if p else 0.0,
            ]
        return raw


# --- the run ------------------------------------------------------------------------------


def schedule_lines(export: Dict, action: List[int], slots) -> List[Tuple[str, int, int, int]]:
    """The agent's action as the bench writes it: name, wake time, interval, duration (us)."""
    s, a = action
    groups = export["mapping"][str(len(slots))][s][a]
    sched = export["schedules"][s]
    return [(name,) + tuple(sched["groups"][g]["bench"]) for (name, _), g in zip(slots, groups)]


def describe(export: Dict, action: List[int], probs: List[List[float]]) -> str:
    s, a = action
    sch, asg = export["schedules"][s], export["assignments"][a]
    wins = ", ".join(f"{g['wake_duration_ms']:g} ms at {g['sp_offset_ms']:g}" for g in sch["groups"])
    return (f"schedule {s} {sch['name']} ({wins}; p={probs[0][s]:.2f}), "
            f"assignment {a} {asg['name']} (p={probs[1][a]:.2f})")


def runner_up(probs: List[List[float]], action: List[int]) -> str:
    alt = []
    for head, (p, pick) in enumerate(zip(probs, action)):
        rest = sorted(((v, k) for k, v in enumerate(p) if k != pick), reverse=True)[:1]
        if rest:
            alt.append(f"{'schedule' if head == 0 else 'assignment'} {rest[0][1]} (p={rest[0][0]:.2f})")
    return ", ".join(alt)


def outliers(net: List[float], slots, clip: float, limit: float = 5.0) -> List[str]:
    """Per input, how many stations fed the network a value training rarely or never produced."""
    out = []
    for k in range(F):
        vals = [net[i * F + k] for i in range(len(slots))]
        far = [v for v in vals if abs(v) >= limit]
        if not far:
            continue
        clipped = sum(abs(v) >= clip - 1e-6 for v in far)
        side = "high" if sum(far) > 0 else "low"
        out.append(f"{NAMES[k]} {side} for {len(far)} of {len(vals)} stations"
                   + (f" ({clipped} at the clip, {clip:g})" if clipped else ""))
    return out


def table(real: List[Dict], raw: List[float], slots, standin_bsr: List[bool], forced: bool = False) -> List[str]:
    """The inputs per station. queue: the Queue Size it last reported, in 256-byte units ('-': none
    yet); a '+' marks a station whose agent input was the training average instead."""
    lines = [f"{'station':<9}{'queue':>7}{'air time':>9}{'frames':>8}{'errors*':>8}{'last heard':>11}"
             f"{'QoS pkts':>9}{'duty':>7}",
             f"{'':<9}{'x256 B':>7}{'ms':>9}{'':>8}{'':>8}{'s':>11}{'':>9}{'':>7}"]
    for i, ((name, _), c) in enumerate(zip(slots, real)):
        duty = raw[i * F + 7]
        queue = ("-" if c["bsr"] is None else f"{c['bsr']:.0f}") + ("+" if standin_bsr[i] else " ")
        lines.append(f"{name:<9}{queue:>7}{c['airtime'] / 1000:>9.1f}{c['frames']:>8.0f}{c['errors']:>8.0f}"
                     f"{c['last'] / 1e6:>11.2f}{c['qos']:>9.0f}{100 * duty:>6.1f}%")
    notes = ["* errors: retries the AP saw, standing in for damaged frames"]
    if any(standin_bsr):
        notes.append("+ queue: the agent got the training average"
                     + (" (--standin-bsr)" if forced else ", as the station reports none"))
    return lines + notes


class Applier:
    """Puts schedules on the AP through the hardware repo's own scripts/apply_twt_config.sh.

    Each schedule is kept as a file in the run's directory: the apply script records the file
    it applied as live/commanded_cfg, and twt_health.sh --repair reads it from there."""

    def __init__(self, repo: str, run_dir: str):
        self.repo = os.path.abspath(repo)
        self.script = os.path.join(self.repo, "scripts", "apply_twt_config.sh")
        self.dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self.history: List[Dict] = []

    def write(self, name: str, lines, header: str) -> str:
        path = os.path.join(self.dir, f"{name}.conf")
        with open(path, "w") as f:
            f.write(f"# {header}\n# name  wake_us  interval_us  duration_us\n")
            f.writelines(f"{n} {w} {i} {d}\n" for n, w, i, d in lines)
        return path

    def apply(self, path: str) -> Tuple[bool, str]:
        out = ""
        for attempt in (1, 2):
            try:
                r = subprocess.run([self.script, path], cwd=self.repo, capture_output=True, text=True,
                                   timeout=180, stdin=subprocess.DEVNULL)
                ok, out = r.returncode == 0, (r.stdout + r.stderr).strip()
            except subprocess.TimeoutExpired:
                ok, out = False, "apply_twt_config.sh timed out after 180 s"
            except OSError as e:
                ok, out = False, f"could not run {self.script}: {e}"
            self.history.append({"file": path, "attempt": attempt, "ok": ok, "output": out[-2000:]})
            if ok:
                return True, out
            time.sleep(3)
        return False, out


def adopted(agreements: Dict[str, Tuple[int, int, int]], lines, slots) -> Dict[str, bool]:
    """Per station: does the AP's agreement hold the wake time, interval and duration commanded?"""
    return {name: agreements.get(mac) == (w, i, d) for (name, mac), (_, w, i, d) in zip(slots, lines)}


def confirm(a, slots, warmup: int, epochs: int, epoch_s: float, restore: str, fixed=None) -> None:
    minutes = (warmup + epochs + 1) * epoch_s / 60
    what = f"fixed schedule {tuple(fixed)}" if fixed else "the agent's schedule"
    print(f"\nLIVE RUN on {a.host}: the AP's schedule changes for about {minutes:.0f} minutes.\n"
          f"  {warmup} epochs on the training warmup schedule, then {what} every epoch for {epochs} "
          f"epochs, one more epoch to see the last one, then {os.path.basename(restore)} back.\n"
          f"  Stations: {', '.join(n for n, _ in slots)}. Only with Ahmed's OK, and nobody else changing the "
          "schedule meanwhile (dashboard, demo.sh).", file=sys.stderr)
    if a.yes:
        return
    if not sys.stdin.isatty():
        raise SystemExit("--live asks for a typed yes: run it in a terminal, or add --yes.")
    if input("Type yes to start: ").strip().lower() != "yes":
        raise SystemExit("not started; nothing was changed.")


def reported_queue_used(r: Dict) -> bool:
    """Whether a logged decision gave the agent a queue size a station reported."""
    return not r.get("standin_bsr") and any(x.get("bsr") is not None for x in r.get("inputs") or [])


def replay_picks(agent: Agent, decisions: List[Dict], shift_us: float, first_s: float,
                 standin: bool = False) -> Tuple[List[Tuple], float]:
    """The agent's picks over logged decision records, from a fresh start, with every heard
    station's "last heard" moved back by shift_us (0: the inputs exactly as logged). Also the
    largest difference from the logged logits, when the inputs are the logged ones. standin: the
    training average for input 1 everywhere, in place of the queue sizes stations reported."""
    agent.reset()
    picks, d_logit = [], 0.0
    for r in decisions:
        n = len(r["slots"])
        raw = list(r["raw"])
        for i in range(n if shift_us else 0):
            j = i * F + 4  # last heard
            if raw[j] > 0:
                v = raw[j] - shift_us
                raw[j] = v if v >= first_s * 1e6 else 0.0  # heard only before the run: as if unheard
        neutral = [i * F for i, x in enumerate(r["inputs"])
                   if x.get("bsr") is None or r.get("standin_bsr") or standin]
        _, net = agent.scale(raw, n, neutral)
        logits, action = agent.step(net)
        if not shift_us and not standin and r.get("logits"):
            d_logit = max([d_logit] + [abs(u - v) for u, v, m in zip(logits, r["logits"], agent.masked) if not m])
        picks.append(tuple(action))
    return picks, d_logit


def replay(agent: Agent, export: Dict, paths: Sequence[str], standin: bool = False) -> List[Dict]:
    """Run the agent again over logged episodes, without the AP.

    First on the inputs exactly as logged: that must give the logged picks, or this agent file is
    not the agent that ran. Then, where a log's "last heard" sits on the chip's clock instead of
    the episode's (runs started before the probe's first frame, runner c64625a and older), once
    more with it moved back by the amount score_runs.clock_offset_us finds (good to a few
    seconds). The same picks mean the clock fault did not change what the agent did. After a
    first different pick the bench would have seen other inputs, so later picks are indicative.

    standin: where the agent was given queue sizes the stations reported, once more with the
    training average in their place, which says what the reports changed."""
    import score_runs as sr
    tl = export["timeline"]
    mine = export["source"]["model_sha256"]
    results: List[Dict] = []
    for path in paths:
        name = os.path.basename(path)
        log = sr.read_log(path)
        decisions = [r for r in log["decisions"] if r.get("raw") is not None and r.get("inputs") is not None]
        if not decisions:
            print(f"{name}: no decisions to replay", file=sys.stderr)
            continue
        first_s, warmup, epoch_s, _ = sr.timing(log, tl)
        shift = sr.clock_offset_us(log, first_s, warmup, epoch_s)
        logged = [tuple(r.get("agent_action") or r["action"]) for r in decisions]
        ran = (decisions[0].get("agent") or (log["header"] or {}).get("agent") or {}).get("model_sha256")
        as_logged, d_logit = replay_picks(agent, decisions, 0.0, first_s)
        same_logged = sum(x == y for x, y in zip(as_logged, logged))
        res = {"episode": name, "label": sr.label_of(log), "decisions": len(decisions), "reproduced": same_logged,
               "logit_diff": d_logit, "clock_offset_s": shift / 1e6, "logged": logged, "corrected": None,
               "same": None, "first_change": None, "standin": None, "standin_same": None,
               "standin_first_change": None}
        print(f"\n{name} ({res['label']}, {len(decisions)} decisions)")
        if ran and ran != mine:
            print(f"  NOTE: it ran model {ran[:12]}; this agent file is model {mine[:12]}.")
        print(f"  as logged:  {same_logged}/{len(decisions)} picks reproduced (logits within {d_logit:.0e})")
        if same_logged != len(decisions):
            print("  WARNING: the log is not reproduced, so the check below says nothing about this episode.")
        if not shift:
            print("  last heard: on the episode's clock; nothing to correct")
        else:
            fixed_picks, _ = replay_picks(agent, decisions, shift, first_s)
            same = sum(x == y for x, y in zip(fixed_picks, logged))
            change = next(((r["decision"], x, y) for r, x, y in zip(decisions, fixed_picks, logged) if x != y), None)
            res.update(corrected=fixed_picks, same=same, first_change=change)
            print(f"  last heard: on the chip's clock, {shift / 1e6:,.0f} s ahead of the episode's")
            print(f"  on the episode's clock the agent picks the same in {same} of {len(decisions)} decisions"
                  + ("" if change is None else
                     f"; the first change is decision {change[0]}: {change[1]} instead of {change[2]} (later "
                     "picks would have met other inputs on the bench, so they are only indicative)"))
        if standin:
            used = sum(1 for r in decisions if reported_queue_used(r))
            if not used:
                print("  queue size: no reported queue size reached the agent; nothing to compare")
            else:
                alt, _ = replay_picks(agent, decisions, 0.0, first_s, standin=True)
                same = sum(x == y for x, y in zip(alt, logged))
                change = next(((r["decision"], x, y) for r, x, y in zip(decisions, alt, logged) if x != y), None)
                res.update(standin=alt, standin_same=same, standin_first_change=change)
                print(f"  queue size: reported in {used} of {len(decisions)} decisions; with the training average "
                      f"instead, the agent picks the same in {same} of {len(decisions)}"
                      + ("" if change is None else
                         f"; the first change is decision {change[0]}: {change[1]} instead of {change[2]} (later "
                         "picks would have met other inputs on the bench, so they are only indicative)"))
        results.append(res)
    hit = [r for r in results if r["corrected"] is not None and r["label"] == "agent"]
    if hit:
        kept = sum(1 for r in hit if r["same"] == r["decisions"] and r["reproduced"] == r["decisions"])
        print(f"\nagent episodes with the clock fault: {len(hit)}; every pick unchanged when it is corrected: {kept}.")
    used = [r for r in results if r["standin"] is not None and r["label"] == "agent"]
    if used:
        kept = sum(1 for r in used if r["standin_same"] == r["decisions"])
        print(f"\nagent episodes that used reported queue sizes: {len(used)}; every pick unchanged with the "
              f"training average instead: {kept}.")
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agent", required=True, help="agent.json from export_agent.py")
    p.add_argument("--host", default="mmap", help="the AP (ssh name)")
    p.add_argument("--roster", default=None, help="config/stations.conf of the hardware repo")
    p.add_argument("--sta", action="append", default=None, help="name=MAC (adds to / overrides the roster)")
    p.add_argument("--epochs", type=int, default=None, help="decisions to make (default: as in training)")
    p.add_argument("--epoch", type=float, default=None, help="seconds per epoch (default: as in training)")
    p.add_argument("--enable", action="store_true", help="switch the AP's probe on first (clears its table)")
    p.add_argument("--log", default=None, help="JSON lines file for every decision (default: beside agent.json)")
    p.add_argument("--check-only", action="store_true", help="check the agent file against its reference steps and stop")
    p.add_argument("--live", action="store_true", help="APPLY the agent's schedules (Ahmed's OK first); default: dry run")
    p.add_argument("--fixed", default=None,
                   help="S,A, or 'best' (ns-3's best fixed schedule): apply it every epoch instead of the agent's "
                        "(a baseline episode; implies --live)")
    p.add_argument("--yes", action="store_true", help="with --live: start without asking")
    p.add_argument("--repo", default=".", help="the hardware repo, for scripts/apply_twt_config.sh (default: here)")
    p.add_argument("--restore", default="config/live/cfg1.conf",
                   help="the schedule put back at the end of a live run, relative to --repo")
    p.add_argument("--replay", nargs="+", metavar="LOG", default=None,
                   help="no AP: run the agent again over these logs, as logged and with any 'last heard' clock "
                        "fault corrected, and say whether its picks change")
    p.add_argument("--standin-bsr", action="store_true",
                   help="give the agent the training average for input 1 (queue size) even where stations "
                        "report one, for A/B runs on one firmware; with --replay, also replay the logs that "
                        "way and say whether the picks change")
    a = p.parse_args(argv)

    t_load = time.time()
    with open(a.agent) as f:
        export = json.load(f)
    agent = Agent(export)
    src, tl = export["source"], export["timeline"]
    print(f"agent: {src.get('run_name')} ({agent.algo}, model {src['model_sha256'][:12]}), {agent.max_sta} station slots, "
          f"trained with {tl.get('trained_num_sta')} stations", file=sys.stderr)
    t = export.get("traffic") or {}
    if "sensor_mean_kbps" in t:
        print(f"trained on traffic: {t['num_sensors']} sensors averaging {t['sensor_mean_kbps']:.0f} kbit/s in "
              f"{t['sensor_packet_bytes']}-byte packets, {t['num_streams']} stream averaging "
              f"{t['stream_mean_kbps']:.0f} kbit/s", file=sys.stderr)
    ok, total, d_in, d_logit = agent.self_check()
    took = (time.time() - t_load) / max(1, total)
    print(f"agent check: {ok}/{total} reference steps give the trained policy's action "
          f"(largest input difference {d_in:.1e}, logit difference {d_logit:.1e}; {took:.2f} s a step)",
          file=sys.stderr)
    if ok != total:
        raise SystemExit("STOP: this runner does not reproduce the trained policy; nothing was read from the AP.")
    if a.check_only:
        return
    if a.replay:
        replay(agent, export, a.replay, standin=a.standin_bsr)
        return
    fixed: Optional[List[int]] = None
    if a.fixed:
        if a.fixed == "best":
            bf = export.get("best_fixed")
            if not bf:
                raise SystemExit("agent.json names no best fixed schedule: export it again where "
                                 "results/best_fixed.json exists, or give --fixed S,A.")
            fixed = [int(v) for v in bf["action"]]
        else:
            try:
                fixed = [int(v) for v in a.fixed.split(",")]
            except ValueError:
                fixed = []
            if len(fixed) != 2:
                raise SystemExit(f"--fixed takes S,A (for example 9,13) or best, not {a.fixed!r}")
        if not (0 <= fixed[0] < agent.dims[0] and 0 <= fixed[1] < agent.dims[1]):
            raise SystemExit(f"--fixed {fixed[0]},{fixed[1]} is outside the action tables {agent.dims}")
        if agent.masked[fixed[0]]:
            raise SystemExit(f"schedule {fixed[0]} is not legal on the bench (a window over "
                             f"{export['hardware']['max_sp_ms']} ms)")
        a.live = True

    epoch_s = a.epoch or tl["epoch_s"]
    epochs = a.epochs or tl["num_epochs"]
    warmup = tl["warmup_steps"]
    stations = fp.stations_from_args(a.roster, a.sta)
    # A closed terminal (SIGHUP) or a kill (SIGTERM) must still put the bench's schedule back:
    # turn both into the same path as Ctrl-C, which ends in the restore below.
    def _stop(signum, frame):
        raise KeyboardInterrupt
    for sig in ("SIGHUP", "SIGTERM"):
        try:
            signal.signal(getattr(signal, sig), _stop)
        except (AttributeError, ValueError, OSError):
            pass
    ap = lp.ApReader(a.host)
    ap.open()
    log = None
    applier: Optional[Applier] = None
    try:
        build = (ap.run(app.BUILD) or "").strip() or "unknown"
        if a.enable and ap.run(f"echo 1 > {app.PARAM}") is None:
            raise SystemExit(f"could not switch the probe on: the driver on {a.host} (build {build}) has none.")
        text = app.read_settled(ap.run)  # the run's clock starts at the first frame after the switch
        if text is None:
            raise SystemExit(f"cannot reach the AP ({a.host}) over ssh. That alone says nothing about the AP: "
                             "check its cable and power.")
        probe, dump, agr = app.split_all(text)
        if "# sta_probe" not in probe:
            raise SystemExit(f"no probe on {a.host}: its driver (build {build}) is not the patched one "
                             "(bench/ap-probe/deploy.sh).")
        base = app.parse_dump(probe)
        if not base["enabled"]:
            raise SystemExit(f"the probe on {a.host} is off (it switches off when the AP reboots). "
                             "Run again with --enable.")
        if not base["glob"].get("clock_us"):
            raise SystemExit(f"the AP has received no frame since the probe was switched on "
                             f"({app.SETTLE_TRIES * app.SETTLE_WAIT_S:.0f} s), so the run has no clock to start "
                             "from. Check the stations are up: ./scripts/demo.sh status")
        associated = set(lp.parse_station_dump(dump))
        slots = sorted(((n, m) for m, n in stations.items() if m in associated), key=lambda t: natural(t[0]))
        absent = sorted((n for m, n in stations.items() if m not in associated), key=natural)
        if not slots:
            raise SystemExit("no station in the roster is associated with the AP.")
        if len(slots) > agent.max_sta:
            raise SystemExit(f"{len(slots)} stations, but the agent has room for {agent.max_sta}.")
        print(f"stations, in the agent's slot order: {', '.join(n for n, _ in slots)}"
              + (f"; left out, not associated: {', '.join(absent)}" if absent else ""), file=sys.stderr)
        if tl.get("trained_num_sta") and tl["trained_num_sta"] != len(slots):
            print(f"NOTE: the agent trained with {tl['trained_num_sta']} stations; the bench has {len(slots)}.",
                  file=sys.stderr)
        restore = os.path.join(os.path.abspath(a.repo), a.restore)
        if a.live:
            if not os.access(os.path.join(a.repo, "scripts", "apply_twt_config.sh"), os.X_OK):
                raise SystemExit(f"no scripts/apply_twt_config.sh in {os.path.abspath(a.repo)}: run from the "
                                 "hardware repo, or pass --repo.")
            if not os.path.isfile(restore):
                raise SystemExit(f"no {restore} to put back at the end; pass --restore.")
            confirm(a, slots, warmup, epochs, epoch_s, restore, fixed)
        log_path = a.log or os.path.join(os.path.dirname(os.path.abspath(a.agent)),
                                         time.strftime("agent_run_%Y%m%d_%H%M%S.jsonl"))
        log = open(log_path, "a")
        log.write(json.dumps({"header": True, "mode": "fixed" if fixed else ("live" if a.live else "dry"),
                              "fixed": fixed, "slots": [n for n, _ in slots], "epoch_s": epoch_s, "warmup": warmup,
                              "epochs": epochs, "first_update_s": tl["first_update_s"],
                              "base_clock_us": base["glob"]["clock_us"],
                              "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "driver_build": build,
                              "agent": {"run": src.get("run_name"), "model_sha256": src["model_sha256"]},
                              "standin_bsr": bool(a.standin_bsr),
                              "energy_model": export.get("energy_model"), "traffic": export.get("traffic")}) + "\n")
        mode = ("LIVE run, fixed schedule " + str(tuple(fixed))) if fixed else ("LIVE run" if a.live else "dry run")
        print(f"{mode} on {a.host} (driver {build}): {warmup} warmup epochs, then {epochs} decisions, "
              f"{epoch_s:.2f} s apart. " + ("" if a.live else "Nothing is sent to the AP. ") + f"Log: {log_path}",
              file=sys.stderr)

        commanded = None  # live: the schedule the runner last put on the AP
        if a.live:
            applier = Applier(a.repo, os.path.splitext(log_path)[0] + "_schedules")
            commanded = schedule_lines(export, tl["warmup_action"], slots)
            path = applier.write("warmup", commanded, f"training warmup schedule {tuple(tl['warmup_action'])}")
            ok, out = applier.apply(path)
            if not ok:
                raise SystemExit(f"could not apply the warmup schedule:\n{out}")
            print(f"applied the warmup schedule {tuple(tl['warmup_action'])}: "
                  + " | ".join(f"{n} {w} {i} {d}" for n, w, i, d in commanded), file=sys.stderr)

        obs = BenchObservation(slots, agent.max_sta, tl["first_update_s"] * 1e6)
        t0, prev_clock = time.time(), base["glob"].get("clock_us", 0)
        prev_duty: Optional[List[float]] = None
        picks: Dict[Tuple[int, int], int] = {}
        last = warmup + epochs if a.live else warmup + epochs - 1  # live: one more epoch, for the last one's effect
        for k in range(1, last + 1):
            time.sleep(max(0.0, t0 + k * epoch_s - time.time()))
            text = ap.run(app.READ_ALL)
            probe, dump, agr = app.split_all(text or "")
            if "# sta_probe" not in probe:
                if a.live:
                    raise SystemExit(f"could not read the AP at {time.time() - t0:.0f} s; stopping the live run.")
                print(f"NOTE: could not read the AP at {time.time() - t0:.0f} s; this epoch is skipped.", file=sys.stderr)
                continue
            now = app.parse_dump(probe)
            if now["glob"].get("frames", 0) < base["glob"].get("frames", 0):
                raise SystemExit("the probe's table was cleared during the run (AP rebooted or re-enabled); start again.")
            snap = app.snapshot(base, now, stations)
            real = obs.realistic(snap)
            agreements = parse_agreements(agr)
            missing: List[str] = []
            took_up: Dict[str, bool] = {}
            if a.live:  # what was commanded is what ns-3 was told; check the AP holds it
                duty = [d / i for _, _, i, d in commanded]
                took_up = adopted(agreements, commanded, slots)
            else:
                found = obs.duties(agreements, slots)
                missing = [n for (n, _), d in zip(slots, found) if d is None]
                duty = [1.0 if d is None else d for d in found]
            clock = now["glob"].get("clock_us", 0)
            elapsed_ms = (clock - prev_clock) / 1000.0 if clock > prev_clock else epoch_s * 1000.0
            prev_clock = clock
            decision = k - warmup + 1
            if decision < 1:
                heard = sum(1 for r in real if r["frames"] > 0)
                print(f"warmup {k} of {warmup}: the AP heard {heard} of {len(slots)} stations"
                      + (f"; warmup schedule held by {sum(took_up.values())} of {len(slots)}" if a.live else ""),
                      file=sys.stderr)
                prev_duty = duty
                continue
            in_force = duty if a.live else (prev_duty or duty)
            raw = obs.first(real, duty) if decision == 1 else obs.update(real, elapsed_ms, in_force)
            prev_duty = duty
            held = f"the AP holds the commanded schedule for {sum(took_up.values())} of {len(slots)} stations"
            if decision > epochs:  # live only: the last schedule's epoch is over; no decision
                log.write(json.dumps({"final": True, "seconds": round(time.time() - t0, 1), "slots": [n for n, _ in slots],
                                      "inputs": real, "raw": raw[:len(slots) * F], "elapsed_ms": elapsed_ms,
                                      "clock_us": clock, "adopted": took_up}) + "\n")
                print(f"\n=== after the last decision, {time.time() - t0:.0f} s after start ===", file=sys.stderr)
                print("\n".join(table(real, raw, slots, [r["bsr"] is None or a.standin_bsr for r in real],
                                       a.standin_bsr)), file=sys.stderr)
                print(held, file=sys.stderr)
                break
            standin = [r["bsr"] is None or a.standin_bsr for r in real]
            neutral = [i * F for i, s in enumerate(standin) if s]
            z, net = agent.scale(raw, len(slots), neutral)
            for j in neutral:  # raw: the training average the network was given (inputs: what the AP had)
                raw[j] = agent.fz_mean[0] + z[j] * agent.fz_den[0]
            if decision == 1:
                agent.reset()
            logits, action = agent.step(net)
            probs = agent.probabilities(logits)
            agent_action = action
            if fixed:  # a baseline: the fixed schedule goes on the AP; the agent's pick is only logged
                action = list(fixed)
            lines = schedule_lines(export, action, slots)
            picks[tuple(agent_action)] = picks.get(tuple(agent_action), 0) + 1

            print(f"\n=== decision {decision} of {epochs}, {time.time() - t0:.0f} s after start ===", file=sys.stderr)
            print("\n".join(table(real, raw, slots, standin, a.standin_bsr)), file=sys.stderr)
            if a.live:
                print(held, file=sys.stderr)
            if missing:
                print(f"NOTE: no TWT agreement on the AP for {', '.join(missing)}: counted as always awake.",
                      file=sys.stderr)
            far = outliers(net, slots, agent.clip)
            if far:
                print(f"far outside training (scaled input beyond +-5): {'; '.join(far)}", file=sys.stderr)
            if fixed:
                print(f"fixed schedule {tuple(fixed)}; the agent would pick {describe(export, agent_action, probs)}",
                      file=sys.stderr)
            else:
                print(f"agent picks {describe(export, action, probs)}", file=sys.stderr)
            applied, apply_out = False, ""
            if a.live:
                path = applier.write(f"decision_{decision:02d}", lines,
                                     f"decision {decision}: action {tuple(action)}, "
                                     + (f"fixed (agent would pick {tuple(agent_action)})" if fixed
                                        else f"agent {src.get('run_name')}"))
                applied, apply_out = applier.apply(path)
                if applied:
                    commanded = lines
            print(("  applied:    " if applied else "  would set:  ")
                  + " | ".join(f"{n} {w} {i} {d}" for n, w, i, d in lines), file=sys.stderr)
            print(f"  next best:  {runner_up(probs, action)}", file=sys.stderr)
            record = {"decision": decision, "seconds": round(time.time() - t0, 1), "wall_time": round(time.time(), 3),
                      "slots": [n for n, _ in slots], "inputs": real, "raw": raw[:len(slots) * F],
                      "net": net[:len(slots) * F], "logits": logits, "action": action, "agent_action": agent_action,
                      "standin_bsr": bool(a.standin_bsr),
                      "mode": "fixed" if fixed else ("live" if a.live else "dry"),
                      "p_schedule": probs[0], "p_assignment": probs[1],
                      "would_set": [list(x) for x in lines], "applied": applied, "elapsed_ms": elapsed_ms,
                      "clock_us": clock,
                      "duty_in_force": in_force if decision > 1 else duty, "adopted": took_up,
                      "agreements": {n: agreements.get(m) for n, m in slots}, "driver_build": build,
                      "agent": {"run": src.get("run_name"), "model_sha256": src["model_sha256"]}}
            if a.live:
                record["apply_output"] = apply_out[-2000:]
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps({"decision": decision, "action": action, "would_set": record["would_set"],
                              "applied": applied}), flush=True)
            if a.live and not applied:
                raise SystemExit(f"could not apply decision {decision}'s schedule; stopping the live run:\n{apply_out}")
        if picks:
            ranked = ", ".join(f"({s}, {a_}) x{c}" for (s, a_), c in sorted(picks.items(), key=lambda t: -t[1]))
            if fixed:
                print(f"\nfixed schedule {tuple(fixed)} every epoch; the agent would have picked: {ranked}.",
                      file=sys.stderr)
            else:
                tail = ("" if a.live else " Nothing was applied: the AP still runs its own schedule.")
                print(f"\nthe agent picked: {ranked}.{tail}", file=sys.stderr)
    except KeyboardInterrupt:
        try:
            print("\nstopped.", file=sys.stderr)
        except OSError:  # the terminal may be gone
            pass
    finally:
        if applier is not None and applier.history:
            # Put back only the stations this run changed. cfg1 also lists stations that are not
            # associated (sta6), which the driver refuses; the apply script then reports failure
            # and leaves live/commanded_cfg naming the agent's last schedule.
            mine = {n for n, _ in slots}
            keep = [l.split()[:4] for l in open(restore) if l.split() and not l.startswith("#")
                    and l.split()[0] in mine and len(l.split()) >= 4]
            target = restore
            if keep:
                target = applier.write("restore_" + os.path.splitext(os.path.basename(restore))[0], keep,
                                       f"{os.path.basename(restore)}, for the stations in this run")
            ok, out = applier.apply(target)
            if ok:
                print(f"put {os.path.basename(restore)} back on the AP.", file=sys.stderr)
            else:
                print(f"WARNING: could not put {os.path.basename(restore)} back:\n{out}\n"
                      "Run ./scripts/demo.sh config 1 now.", file=sys.stderr)
            if log:
                log.write(json.dumps({"restored": os.path.basename(restore), "ok": ok, "output": out[-2000:]}) + "\n")
        ap.close()
        if log:
            log.close()


if __name__ == "__main__":
    main()
