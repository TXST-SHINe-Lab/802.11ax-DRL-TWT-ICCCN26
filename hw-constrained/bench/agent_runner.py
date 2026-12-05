#!/usr/bin/env python3
"""agent_runner.py - The trained TWT agent on the bench's own measurements, as a dry run.

Runs on the bench host (cnc-rpi) with the Python standard library alone. Every epoch it reads
the AP's driver probe (901-sta-probe), builds the agent's observation the way training built
it, runs the agent, and prints the schedule the agent would pick. It never changes anything on
the AP: the schedule there stays whatever it is.

    python3 ~/probe/agent_runner.py --agent ~/probe/agent.json --roster config/stations.conf

agent.json comes from export_agent.py on the machine that trained the agent (LSTM-PPO-HW or
MLP-PPO-HW, whichever goes to the bench). Before acting,
this replays the reference steps stored in it and stops if its own arithmetic does not give
the trained policy's actions.

Everything the agent sees is measured at the AP, as in training:
  1 queue size        no station reports one: the training average stands in (network input 0)
  2 air time          the S1G duration of every PPDU the AP received from the station
  3 errors            the chip hands over no damaged frames; retries the AP saw stand in
                      (each one means an earlier attempt failed)
  4 frames received   every frame the AP received from the station
  5 last heard        time of its last frame, on the episode's clock
  9 QoS packets       data and null frames, as ns-3 counted them
  6-8, 11-12          the wake windows the AP has installed (its TWT agreements)
Counts run from the start of the run, which stands for the moment ns-3 sent its first
observation; the first decision comes after the same warmup epochs as in training.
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
                            "retries": 0, "probe_err": 0})
                continue
            bsr = s["bsr_queue_ac_be"]
            out.append({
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


def table(real: List[Dict], raw: List[float], slots, standin_bsr: List[bool]) -> List[str]:
    lines = [f"{'station':<9}{'air time':>9}{'frames':>8}{'errors*':>8}{'last heard':>11}{'QoS pkts':>9}{'duty':>7}",
             f"{'':<9}{'ms':>9}{'':>8}{'':>8}{'s':>11}{'':>9}{'':>7}"]
    for i, ((name, _), c) in enumerate(zip(slots, real)):
        duty = raw[i * F + 7]
        lines.append(f"{name:<9}{c['airtime'] / 1000:>9.1f}{c['frames']:>8.0f}{c['errors']:>8.0f}"
                     f"{c['last'] / 1e6:>11.2f}{c['qos']:>9.0f}{100 * duty:>6.1f}%")
    note = "* errors: retries the AP saw, standing in for damaged frames"
    if any(standin_bsr):
        note += "; queue size: the training average"
    return lines + [note]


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
    a = p.parse_args(argv)

    t_load = time.time()
    with open(a.agent) as f:
        export = json.load(f)
    agent = Agent(export)
    src, tl = export["source"], export["timeline"]
    print(f"agent: {src.get('run_name')} ({agent.algo}, model {src['model_sha256'][:12]}), {agent.max_sta} station slots, "
          f"trained with {tl.get('trained_num_sta')} stations", file=sys.stderr)
    ok, total, d_in, d_logit = agent.self_check()
    took = (time.time() - t_load) / max(1, total)
    print(f"agent check: {ok}/{total} reference steps give the trained policy's action "
          f"(largest input difference {d_in:.1e}, logit difference {d_logit:.1e}; {took:.2f} s a step)",
          file=sys.stderr)
    if ok != total:
        raise SystemExit("STOP: this runner does not reproduce the trained policy; nothing was read from the AP.")
    if a.check_only:
        return

    epoch_s = a.epoch or tl["epoch_s"]
    epochs = a.epochs or tl["num_epochs"]
    warmup = tl["warmup_steps"]
    stations = fp.stations_from_args(a.roster, a.sta)
    ap = lp.ApReader(a.host)
    ap.open()
    log = None
    try:
        build = (ap.run(app.BUILD) or "").strip() or "unknown"
        if a.enable and ap.run(f"echo 1 > {app.PARAM}") is None:
            raise SystemExit(f"could not switch the probe on: the driver on {a.host} (build {build}) has none.")
        text = ap.run(app.READ_ALL)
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
        log_path = a.log or os.path.join(os.path.dirname(os.path.abspath(a.agent)),
                                         time.strftime("agent_run_%Y%m%d_%H%M%S.jsonl"))
        log = open(log_path, "a")
        print(f"dry run on {a.host} (driver {build}): {warmup} warmup epochs, then {epochs} decisions, "
              f"{epoch_s:.2f} s apart. Nothing is sent to the AP. Log: {log_path}", file=sys.stderr)

        obs = BenchObservation(slots, agent.max_sta, tl["first_update_s"] * 1e6)
        t0, prev_clock = time.time(), base["glob"].get("clock_us", 0)
        prev_duty: Optional[List[Optional[float]]] = None
        picks: Dict[Tuple[int, int], int] = {}
        for k in range(1, warmup + epochs):
            time.sleep(max(0.0, t0 + k * epoch_s - time.time()))
            text = ap.run(app.READ_ALL)
            probe, dump, agr = app.split_all(text or "")
            if "# sta_probe" not in probe:
                print(f"NOTE: could not read the AP at {time.time() - t0:.0f} s; this epoch is skipped.", file=sys.stderr)
                continue
            now = app.parse_dump(probe)
            if now["glob"].get("frames", 0) < base["glob"].get("frames", 0):
                raise SystemExit("the probe's table was cleared during the run (AP rebooted or re-enabled); start again.")
            snap = app.snapshot(base, now, stations)
            real = obs.realistic(snap)
            duty = obs.duties(parse_agreements(agr), slots)
            missing = [n for (n, _), d in zip(slots, duty) if d is None]
            duty = [1.0 if d is None else d for d in duty]
            clock = now["glob"].get("clock_us", 0)
            elapsed_ms = (clock - prev_clock) / 1000.0 if clock > prev_clock else epoch_s * 1000.0
            prev_clock = clock
            decision = k - warmup + 1
            if decision < 1:
                heard = sum(1 for r in real if r["frames"] > 0)
                print(f"warmup {k} of {warmup}: the AP heard {heard} of {len(slots)} stations", file=sys.stderr)
                prev_duty = duty
                continue
            raw = obs.first(real, duty) if decision == 1 else obs.update(real, elapsed_ms, prev_duty or duty)
            prev_duty = duty
            neutral = [i * F for i, r in enumerate(real) if r["bsr"] is None]
            z, net = agent.scale(raw, len(slots), neutral)
            for j in neutral:  # show the queue size the network was given, not the 0 the AP had
                raw[j] = agent.fz_mean[0] + z[j] * agent.fz_den[0]
            if decision == 1:
                agent.reset()
            logits, action = agent.step(net)
            probs = agent.probabilities(logits)
            lines = schedule_lines(export, action, slots)
            picks[tuple(action)] = picks.get(tuple(action), 0) + 1

            print(f"\n=== decision {decision} of {epochs}, {time.time() - t0:.0f} s after start ===", file=sys.stderr)
            print("\n".join(table(real, raw, slots, [r["bsr"] is None for r in real])), file=sys.stderr)
            if missing:
                print(f"NOTE: no TWT agreement on the AP for {', '.join(missing)}: counted as always awake.",
                      file=sys.stderr)
            far = outliers(net, slots, agent.clip)
            if far:
                print(f"far outside training (scaled input beyond +-5): {'; '.join(far)}", file=sys.stderr)
            print(f"agent picks {describe(export, action, probs)}", file=sys.stderr)
            print("  would set:  " + " | ".join(f"{n} {w} {i} {d}" for n, w, i, d in lines), file=sys.stderr)
            print(f"  next best:  {runner_up(probs, action)}", file=sys.stderr)
            record = {"decision": decision, "seconds": round(time.time() - t0, 1), "wall_time": round(time.time(), 3),
                      "slots": [n for n, _ in slots], "inputs": real, "raw": raw[:len(slots) * F],
                      "net": net[:len(slots) * F], "logits": logits, "action": action,
                      "p_schedule": probs[0], "p_assignment": probs[1],
                      "would_set": [list(x) for x in lines], "applied": False, "elapsed_ms": elapsed_ms,
                      "agreements": {n: d for (n, _), d in zip(slots, duty)}, "driver_build": build,
                      "agent": {"run": src.get("run_name"), "model_sha256": src["model_sha256"]}}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps({"decision": decision, "action": action, "would_set": record["would_set"]}), flush=True)
        if picks:
            ranked = ", ".join(f"({s}, {a_}) x{c}" for (s, a_), c in sorted(picks.items(), key=lambda t: -t[1]))
            print(f"\nthe agent picked: {ranked}. Nothing was applied: the AP still runs its own schedule.",
                  file=sys.stderr)
    except KeyboardInterrupt:
        print("\nstopped.", file=sys.stderr)
    finally:
        ap.close()
        if log:
            log.close()


if __name__ == "__main__":
    main()
