#!/usr/bin/env python3
"""export_agent.py - Package a trained agent (LSTM or MLP) for the bench host, which has no torch.

Run it where the agent was trained (the workstation, in the training venv). It writes one JSON
file with everything bench/agent_runner.py needs to act exactly as the agent did in training:

  * the actor, layer by layer: for LSTM-PPO-HW its LSTM, two tanh layers and the action head;
    for MLP-PPO-HW its LayerNorm/GELU feature extractor, two GELU layers and the action head;
    and the legal-action mask, as the logits it adds
  * the observation scaling: FixedZScore (the run's obs_stats.json) and VecNormalize's statistics
  * the action tables: each schedule's windows as the bench writes them (wake time, interval,
    duration rounded up to 256 us), and the window every station gets under every assignment,
    for every station count the observation has room for
  * the timeline of an episode: first decision after the warmup epochs, epoch length
  * reference checks: raw observation sequences pushed through the real FixedZScore,
    VecNormalize and SB3 policy, with the network inputs, logits and actions they gave.
    agent_runner.py replays them before it trusts its own arithmetic.

    python3 hw-constrained/bench/export_agent.py --out agent.json
    python3 hw-constrained/bench/export_agent.py --run hw-constrained/runs/lstm_lr0.0003_seed4 --out agent.json

Without --run it takes the run analyze.py named for the bench ("Policy for the bench (H2)", in
results/report/stats.json). A run is one train_hw.py directory: model_final.zip,
vecnormalize.pkl and config.json.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pickle
import re
import sys
import time
from typing import Dict, List, Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_HW = os.path.normpath(os.path.join(_HERE, ".."))
_REPO = os.path.normpath(os.path.join(_HW, ".."))
sys.path.insert(0, _HW)

import torch as th  # noqa: E402

import hw_constraints as hwc  # noqa: E402
from ap_observation import FEATURE_NAMES, PER_STA_FEATURES, FixedZScore  # noqa: E402

sys.path.insert(0, os.path.join(_REPO, "exploration-scripts"))
from generate_action_tables import apply_assignment_pattern  # noqa: E402

FORMAT = "twt-agent-export/2"


def f32(a) -> Dict:
    """A float32 array as base64 little-endian bytes, with its shape."""
    arr = np.asarray(a.detach().cpu().numpy() if hasattr(a, "detach") else a, dtype="<f4")
    return {"shape": list(arr.shape), "f32": base64.b64encode(arr.tobytes()).decode("ascii")}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def constants_h(path: str) -> Dict[str, float]:
    """#define NAME value pairs from twt-constants.h (the ns-3 build the agent trained on)."""
    out: Dict[str, float] = {}
    try:
        for m in re.finditer(r"^#define\s+(\w+)\s+([0-9.]+)", open(path).read(), re.M):
            out[m.group(1)] = float(m.group(2))
    except OSError:
        pass
    return out


def app_config(path: str, name: str) -> Dict[str, str]:
    """Fields of a StaApplicationConfig initializer in twt-simulation-config.h, by their comments.

    Each line of the initializer is `value, // field_name: note`."""
    out: Dict[str, str] = {}
    try:
        text = open(path).read()
    except OSError:
        return out
    m = re.search(r"StaApplicationConfig\s+" + re.escape(name) + r"\s*=\s*\{(.*?)\};", text, re.S)
    for line in (m.group(1).splitlines() if m else []):
        f = re.match(r"\s*(.+?),\s*//\s*(\w+)", line)
        if f:
            out[f.group(2)] = f.group(1).strip()
    return out


def training_traffic(consts: Dict[str, float], num_sta: Optional[int]) -> Optional[Dict]:
    """The bench mix ns-3 trained with (apply_hw_patch.py), and the iperf rates that match it on average."""
    if "HW_STREAM_RATE_KBPS" not in consts or not num_sta:
        return None
    streams = int(consts.get("HW_NUM_STREAMS", 1))
    jitter = float(consts.get("HW_RATE_JITTER", 0.5))
    cap = float(consts["HW_STREAM_RATE_KBPS"])
    out = {"num_sensors": num_sta - streams, "num_streams": streams, "stream_cap_kbps": cap, "rate_jitter": jitter,
           "stream_mean_kbps": cap * (1.0 - jitter / 2.0)}
    cfg = app_config(os.path.join(_REPO, "twt-simulation-config.h"), "IOT_SENSOR_CONFIG")
    try:
        ms = lambda v: float(re.search(r"MilliSeconds\(([0-9.]+)\)", v).group(1))  # noqa: E731
        rate = float(cfg["traffic_rate_bps"]) / 1000.0
        on, off = ms(cfg["on_time_mean"]), ms(cfg["off_time_mean"])
        out.update(sensor_peak_kbps=rate, sensor_on_ms=on, sensor_period_ms=on + off,
                   sensor_packet_bytes=int(cfg["packet_size_bytes"]), sensor_mean_kbps=rate * on / (on + off))
    except (KeyError, AttributeError, ValueError):
        pass
    return out


def energy_model(consts: Dict[str, float]) -> Optional[Dict[str, float]]:
    """ns-3's radio current model (twt-constants.h), for the bench's energy estimate."""
    keys = {"idle_ma": "PHY_STATE_IDLE_MA", "cca_busy_ma": "PHY_STATE_CCA_BUSY_MA", "rx_ma": "PHY_STATE_RX_MA",
            "tx_ma": "PHY_STATE_TX_MA", "sleep_ma": "PHY_STATE_SLEEP_MA", "voltage_v": "BATTERY_VOLTAGE_V"}
    if not all(v in consts for v in keys.values()):
        return None
    return {k: float(consts[v]) for k, v in keys.items()}


def best_fixed(path: str) -> Optional[Dict]:
    """The best fixed legal schedule best_fixed.py found in ns-3, if it has been run."""
    try:
        d = json.load(open(path))
    except (OSError, ValueError):
        return None
    top = (d.get("stage2") or [{}])[0]
    return {"action": [int(d["schedule"]), int(d["assignment"])], "wake_durations_ms": d.get("wake_durations_ms"),
            "ns3": {k: top.get(k) for k in ("mean_return", "std_return", "energy_mj", "packets_rx_ap")}}


def find_obs_stats(given: Optional[str], run_dir: str) -> Optional[str]:
    """The run's obs_stats.json: as recorded (it may be relative to where training started)."""
    if not given:
        return None
    for cand in (given, os.path.join(run_dir, given), os.path.join(_HW, given), os.path.join(_REPO, given),
                 os.path.join(run_dir, os.path.basename(given)), os.path.join(_HW, os.path.basename(given))):
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def layers_of(seq) -> List[Dict]:
    """An nn.Sequential as the operations agent_runner.py knows."""
    out = []
    for mod in seq:
        name = type(mod).__name__
        if name == "Linear":
            out.append({"op": "linear", "W": f32(mod.weight), "b": f32(mod.bias)})
        elif name == "LayerNorm":
            if len(mod.normalized_shape) != 1 or not mod.elementwise_affine:
                raise SystemExit("agent_runner.py knows LayerNorm over the last dimension, with weight and bias")
            out.append({"op": "layernorm", "w": f32(mod.weight), "b": f32(mod.bias), "eps": float(mod.eps)})
        elif name == "GELU":
            out.append({"op": "gelu_tanh" if getattr(mod, "approximate", "none") == "tanh" else "gelu"})
        elif name in ("Tanh", "ReLU"):
            out.append({"op": name.lower()})
        elif name == "Flatten":
            continue
        else:
            raise SystemExit(f"the actor has a {name} layer; agent_runner.py does not know it")
    return out


def actor(policy) -> List[Dict]:
    """The actor from observation to logits: features, LSTM if any, hidden layers, action head."""
    shared = getattr(policy, "share_features_extractor", True)
    fe = policy.features_extractor if shared else policy.pi_features_extractor
    ops: List[Dict] = []
    if type(fe).__name__ != "FlattenExtractor":
        net = getattr(fe, "net", None)
        if net is None or type(net).__name__ != "Sequential":
            raise SystemExit(f"feature extractor {type(fe).__name__} has no .net Sequential to export")
        ops += layers_of(net)
    lstm = getattr(policy, "lstm_actor", None)
    if lstm is not None:
        if lstm.num_layers != 1 or lstm.bidirectional:
            raise SystemExit("agent_runner.py runs a single-layer, one-direction LSTM")
        ops.append({"op": "lstm", "hidden": lstm.hidden_size, "W_ih": f32(lstm.weight_ih_l0),
                    "W_hh": f32(lstm.weight_hh_l0), "b_ih": f32(lstm.bias_ih_l0), "b_hh": f32(lstm.bias_hh_l0)})
    ops += layers_of(policy.mlp_extractor.policy_net)
    ops.append({"op": "linear", "W": f32(policy.action_net.weight), "b": f32(policy.action_net.bias)})
    return ops


def logits_by_hand(policy, net: np.ndarray, hc, bias: np.ndarray):
    """One step of the actor with torch, for the logits (predict() returns only the action)."""
    with th.no_grad():
        x = th.as_tensor(net)
        shared = getattr(policy, "share_features_extractor", True)
        x = (policy.features_extractor if shared else policy.pi_features_extractor)(x)
        lstm = getattr(policy, "lstm_actor", None)
        if lstm is not None:
            out, hc = lstm(x.unsqueeze(0), hc)
            x = out.squeeze(0)
        latent = policy.mlp_extractor.forward_actor(x)
        logits = policy.action_net(latent).squeeze(0).numpy().astype(np.float64)
    return logits + bias, hc


def mappings(schedules: List[Dict], assignments: List[Dict], max_sta: int) -> Dict[str, List]:
    """For n stations: [schedule][assignment] -> group index of station 0..n-1, as ns-3 was told."""
    out: Dict[str, List] = {}
    for n in range(1, max_sta + 1):
        per_s = []
        for sch in schedules:
            groups = sch["groups"]
            index = {g["group_id"]: k for k, g in enumerate(groups)}
            per_a = []
            for pat in assignments:
                by_sta = [None] * n
                for sta, gid in apply_assignment_pattern(pat, n, len(groups)):
                    if 0 <= sta < n:
                        by_sta[sta] = index.get(gid)
                if any(g is None for g in by_sta):
                    raise SystemExit(f"assignment {pat.get('assignment_id')} leaves a station without a window "
                                     f"in schedule {sch.get('schedule_id')} with {n} stations")
                per_a.append(by_sta)
            per_s.append(per_a)
        out[str(n)] = per_s
    return out


def reference_checks(model, recurrent: bool, bias: np.ndarray, mask: np.ndarray, fz: FixedZScore, vn,
                     max_sta: int, counts: List[int], steps: int, seed: int) -> List[Dict]:
    """Sequences of raw observations, through the real scaling and the SB3 policy."""
    policy = model.policy
    rng = np.random.default_rng(seed)
    dims = list(policy.action_dist.action_dims)
    checks = []
    for n in counts:
        raws, nets, logits_all, actions = [], [], [], []
        state, start, hc = None, np.ones((1,), dtype=bool), None
        for t in range(steps):
            # Plausible raw inputs: each feature around its training mean, never negative.
            raw = np.zeros(max_sta * PER_STA_FEATURES, dtype=np.float32)
            rows = np.maximum(0.0, fz.mean + fz.std * rng.normal(0.0, 1.5, size=(n, PER_STA_FEATURES)))
            raw[: n * PER_STA_FEATURES] = rows.reshape(-1)
            z = fz(raw, n)
            net = vn.normalize_obs(z[None, :]).astype(np.float32) if vn.norm_obs else z[None, :]
            if recurrent:
                action, state = model.predict(net, state=state, episode_start=start, deterministic=True)
                if t == 0:
                    hidden = policy.lstm_actor.hidden_size
                    hc = (th.zeros(1, 1, hidden), th.zeros(1, 1, hidden))
            else:
                action, _ = model.predict(net, action_masks=mask[None, :], deterministic=True)
            logits, hc = logits_by_hand(policy, net, hc, bias)
            by_hand = [int(np.argmax(seg)) for seg in np.split(logits, np.cumsum(dims)[:-1])]
            if by_hand != [int(v) for v in np.asarray(action).reshape(-1)]:
                raise SystemExit(f"the hand-computed actor disagrees with SB3's predict() at step {t}: "
                                 f"{by_hand} vs {action}; the policy is not the one this exporter expects")
            raws.append([float(v) for v in raw])
            nets.append([float(v) for v in net.reshape(-1)])
            logits_all.append([float(v) for v in logits])
            actions.append(by_hand)
            start = np.zeros((1,), dtype=bool)
        checks.append({"num_sta": n, "raw": raws, "net": nets, "logits": logits_all, "actions": actions})
    return checks


def resolve_run(arg: str) -> str:
    """'bench' -> the run analyze.py chose for the bench; anything else is a run directory."""
    if arg != "bench":
        return os.path.abspath(arg)
    stats = os.path.join(_HW, "results", "report", "stats.json")
    try:
        chosen = json.load(open(stats))["bench_policy"]
    except (OSError, ValueError, KeyError):
        import glob
        found = sorted(os.path.dirname(m) for m in glob.glob(os.path.join(_HW, "runs*", "*", "model_final.zip")))
        raise SystemExit(f"{stats} names no policy for the bench (analyze.py writes it), so name the run with "
                         "--run <dir>. Runs here:\n  " + ("\n  ".join(found) or "(none)"))
    print(f"the run analyze.py chose for the bench: {chosen.get('agent')} seed {chosen.get('seed')}, "
          f"mean test return {chosen.get('mean_test_return')}", file=sys.stderr)
    return chosen["dir"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="bench", help="a train_hw.py run directory (default: the one analyze.py chose)")
    p.add_argument("--model", default="model_final.zip", help="model file in the run directory")
    p.add_argument("--vecnorm", default="vecnormalize.pkl", help="VecNormalize file in the run directory")
    p.add_argument("--obs-stats", default=None, help="obs_stats.json, if the run's config can't find it")
    p.add_argument("--out", default="agent.json")
    p.add_argument("--check-steps", type=int, default=10, help="steps per reference sequence")
    p.add_argument("--best-fixed", default=os.path.join(_HW, "results", "best_fixed.json"),
                   help="best_fixed.py's result, for agent_runner.py --fixed best")
    a = p.parse_args(argv)

    run = resolve_run(a.run)
    model_path, vn_path = os.path.join(run, a.model), os.path.join(run, a.vecnorm)
    for path in (model_path, vn_path):
        if not os.path.isfile(path):
            raise SystemExit(f"no {path}")
    try:
        config = json.load(open(os.path.join(run, "config.json")))
    except OSError:
        raise SystemExit(f"no config.json in {run}: is it a train_hw.py run directory?")
    args = config.get("args", {})
    algo = args.get("algo")
    if algo not in ("lstm", "mlp"):
        raise SystemExit(f"{run} is a '{algo}' run; agent_runner.py runs the LSTM and MLP agents of train_hw.py")
    if args.get("mock"):
        print("WARNING: this run trained on the stand-in runner (--mock), not ns-3: its policy means nothing.",
              file=sys.stderr)

    if algo == "lstm":
        from sb3_contrib import RecurrentPPO  # noqa: E402  (finds masked_lstm_policy on sys.path)
        model = RecurrentPPO.load(model_path, device="cpu")
    else:
        sys.path.insert(0, os.path.join(_REPO, "ppo-sb3-scripts"))  # EnhancedFeatureExtractor, as train_hw.py
        from sb3_contrib import MaskablePPO  # noqa: E402
        model = MaskablePPO.load(model_path, device="cpu")
    policy = model.policy.eval()
    obs_dim = int(policy.observation_space.shape[0])
    if obs_dim % PER_STA_FEATURES:
        raise SystemExit(f"the policy takes {obs_dim} inputs, not a multiple of {PER_STA_FEATURES}")
    max_sta = obs_dim // PER_STA_FEATURES
    dims = [int(d) for d in policy.action_dist.action_dims]

    with open(vn_path, "rb") as f:
        vn = pickle.load(f)
    stats_path = a.obs_stats or find_obs_stats(args.get("obs_stats"), run)
    if args.get("obs_stats") and not stats_path:
        raise SystemExit(f"the run was trained with --obs-stats {args.get('obs_stats')}, which isn't there now. "
                         "Pass its path with --obs-stats.")
    fz = FixedZScore.load(stats_path) if stats_path else FixedZScore.identity()
    if not stats_path:
        print("WARNING: the run used no obs_stats.json; the export scales nothing before VecNormalize, as it did.",
              file=sys.stderr)

    schedule_table, assignment_table = hwc.load_tables()
    schedules, assignments = schedule_table["schedules"], assignment_table["assignments"]
    if [len(schedules), len(assignments)] != dims:
        raise SystemExit(f"the policy has {dims} actions, the tables {len(schedules)} x {len(assignments)}")
    wake_ms = float(args.get("wake_interval_ms", hwc.BEACON_INTERVAL_MS))
    max_sp = float(args.get("max_sp_ms", hwc.MAX_SP_DURATION_MS))
    sched_out = []
    for i, s in enumerate(schedules):
        groups = [{"group_id": g["group_id"], "wake_duration_ms": float(g["wake_duration_ms"]),
                   "sp_offset_ms": float(g.get("sp_offset_ms", 0.0)),
                   "bench": [int(round(float(g.get("sp_offset_ms", 0.0)) * 1000)), int(round(wake_ms * 1000)),
                             hwc.hardware_wake_duration_us(float(g["wake_duration_ms"]))]}
                  for g in s["groups"]]
        sched_out.append({"id": s.get("schedule_id"), "name": s.get("name"), "groups": groups,
                          "legal": hwc.is_schedule_legal(i, max_sp)})
    assign_out = [{"id": x.get("assignment_id"), "name": x.get("name"), "pattern": x.get("pattern_type")}
                  for x in assignments]

    consts = constants_h(os.path.join(_REPO, "twt-constants.h"))
    epoch_s = float(args.get("epoch_s", 25.0))
    epoch_bi = int(round(epoch_s * 1000.0 / wake_ms))
    if consts.get("TWT_UPDATE_INTERVAL_BI") not in (None, float(epoch_bi)):
        print(f"WARNING: twt-constants.h here says TWT_UPDATE_INTERVAL_BI {consts['TWT_UPDATE_INTERVAL_BI']:.0f}, "
              f"the run says {epoch_s} s epochs ({epoch_bi} BI); using the run's.", file=sys.stderr)
    start_bi = int(consts.get("TWT_UPDATE_START_BI", 90))
    timeline = {
        "beacon_interval_ms": wake_ms,
        "epoch_bi": epoch_bi, "epoch_s": epoch_bi * wake_ms / 1000.0,
        "first_update_bi": start_bi, "first_update_s": start_bi * wake_ms / 1000.0,
        "warmup_steps": int(args.get("warmup_steps", 2)), "num_epochs": int(args.get("num_epochs", 20)),
        "warmup_action": list(hwc.clip_action((0, 0), max_sp)),
        "trained_num_sta": int(consts["ACTIVE_NUM_STA"]) if "ACTIVE_NUM_STA" in consts else None,
    }
    traffic = training_traffic(consts, timeline["trained_num_sta"])

    # The legal-action mask as logits: the LSTM policy carries it as a buffer, MaskablePPO takes
    # it from the env at every step (the same constant mask, hw_constraints).
    mask = np.asarray(hwc.multidiscrete_action_mask(max_sp), dtype=bool)
    own = getattr(policy, "action_logit_bias", None)
    bias = (own.detach().cpu().numpy().astype(np.float64) if own is not None
            else np.where(mask, 0.0, -1e8))
    if own is not None and not np.array_equal(bias < -1e6, ~mask):
        raise SystemExit("the policy's own mask differs from hw_constraints' mask")
    ops = actor(policy)
    counts = sorted({n for n in (timeline["trained_num_sta"] or 5, 5, 6) if 1 <= n <= max_sta})
    checks = reference_checks(model, algo == "lstm", bias, mask, fz, vn, max_sta, counts, a.check_steps, seed=7331)

    export = {
        "format": FORMAT,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": {"run": run, "model": os.path.basename(model_path), "model_sha256": sha256(model_path),
                   "vecnormalize_sha256": sha256(vn_path), "obs_stats": stats_path,
                   "obs_stats_sha256": sha256(stats_path) if stats_path else None,
                   "run_name": config.get("run_name"), "trained_args": args, "versions": config.get("versions")},
        "observation": {"max_sta": max_sta, "per_sta": PER_STA_FEATURES, "feature_names": FEATURE_NAMES},
        "fixed_zscore": {"mean": [float(v) for v in fz.mean], "std": [float(v) for v in fz.std], "eps": fz.eps},
        "vecnormalize": {"norm_obs": bool(vn.norm_obs), "mean": [float(v) for v in vn.obs_rms.mean],
                         "var": [float(v) for v in vn.obs_rms.var], "epsilon": float(vn.epsilon),
                         "clip_obs": float(vn.clip_obs)},
        "policy": {"algo": algo, "ops": ops, "logit_bias": [float(v) for v in bias], "action_dims": dims},
        "hardware": {"max_sp_ms": max_sp, "sp_granularity_us": hwc.SP_GRANULARITY_US},
        "schedules": sched_out,
        "assignments": assign_out,
        "mapping": mappings(schedules, assignments, max_sta),
        "timeline": timeline,
        "traffic": traffic,
        "energy_model": energy_model(consts),
        "best_fixed": best_fixed(a.best_fixed),
        "checks": checks,
    }
    with open(a.out, "w") as f:
        json.dump(export, f, separators=(",", ":"))
    size = os.path.getsize(a.out) / 1e6
    print(f"wrote {a.out} ({size:.1f} MB): {config.get('run_name')} ({algo}), {max_sta} station slots, "
          f"{sum(len(c['actions']) for c in checks)} reference steps for {counts} stations")
    print(f"  model sha256 {export['source']['model_sha256'][:16]}..., obs stats: {stats_path or 'none'}")
    print(f"  episode: {timeline['warmup_steps']} warmup + {timeline['num_epochs']} epochs of "
          f"{timeline['epoch_s']:.2f} s, trained with {timeline['trained_num_sta']} stations")
    if traffic and "sensor_mean_kbps" in traffic:
        t = traffic
        print(f"  traffic it trained on: {t['num_sensors']} sensors averaging {t['sensor_mean_kbps']:.0f} kbit/s "
              f"({t['sensor_peak_kbps']:.0f} kbit/s for {t['sensor_on_ms']:.0f} ms of every {t['sensor_period_ms']:.0f}, "
              f"{t['sensor_packet_bytes']}-byte packets) + {t['num_streams']} stream averaging "
              f"{t['stream_mean_kbps']:.0f} kbit/s (at most {t['stream_cap_kbps']:.0f}); each rate redrawn per "
              f"episode, +-{100 * t['rate_jitter']:.0f}%")
        print(f"  the same averages on the bench: iperf.bandwidth {t['sensor_mean_kbps']:.0f} on the "
              f"{t['num_sensors']} sensor stations, {t['stream_mean_kbps']:.0f} on the last "
              f"{t['num_streams']} (the stream)")
    elif traffic is None:
        print("  no bench traffic mix in twt-constants.h (HW_STREAM_RATE_KBPS): not the patched ns-3 build?")
    bf = export["best_fixed"]
    if bf:
        print(f"  best fixed schedule in ns-3: {tuple(bf['action'])} (wake {bf['wake_durations_ms']} ms), "
              "for agent_runner.py --fixed best")
    else:
        print(f"  no {a.best_fixed}: agent_runner.py --fixed needs the schedule given as S,A")


if __name__ == "__main__":
    main()
