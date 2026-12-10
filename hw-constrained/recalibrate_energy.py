#!/usr/bin/env python3
"""recalibrate_energy.py - Re-measure the reward's energy constants on sensible policies.

Why: the energy term's z-score constants came from the EDA, which ran random legal actions.
Random schedules burn far more energy than any sensible policy, so against that scale every
sensible policy scores at the ceiling (19.93-20.00 of 20 per episode, reward_terms.py) and the
reward cannot tell 44,000 mJ from 66,000 mJ. This script measures the same constants on the
policies an agent actually has to choose between, writes them to a NEW constants file, and
checks that the energy term now separates those policies.

Only the five constants the energy component reads are changed (reward_functions.py,
compute_energy_component); every other constant, so every other reward term, is copied unchanged:

    NORM.delta_energy_mj             per-STA energy per epoch          -z(sum E_i)
    NORM.duty_cycle                  per-STA duty cycle                 -z(mean duty)
    _report_only.sleep_ratio_mean    mean sleep ratio                   sleep term, worst-STA term
    _report_only.jain_sleep_ratio_*  Jain index of the sleep ratios     fairness term

Nothing of Ahmed's is edited: the reward reads the new file through TWT_DERIVED_CONSTANTS,
which ppo-sb3-scripts/run_paths.py already honours.

Steps (from hw-constrained/, EHRL venv active; run WITHOUT TWT_DERIVED_CONSTANTS set, so the
sensible policies, M/D/1 included, behave exactly as in the results):

  1. collect  sensible policies on their own seed block, logging every epoch's per-STA deltas
         python recalibrate_energy.py collect --jobs 6
     Policies: the 20 best fixed schedules (fixed-search stage 1), M/D/1, and every final run
     (runs/*_seed*). 2 episodes each by default: about 80 episodes, ~20 min with 6 jobs.

  2. dial     derive the new constants, write results/derived_constants_energy_recal.json
         python recalibrate_energy.py dial

  3. check    rescore every collected epoch under the old and the new constants
         python recalibrate_energy.py check
     Prints, per policy, energy per packet and the episode energy term (max 20) under both,
     and the rank correlation between the two across policies. Old: the term is flat at ~20.
     New: it should fall as energy per packet rises (correlation close to -1).
     Writes results/report/energy_recal_check.md.

  4. retrain  (optional, hours) LSTM-PPO-HW under the new reward, into runs_recal/
         export TWT_DERIVED_CONSTANTS=$PWD/results/derived_constants_energy_recal.json
         mkdir -p runs_recal/logs
         for s in 1 2 3 4 5 6 7 8 9 10; do echo $s; done | xargs -P 6 -I{} sh -c \\
           'python train_hw.py --algo lstm --seed {} --learning-rate 1e-4 --total-timesteps 15000 \\
              --obs-stats obs_stats.json --out-dir runs_recal > runs_recal/logs/lstm_seed{}.log 2>&1'
     then evaluate on the test seeds (same variable exported):
         python evaluate.py --seeds test --jobs 6 --out results/test_recal.jsonl \\
             --policy "runs:runs_recal/*_seed*[0-9]"
     Energy per delivered packet is a simulator measurement, independent of the reward, so the
     new runs compare directly with the best fixed schedule's 0.508 mJ in the existing results.
     train_hw.py refuses to write recalibrated runs into runs/, and evaluate.py refuses md1
     under the recalibrated file (its decision rule reads NORM.duty_cycle).
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import importlib
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from typing import Dict, List

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PPO_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "ppo-sb3-scripts"))
sys.path.insert(0, _THIS_DIR)
sys.path.insert(0, _PPO_DIR)

import seeds as seedplan  # noqa: E402

RESULTS = os.path.join(_THIS_DIR, "results")
DEFAULT_DATA = os.path.join(RESULTS, "energy_recal_steps.jsonl")
DEFAULT_OUT = os.path.join(RESULTS, "derived_constants_energy_recal.json")
DEFAULT_REPORT = os.path.join(RESULTS, "report", "energy_recal_check.md")
FIXED_SEARCH = os.path.join(RESULTS, "fixed_search.jsonl")

# The per-STA delta keys the energy component reads, plus what the check needs.
STEP_KEYS = ("delta_energy_mj", "delta_awake_time_ms", "delta_sleep_time_ms", "duty_cycle")


# --- 1. collect -----------------------------------------------------------------------------


def top_fixed_specs(k: int, path: str = FIXED_SEARCH) -> List[str]:
    """The k best distinct fixed actions by mean stage-1 return of the fixed-schedule search."""
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run best_fixed.py first (or pass --policy).")
    rets: Dict[str, List[float]] = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            if r.get("ok") and r.get("spec", "").startswith("fixed:"):
                rets.setdefault(r["spec"], []).append(float(r["return"]))
    ranked = sorted(rets, key=lambda s: -np.mean(rets[s]))
    return ranked[:k]


def _record_episode(policy, env, seed: int) -> Dict:
    """One episode, keeping every epoch's per-STA deltas exactly as the reward sees them."""
    from file_comm_env import compute_sta_deltas

    obs, _ = env.reset(seed=int(seed))
    policy.reset()
    steps, info, done = [], {}, False
    while not done:
        prev = env.prev_env
        action = policy.act(obs, env)
        obs, _, terminated, truncated, info = env.step(action)
        deltas = compute_sta_deltas(prev, env.prev_env) if prev else []
        steps.append({
            "action": [int(x) for x in info.get("executed_action", action)],
            "sta": [{k: float(d.get(k, 0.0)) for k in d} for d in deltas],
        })
        done = terminated or truncated
    row = dict(info.get("episode_metrics", {}))
    row["steps"] = steps
    return row


def _collect_task(task) -> Dict:
    spec, seed, settings, opts = task
    import torch

    torch.set_num_threads(1)
    import evaluate as ev
    from hw_env import HwConstrainedTWTEnv

    comm = os.path.join(opts["comm_root"], f"w{os.getpid()}_{seed}")
    env = HwConstrainedTWTEnv(
        comm_dir=comm, step_timeout=opts["step_timeout"], spawn_timeout=opts["step_timeout"],
        runner_script=ev.MOCK_RUNNER if opts["mock"] else None, python_executable=opts["python"],
        **settings,
    )
    try:
        row = _record_episode(ev.build_policy(spec), env, seed)
        row.update({"spec": spec, "label": ev.spec_label(spec), "seed": int(seed), "ok": True})
    except Exception as e:  # noqa: BLE001
        row = {"spec": spec, "label": ev.spec_label(spec), "seed": int(seed), "ok": False,
               "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]}
    finally:
        env.close()
    return row


def cmd_collect(args):
    if os.environ.get("TWT_DERIVED_CONSTANTS", "").strip():
        raise SystemExit("Unset TWT_DERIVED_CONSTANTS first: the data must come from the policies "
                         "as they ran in the results, under the original constants.")
    import evaluate as ev

    if args.policy:
        specs = ev.expand_specs(args.policy)
    else:
        specs = top_fixed_specs(args.top_fixed) + ["md1"]
        try:
            specs += ev.expand_specs([f"runs:{args.runs_glob}"])
        except SystemExit:
            print(f"No finished runs match {args.runs_glob}: using fixed schedules and M/D/1 only "
                  "(the usual case before the first training, e.g. on a new network).", flush=True)
    seeds = seedplan.recal_seeds(args.episodes)
    finished = ev.done_pairs(args.out)
    if args.obs_stats and not os.path.exists(args.obs_stats):
        args.obs_stats = None
    opts = {"comm_root": args.comm_root or f"/tmp/twt_recal_{os.getpid()}", "step_timeout": args.step_timeout,
            "mock": args.mock, "python": args.python}
    tasks = [(sp, sd, ev.env_settings(sp, args), opts) for sd in seeds for sp in specs if (sp, sd) not in finished]
    print(f"{len(specs)} policies x {len(seeds)} seeds (recal block {seeds[0]}..{seeds[-1]}): "
          f"{len(tasks)} episodes to run, {args.jobs} at a time", flush=True)
    if not tasks:
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.jobs, maxtasksperchild=20) as pool, open(args.out, "a") as f:
        for i, row in enumerate(pool.imap_unordered(_collect_task, tasks), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            el = time.time() - t0
            status = (f"energy {row.get('energy_mj', float('nan')):.0f} mJ" if row["ok"] else f"FAILED {row['error']}")
            print(f"[{i}/{len(tasks)}] {row['label']:<24} seed {row['seed']}  {status}  "
                  f"(eta {el / i * (len(tasks) - i) / 60:.0f} min)", flush=True)
    print(f"Wrote {args.out}. Re-run the same command to retry any failed episodes.")


# --- 2. dial --------------------------------------------------------------------------------


def load_rows(path: str) -> List[Dict]:
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run the collect step first.")
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if r.get("ok") and r.get("steps")]
    if not rows:
        raise SystemExit(f"{path} has no finished episodes.")
    return rows


def step_arrays(rows: List[Dict]) -> Dict[str, np.ndarray]:
    """(epochs, STAs) arrays of the per-STA deltas, over every collected epoch."""
    out = {k: [] for k in STEP_KEYS}
    for r in rows:
        for st in r["steps"]:
            if not st["sta"]:
                continue
            for k in STEP_KEYS:
                out[k].append([s.get(k, 0.0) for s in st["sta"]])
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def jains(values: np.ndarray) -> np.ndarray:
    """Per-row Jain index (same formula as 5-dial-constants.py)."""
    total = values.sum(axis=1)
    sq = (values ** 2).sum(axis=1)
    n = values.shape[1]
    return np.where(sq > 0.0, total ** 2 / (n * np.maximum(sq, 1e-12)), 1.0)


def derive(arr: Dict[str, np.ndarray]) -> Dict:
    """The energy component's five constants, measured on the collected epochs."""
    e, d = arr["delta_energy_mj"], arr["duty_cycle"]
    awake, sleep = arr["delta_awake_time_ms"], arr["delta_sleep_time_ms"]
    e_ok = e[np.isfinite(e) & (e >= 0)]
    d_ok = d[np.isfinite(d)]
    sleep_ratio = sleep / np.maximum(awake + sleep, 1e-9)
    j = jains(sleep_ratio)
    return {
        "delta_energy_mj": {"mean": float(e_ok.mean()), "std": float(max(e_ok.std(), 1e-6)), "max": float(e_ok.max())},
        "duty_cycle": {"mean": float(d_ok.mean()), "std": float(max(d_ok.std(), 1e-6)), "max": float(d_ok.max())},
        "sleep_ratio_mean": float(sleep_ratio.mean()),
        "jain_sleep_ratio_mean": float(j.mean()),
        "jain_sleep_ratio_std": float(j.std()),
    }


def build_constants(base: Dict, new: Dict, meta: Dict) -> Dict:
    """Copy of base with only the energy constants replaced, plus a record of what changed."""
    if "_recalibration" in base:
        raise SystemExit("The base constants are already a recalibrated file; pass the original EDA file.")
    out = json.loads(json.dumps(base))
    changed = {}
    for key in ("delta_energy_mj", "duty_cycle"):
        changed[f"NORM.{key}"] = {"old": base["NORM"][key], "new": new[key]}
        out["NORM"][key] = dict(base["NORM"][key], **new[key])
    for key in ("sleep_ratio_mean", "jain_sleep_ratio_mean", "jain_sleep_ratio_std"):
        changed[f"_report_only.{key}"] = {"old": base.get("_report_only", {}).get(key), "new": new[key]}
        out.setdefault("_report_only", {})[key] = new[key]
    out["_recalibration"] = dict(meta, changed=changed)
    return out


def original_constants_path() -> str:
    """The EDA constants the results were produced with (TWT_DERIVED_CONSTANTS ignored)."""
    saved = os.environ.pop("TWT_DERIVED_CONSTANTS", None)
    try:
        import run_paths

        return run_paths.derived_constants_path()
    finally:
        if saved is not None:
            os.environ["TWT_DERIVED_CONSTANTS"] = saved


def cmd_dial(args):
    rows = load_rows(args.data)
    base_path = args.base or original_constants_path()
    base = json.load(open(base_path))
    arr = step_arrays(rows)
    new = derive(arr)
    meta = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "script": "hw-constrained/recalibrate_energy.py",
        "base": os.path.abspath(base_path),
        "data": os.path.abspath(args.data),
        "episodes": len(rows),
        "epochs": int(arr["delta_energy_mj"].shape[0]),
        "policies": sorted({r["label"] for r in rows}),
        "why": "EDA constants were measured on random legal actions; the energy term saturated "
               "for every sensible policy. Re-measured on sensible policies; only the energy "
               "component's constants changed.",
    }
    out = build_constants(base, new, meta)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Base: {base_path}\nData: {len(rows)} episodes, {meta['epochs']} epochs, {len(meta['policies'])} policies\n")
    print(f"{'constant':<34} {'old (EDA, random)':>20} {'new (sensible)':>18}")
    for k, v in out["_recalibration"]["changed"].items():
        for stat in ("mean", "std") if isinstance(v["new"], dict) else (None,):
            o = v["old"].get(stat) if stat else v["old"]
            n = v["new"].get(stat) if stat else v["new"]
            name = f"{k}.{stat}" if stat else k
            print(f"{name:<34} {o if o is None else f'{o:.6g}':>20} {n:>18.6g}")
    print(f"\nWrote {args.out}\nNext: python recalibrate_energy.py check")


# --- 3. check -------------------------------------------------------------------------------


def rescore(rows: List[Dict], constants_path: str) -> Dict[str, Dict]:
    """Per-policy episode sums of the energy term and the return under one constants file."""
    os.environ["TWT_DERIVED_CONSTANTS"] = os.path.abspath(constants_path)
    import reward_functions as rf

    rf = importlib.reload(rf)
    fn = rf.get_reward_function("energy")
    per: Dict[str, Dict[str, List[float]]] = {}
    for r in rows:
        e_term = ret = 0.0
        for st in r["steps"]:
            if not st["sta"]:
                continue
            res = fn(st["sta"], action=tuple(st["action"]))
            e_term += float(res["components"]["raw_energy"])
            ret += float(res["total"])
        p = per.setdefault(r["label"], {"energy_term": [], "return": [], "mj_per_pkt": [], "energy_mj": []})
        p["energy_term"].append(e_term)
        p["return"].append(ret)
        p["mj_per_pkt"].append(float(r.get("energy_per_delivered_packet_mj", np.nan)))
        p["energy_mj"].append(float(r.get("energy_mj", np.nan)))
    return {k: {m: float(np.nanmean(v)) for m, v in d.items()} for k, d in per.items()}


def spearman(x, y) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def cmd_check(args):
    rows = load_rows(args.data)
    base_path = args.base or original_constants_path()
    saved = os.environ.get("TWT_DERIVED_CONSTANTS")
    try:
        old = rescore(rows, base_path)
        new = rescore(rows, args.constants)
    finally:
        if saved is None:
            os.environ.pop("TWT_DERIVED_CONSTANTS", None)
        else:
            os.environ["TWT_DERIVED_CONSTANTS"] = saved
    labels = sorted(old, key=lambda k: old[k]["mj_per_pkt"])
    mjpp = [old[k]["mj_per_pkt"] for k in labels]
    lines = [
        "# Energy term before and after recalibration",
        "",
        f"Episodes: {len(rows)} ({args.data}). Energy term = episode sum of the per-epoch energy "
        f"component (each in -1..+1, so the maximum is the number of epochs, 20 in the study).",
        "",
        "| Policy | mJ / packet | Energy (mJ) | Energy term, old | Energy term, new | Return, old | Return, new |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for k in labels:
        o, n = old[k], new[k]
        lines.append(f"| {k} | {o['mj_per_pkt']:.3f} | {o['energy_mj']:,.0f} | {o['energy_term']:.2f} | "
                     f"{n['energy_term']:.2f} | {o['return']:.3f} | {n['return']:.3f} |")
    s_old = spearman(mjpp, [old[k]["energy_term"] for k in labels])
    s_new = spearman(mjpp, [new[k]["energy_term"] for k in labels])
    spread = lambda d: float(np.ptp([d[k]["energy_term"] for k in labels]))  # noqa: E731
    lines += [
        "",
        f"Spread of the energy term across policies: old {spread(old):.2f}, new {spread(new):.2f}.",
        f"Rank correlation, energy per packet vs energy term: old {s_old:+.2f}, new {s_new:+.2f} "
        "(-1 = the term ranks policies exactly by energy per packet).",
    ]
    ok = np.isfinite(s_new) and s_new < -0.7 and spread(new) >= 2.0
    lines.append("")
    if spread(old) < 1.0:
        lines.append(f"Before: saturated (all policies within {spread(old):.2f} of each other).")
    lines.append("Verdict: the energy term now separates the policies by energy." if ok else
                 "Verdict: NOT fixed. The energy term does not yet rank policies by energy per packet; check the table.")
    text = "\n".join(lines)
    print(text)
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w") as f:
        f.write(text + "\n")
    print(f"\nWrote {args.report}")


# --- CLI ------------------------------------------------------------------------------------


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="Run sensible policies, logging per-epoch per-STA deltas")
    from evaluate import add_common_args

    add_common_args(c)
    c.add_argument("--policy", action="append", help="Policy spec (evaluate.py syntax); default: see --top-fixed")
    c.add_argument("--top-fixed", type=int, default=20, help="Best fixed schedules from the fixed-schedule search")
    c.add_argument("--runs-glob", default="runs/*_seed*[0-9]", help="Final trained runs to include")
    c.add_argument("--episodes", type=int, default=2, help="Episodes per policy, from the recal seed block")
    c.add_argument("--out", default=DEFAULT_DATA)

    d = sub.add_parser("dial", help="Derive the new energy constants")
    d.add_argument("--data", default=DEFAULT_DATA)
    d.add_argument("--base", default=None, help="Original constants (default: the EDA file run_paths finds)")
    d.add_argument("--out", default=DEFAULT_OUT)

    k = sub.add_parser("check", help="Rescore the collected epochs under old and new constants")
    k.add_argument("--data", default=DEFAULT_DATA)
    k.add_argument("--base", default=None)
    k.add_argument("--constants", default=DEFAULT_OUT)
    k.add_argument("--report", default=DEFAULT_REPORT)

    args = p.parse_args(argv)
    {"collect": cmd_collect, "dial": cmd_dial, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
