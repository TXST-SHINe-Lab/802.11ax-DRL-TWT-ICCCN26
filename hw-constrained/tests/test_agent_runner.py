"""bench/export_agent.py and bench/agent_runner.py.

A freshly initialised LSTM agent of the trained architecture is saved as a train_hw.py run
(model, VecNormalize statistics, obs_stats.json, config.json), exported, and then:
  * the stdlib runner must reproduce SB3's actions and logits on the export's reference steps;
  * its observation must equal ap_observation.APObservationBuilder's for the same inputs;
  * a whole dry run against a stand-in AP (an `ssh` on PATH serving the probe, the station
    dump and the TWT agreements) must decide every epoch and send nothing to the AP.
"""

import base64
import json
import os
import subprocess
import sys

import numpy as np
import pytest

th = pytest.importorskip("torch")
pytest.importorskip("sb3_contrib")

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(HW, "bench")
sys.path.insert(0, HW)
sys.path.insert(0, BENCH)

import agent_runner as ar  # noqa: E402
import score_runs  # noqa: E402,F401
import ap_observation as apo  # noqa: E402
import hw_constraints as hwc  # noqa: E402

KVER_BUILD = "f4c2883315aa"
STAS = [("sta1", "28:d0:43:80:fb:5d"), ("sta2", "28:d0:43:80:fd:2e"), ("sta3", "28:d0:43:80:f6:8c"),
        ("sta4", "28:d0:43:80:fe:25"), ("sta5", "28:d0:43:80:f8:81"), ("sta6", "28:d0:43:80:fc:ff")]


@pytest.fixture(scope="module", params=["lstm", "mlp"])
def export(request, tmp_path_factory):
    import gymnasium as gym
    import torch.nn as nn
    from gymnasium import spaces
    from sb3_contrib import MaskablePPO, RecurrentPPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from masked_lstm_policy import MaskedRecurrentActorCriticPolicy

    sys.path.insert(0, os.path.join(os.path.dirname(HW), "ppo-sb3-scripts"))
    from train_ppo_V1 import EnhancedFeatureExtractor
    algo = request.param

    class Blank(gym.Env):
        observation_space = spaces.Box(-np.inf, np.inf, shape=(apo.MAX_STA * apo.PER_STA_FEATURES,), dtype=np.float32)
        action_space = spaces.MultiDiscrete([hwc.num_schedules(), hwc.num_assignments()])

        def reset(self, seed=None, options=None):
            return np.zeros(self.observation_space.shape, np.float32), {}

        def step(self, action):
            return np.zeros(self.observation_space.shape, np.float32), 0.0, False, True, {}

    run = tmp_path_factory.mktemp("run")
    venv = VecNormalize(DummyVecEnv([Blank]), clip_obs=10.0)
    rng = np.random.default_rng(1)
    venv.obs_rms.mean = rng.normal(0, 0.5, apo.MAX_STA * 13)
    venv.obs_rms.var = rng.uniform(0.2, 3.0, apo.MAX_STA * 13)
    th.manual_seed(3)
    if algo == "lstm":  # as train_hw.py builds each agent
        model = RecurrentPPO(MaskedRecurrentActorCriticPolicy, venv, n_steps=8, seed=3, device="cpu",
                             policy_kwargs=dict(lstm_hidden_size=256, n_lstm_layers=1, shared_lstm=False,
                                                enable_critic_lstm=True, net_arch=dict(pi=[256, 256], vf=[256, 256]),
                                                action_mask=hwc.multidiscrete_action_mask().tolist()))
    else:
        model = MaskablePPO("MlpPolicy", venv, n_steps=8, seed=3, device="cpu",
                            policy_kwargs=dict(features_extractor_class=EnhancedFeatureExtractor,
                                               features_extractor_kwargs=dict(features_dim=256),
                                               net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=nn.GELU,
                                               ortho_init=True))
    with th.no_grad():  # weights big enough that the heads have clear favourites
        for p in model.policy.parameters():
            p.mul_(3.0)
    model.save(str(run / "model_final.zip"))
    venv.save(str(run / "vecnormalize.pkl"))
    stats = run / "obs_stats.json"
    apo.FixedZScore(np.array([0.0, 4e5, 30, 900, 3e8, 1e5, 4e5, 0.3, 900, 4e4, 7e3, 2e4, 100.0]),
                    np.array([1.0, 3e5, 40, 800, 2e8, 8e4, 3e5, 0.2, 800, 3e4, 5e3, 1e4, 90.0])).save(str(stats))
    json.dump({"run_name": f"test_{algo}", "args": {"algo": algo, "obs_stats": str(stats), "warmup_steps": 2,
                                                 "num_epochs": 3, "epoch_s": 25.0, "wake_interval_ms": 102.4}},
              open(run / "config.json", "w"))
    out = run / "agent.json"
    r = subprocess.run([sys.executable, os.path.join(BENCH, "export_agent.py"), "--run", str(run), "--out", str(out),
                        "--check-steps", "6"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    return json.load(open(out)), str(out), model, venv


def test_the_runner_reproduces_the_trained_policy(export):
    data, _, _, _ = export
    ok, total, d_in, d_logit = ar.Agent(data).self_check()
    assert total == sum(len(c["actions"]) for c in data["checks"]) > 0
    assert ok == total and d_in < 1e-5 and d_logit < 1e-4


def test_a_damaged_agent_file_is_refused(export, tmp_path):
    data, _, _, _ = export
    broken = json.loads(json.dumps(data))
    # Push a legal schedule the policy did not pick at the first reference step to the top.
    picked = data["checks"][0]["actions"][0][0]
    other = next(k for k in range(2, 20) if k != picked)
    b = broken["policy"]["ops"][-1]["b"]  # the action head
    vals = np.frombuffer(base64.b64decode(b["f32"]), dtype="<f4").copy()
    vals[other] += 1e3
    b["f32"] = base64.b64encode(vals.astype("<f4").tobytes()).decode()
    path = tmp_path / "broken.json"
    json.dump(broken, open(path, "w"))
    with pytest.raises(SystemExit) as e:
        ar.main(["--agent", str(path), "--check-only"])
    assert "does not reproduce the trained policy" in str(e.value)


def test_runner_decisions_match_sb3_on_live_like_inputs(export):
    """Inputs the bench will produce, through both pipelines: same actions, same logits."""
    data, _, model, venv = export
    agent = ar.Agent(data)
    fz = apo.FixedZScore(np.array(data["fixed_zscore"]["mean"]), np.array(data["fixed_zscore"]["std"]))
    rng = np.random.default_rng(5)
    state, start = None, np.ones((1,), dtype=bool)
    for t in range(8):
        raw = np.zeros(agent.dim, np.float32)
        raw[: 5 * 13] = np.abs(rng.normal(1.0, 1.0, 5 * 13)) * np.tile(fz.mean + fz.std, 5)
        z = fz(raw, 5)
        net = venv.normalize_obs(z[None, :]).astype(np.float32)
        if data["policy"]["algo"] == "lstm":
            want, state = model.policy.predict(net, state=state, episode_start=start, deterministic=True)
        else:
            want, _ = model.predict(net, action_masks=hwc.multidiscrete_action_mask()[None, :], deterministic=True)
        start = np.zeros((1,), dtype=bool)
        _, mine = agent.scale(raw.tolist(), 5)
        assert np.allclose(mine, net[0], atol=1e-5)
        _, action = agent.step(mine)
        assert action == [int(v) for v in np.asarray(want).reshape(-1)]


def test_queue_size_stand_in_feeds_the_network_its_training_average(export):
    data, _, _, _ = export
    agent = ar.Agent(data)
    raw = [100.0] * agent.dim
    _, net = agent.scale(raw, 5, neutral=[i * 13 for i in range(5)])
    assert all(abs(net[i * 13]) < 1e-6 for i in range(5)) and any(abs(net[i * 13 + 1]) > 1e-3 for i in range(5))


def test_bench_observation_matches_the_training_builder():
    """Same AP counters and the same commanded windows give the same 13 numbers per station."""
    slots = STAS[:5]
    action = (9, 12)
    dur = apo.commanded_durations_ms(action, 5)
    agreements = {m: (0, 102400, int(round(d * 1000))) for (_, m), d in zip(slots, dur)}

    def realistic(t):
        return [{"bsr": 3.0, "airtime": 1e4 * t * (i + 1), "errors": 2.0 * t, "frames": 90.0 * t * (i + 1),
                 "last": 9.216e6 + t * 25e6 - i * 1e5, "qos": 88.0 * t * (i + 1)} for i in range(5)]

    def env(t):
        return {"num_sta": 5, "simulation_time_sec": 9.216 + t * 24.9856,
                "sta_observations": [{"realistic": {"bsr_queue_ac_be": r["bsr"], "airtime_used_us": r["airtime"],
                                                    "fcs_error_count": r["errors"], "rx_fragment_count": r["frames"],
                                                    "last_rx_timestamp_us": r["last"],
                                                    "packets_received_at_ap": r["qos"]},
                                      "oracle": {"awake_time_ms": 1e9}} for r in realistic(t)]}

    builder = apo.APObservationBuilder(max_sta=apo.MAX_STA)
    bench = ar.BenchObservation(slots, apo.MAX_STA, 9.216e6)
    duty = bench.duties(agreements, slots)
    want = builder.reset(env(2), action)
    got = bench.first(realistic(2), duty)
    assert np.allclose(got, want, rtol=1e-6)
    for t in (3, 4):
        want = builder.update(env(t - 1), env(t), action)
        got = bench.update(realistic(t), 24.9856 * 1000, duty)
        assert np.allclose(got, want, rtol=1e-6)


def test_the_agents_action_becomes_the_bench_schedule(export):
    data, _, _, _ = export
    lines = ar.schedule_lines(data, [9, 12], STAS[:5])
    assert lines == [("sta1", 0, 102400, 15104), ("sta2", 17000, 102400, 15104), ("sta3", 0, 102400, 15104),
                     ("sta4", 17000, 102400, 15104), ("sta5", 0, 102400, 15104)]


def test_agreements_parse_like_the_bench_scripts():
    text = ("TWT Agreements for Requester: 28:d0:43:80:fb:5d, Responder: 0c:bf:74:00:0b:a3\n"
            "\tFlow ID: 0, Wake Interval: 1000000 us, Wake Time: 0 us, Wake Duration: 65280 us, State 5\n"
            "\tFlow ID: 1, Wake Interval: 0 us, Wake Time: 0 us, Wake Duration: 0 us, State 0\n"
            "TWT Agreements for Requester: 28:D0:43:80:FD:2E, Responder: 0c:bf:74:00:0b:a3\n"
            "\tFlow ID: 0, Wake Interval: 1000000 us, Wake Time: 166000 us, Wake Duration: 65280 us, State 5\n")
    assert ar.parse_agreements(text) == {"28:d0:43:80:fb:5d": (0, 1000000, 65280),
                                         "28:d0:43:80:fd:2e": (166000, 1000000, 65280)}


FAKE_AP = r'''#!/usr/bin/env python3
import os, sys, time
state = __STATE__
args = sys.argv[1:]
open(os.path.join(state, "log"), "a").write(" ".join(args) + "\n")
if "-O" in args or "-N" in args:
    sys.exit(0)
if os.path.exists(os.path.join(state, "unreachable")):
    sys.exit(255)
cmd = args[-1]
on = os.path.join(state, "on")
if "build_id" in cmd and "@@" not in cmd:
    print("f4c2883315aa"); sys.exit(0)
if cmd.startswith("echo 1 >"):
    open(on, "w").write(str(time.time())); sys.exit(0)
if "@@STATIONS" in cmd:
    t0 = float(open(on).read()) if os.path.exists(on) else time.time()
    T = (time.time() - t0) * 25.0 / 0.25          # bench seconds: one 25 s epoch per 0.25 s
    clock = int(1e6 * (1000 + T))                 # the chip's clock: it started 1000 s before the switch
    # Like the real probe: just after the switch, until the first frame, an empty table and clock 0.
    quiet = os.path.join(state, "quiet")
    if os.path.exists(quiet) and time.time() - t0 < float(open(quiet).read()):
        clock = 0
    rows = []
    stas = __STAS__
    bsr_file = os.path.join(state, "bsr")          # firmware built with BSR=1: a Queue Size in every data frame
    bsr = int(open(bsr_file).read()) if os.path.exists(bsr_file) else -1
    for i, (name, mac) in enumerate(stas[:5] if clock else []):
        k = i + 1
        good = int(88 * T * k / 3); data = int(86 * T * k / 3); null = good - data
        q, qs = (bsr, data) if bsr >= 0 and i > 0 else (-1, 0)
        rows.append(f"{mac} {good} 0 {int(38000 * T * k / 3)} {clock - 170000 * i} {q} {qs} {data} {null} 0 0 "
                    f"{int(T / 2)} {int(17 * T)} {int(88 * T)} 0 {data} {int(14 * T)} 1/3/7/1")
    frames = sum(int(r.split()[1]) for r in rows)
    print("# driver build f4c2883315aa")
    print(f"# sta_probe {1 if os.path.exists(on) else 0} frames {frames} ndp 0 beacons 0 pv1 0 no_addr 0 table_full 0 clock_us {clock}")
    print("# mac good err airtime_us last_rx_us bsr_be qs_frames data null mgmt ctrl retries ppdus mpdus untimed unique gaps last_rate")
    print("\n".join(rows))
    print("@@STATIONS")
    for name, mac in stas[:5]:
        print(f"Station {mac} (on wlan0)\n\trx packets:\t{int(88 * T)}")
    print("@@AGREEMENTS")
    print("wlan0:")
    sched = {name: (166000 * i, 1000000, 65280) for i, (name, mac) in enumerate(stas)}   # cfg1
    applied = os.path.join(state, "agreements.conf")      # what the stand-in apply script last put on
    if os.path.exists(applied):
        for line in open(applied):
            p = line.split()
            if len(p) == 4 and not line.startswith("#"):
                sched[p[0]] = (int(p[1]), int(p[2]), int(p[3]))
    for name, mac in stas:
        w, i, d = sched[name]
        print(f"TWT Agreements for Requester: {mac}, Responder: 0c:bf:74:00:0b:a3")
        print(f"\tFlow ID: 0, Wake Interval: {i} us, Wake Time: {w} us, Wake Duration: {d} us, State 5")
    sys.exit(0)
sys.exit(1)
'''


@pytest.fixture
def bench(tmp_path, monkeypatch):
    state = tmp_path / "ap"
    state.mkdir()
    ssh = tmp_path / "ssh"
    ssh.write_text(FAKE_AP.replace("__STATE__", repr(str(state))).replace("__STAS__", repr(STAS)))
    ssh.chmod(0o755)
    roster = tmp_path / "stations.conf"
    roster.write_text("".join(f"{n} {m} /dev/null 0 192.168.1.{100 + i}\n" for i, (n, m) in enumerate(STAS)))
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    return state, str(roster)


def test_dry_run_against_a_stand_in_ap(export, bench, capsys, tmp_path):
    _, path, _, _ = export
    state, roster = bench
    log = tmp_path / "run.jsonl"
    ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--log", str(log)])
    out, err = capsys.readouterr()
    decisions = [json.loads(l) for l in out.splitlines() if l.startswith("{")]
    assert [d["decision"] for d in decisions] == [1, 2, 3]
    assert all(len(d["would_set"]) == 5 for d in decisions)
    assert "left out, not associated: sta6" in err and "agent check: 18/18" in err
    assert "Nothing is sent to the AP" in err and "warmup 1 of 2" in err
    recs = [json.loads(l) for l in open(log)]
    assert recs[0]["header"] and recs[0]["mode"] == "dry"
    recs = recs[1:]
    assert [r["applied"] for r in recs] == [False] * 3
    first, second = recs[0]["raw"], recs[1]["raw"]
    # decision 1 is ns-3's first observation: nothing accumulated, no deltas yet
    assert all(first[i * 13 + k] == 0.0 for i in range(5) for k in (5, 6, 9, 10, 11, 12))
    assert abs(first[7] - 0.06528) < 1e-9                             # cfg1: 65.28 ms every 1 s
    assert abs(second[5] - 0.06528 * recs[1]["elapsed_ms"]) < 1e-6    # awake time from the agreement
    assert second[9] > 0 and second[12] > 0                          # air time and packets grew
    assert all(abs(n) < 1e-6 for n in (recs[0]["net"][i * 13] for i in range(5)))  # queue size stand-in
    assert recs[0]["raw"][4] > 9.216e6                               # last heard on the episode's clock
    sent = open(state / "log").read()
    assert "twt_ap_update" not in sent and sent.count("echo 1 >") == 1   # only the probe switch


def test_dry_run_refuses_a_probe_that_is_off(export, bench):
    _, path, _, _ = export
    _, roster = bench
    with pytest.raises(SystemExit) as e:
        ar.main(["--agent", path, "--roster", roster, "--epoch", "0.25"])
    assert "--enable" in str(e.value)


def test_an_unreachable_ap_is_called_unreachable(export, bench):
    _, path, _, _ = export
    state, roster = bench
    (state / "unreachable").touch()
    with pytest.raises(SystemExit) as e:
        ar.main(["--agent", path, "--roster", roster, "--epoch", "0.25"])
    assert "cannot reach the AP" in str(e.value) and "cable and power" in str(e.value)


FAKE_APPLY = r"""#!/bin/bash
# Stand-in for the hardware repo's scripts/apply_twt_config.sh: the AP takes the schedule.
state=__STATE__
echo "$1" >> $state/applied.log
case "$1" in *decision_*) [ -f $state/fail_apply ] && { echo "  sta1: REFUSED by the driver" >&2; exit 1; } ;; esac
case "$1" in *decision_01*) [ -f $state/clear_on_first ] && date +%s.%N > $state/on ;; esac
cp "$1" $state/agreements.conf
echo "applied $(grep -cv '^#' "$1"), failed 0"
"""


@pytest.fixture
def repo(bench, tmp_path):
    state, roster = bench
    r = tmp_path / "hw-repo"
    (r / "scripts").mkdir(parents=True)
    (r / "config" / "live").mkdir(parents=True)
    script = r / "scripts" / "apply_twt_config.sh"
    script.write_text(FAKE_APPLY.replace("__STATE__", str(state)))
    script.chmod(0o755)
    (r / "config" / "live" / "cfg1.conf").write_text(
        "".join(f"{n} {166000 * i} 1000000 65280\n" for i, (n, _) in enumerate(STAS)))
    return state, roster, str(r)


def applied_files(state):
    return [os.path.basename(l.strip()) for l in open(state / "applied.log")]


def test_live_run_applies_warmup_then_the_agent_then_restores(export, repo, capsys, tmp_path):
    data, path, _, _ = export
    state, roster, r = repo
    log = tmp_path / "live.jsonl"
    ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--epochs", "2", "--live", "--yes",
             "--repo", r, "--log", str(log)])
    out, err = capsys.readouterr()
    assert applied_files(state) == ["warmup.conf", "decision_01.conf", "decision_02.conf", "restore_cfg1.conf"]
    restored = [l.split() for l in open(state / "agreements.conf") if not l.startswith("#")]
    assert restored == [[n, str(166000 * i), "1000000", "65280"] for i, (n, _) in enumerate(STAS[:5])]  # not sta6
    sched = os.path.join(os.path.splitext(str(log))[0] + "_schedules")
    warm = [l.split() for l in open(os.path.join(sched, "warmup.conf")) if not l.startswith("#")]
    assert warm == [[n, "0", "102400", "60160"] for n, _ in STAS[:5]]   # schedule 2: one 60 ms window
    decisions = [json.loads(l) for l in out.splitlines() if l.startswith("{")]
    assert [d["applied"] for d in decisions] == [True, True]
    for d in decisions:
        f = os.path.join(sched, f"decision_{d['decision']:02d}.conf")
        assert [l.split() for l in open(f) if not l.startswith("#")] == [[str(x) for x in w] for w in d["would_set"]]
    recs = [json.loads(l) for l in open(log)]
    assert recs[0]["header"] and recs[0]["mode"] == "live"
    recs = recs[1:]
    first, second = recs[0], recs[1]
    assert abs(first["raw"][7] - 60160 / 102400) < 1e-12          # duty: the warmup schedule it wrote
    d1 = second["duty_in_force"][0]
    want = decisions[0]["would_set"][0]
    assert abs(d1 - want[3] / want[2]) < 1e-12                     # epoch 2 ran decision 1's schedule
    assert all(second["adopted"].values())                         # ... and the AP held it
    assert any(r.get("final") for r in recs) and recs[-1] == {**recs[-1], "restored": "cfg1.conf", "ok": True}
    assert all(k in first["inputs"][0] for k in ("data", "null", "unique", "never_heard"))  # for the score
    assert "LIVE RUN" in err and "put cfg1.conf back" in err


def test_live_run_puts_cfg1_back_after_an_error(export, repo):
    _, path, _, _ = export
    state, roster, r = repo
    import time
    (state / "on").write_text(str(time.time() - 1.0))   # the probe has been counting for a while
    (state / "clear_on_first").touch()   # and its table clears just after decision 1 is applied
    with pytest.raises(SystemExit) as e:
        ar.main(["--agent", path, "--roster", roster, "--epoch", "0.25", "--epochs", "3", "--live",
                 "--yes", "--repo", r])
    assert "table was cleared" in str(e.value)
    assert applied_files(state)[-1] == "restore_cfg1.conf"


def test_live_run_stops_when_the_driver_refuses_a_schedule(export, repo, capsys):
    _, path, _, _ = export
    state, roster, r = repo
    (state / "fail_apply").touch()
    with pytest.raises(SystemExit) as e:
        ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--epochs", "3", "--live",
                 "--yes", "--repo", r])
    assert "could not apply decision 1" in str(e.value)
    files = applied_files(state)
    assert files == ["warmup.conf", "decision_01.conf", "decision_01.conf", "restore_cfg1.conf"]  # one retry, then cfg1


def test_live_run_needs_a_typed_yes(export, repo):
    _, path, _, _ = export
    state, roster, r = repo
    with pytest.raises(SystemExit) as e:
        ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--live", "--repo", r])
    assert "typed yes" in str(e.value)
    assert not (state / "applied.log").exists()


def test_dry_run_never_touches_the_schedule(export, repo):
    _, path, _, _ = export
    state, roster, r = repo
    ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--epochs", "2", "--repo", r])
    assert not (state / "applied.log").exists()


def test_the_export_records_the_traffic_the_agent_trained_on():
    import export_agent as ea
    t = ea.training_traffic({"HW_STREAM_RATE_KBPS": 1000.0, "HW_RATE_JITTER": 0.5, "HW_NUM_STREAMS": 1}, 5)
    # IOT_SENSOR_CONFIG: 256 kbit/s for 20 ms of every 100 ms, in 200-byte packets
    assert (t["num_sensors"], t["num_streams"], t["sensor_packet_bytes"]) == (4, 1, 200)
    assert abs(t["sensor_mean_kbps"] - 51.2) < 1e-9 and abs(t["stream_mean_kbps"] - 750.0) < 1e-9
    assert ea.training_traffic({}, 5) is None   # an unpatched build has no bench mix


def test_a_killed_live_run_still_puts_cfg1_back(export, repo, tmp_path):
    """SIGTERM, or SIGHUP from a closed terminal, ends like Ctrl-C: with cfg1 back."""
    import signal
    import time
    _, path, _, _ = export
    state, roster, r = repo
    proc = subprocess.Popen([sys.executable, os.path.join(BENCH, "agent_runner.py"), "--agent", path, "--roster", roster,
                             "--enable", "--epoch", "1.0", "--epochs", "20", "--live", "--yes", "--repo", r],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ))
    deadline = time.time() + 60
    while time.time() < deadline and not (state / "applied.log").exists():
        time.sleep(0.1)
    time.sleep(1.5)
    proc.send_signal(signal.SIGHUP)
    proc.wait(timeout=60)
    assert applied_files(state)[0] == "warmup.conf" and applied_files(state)[-1] == "restore_cfg1.conf"


def test_a_fixed_schedule_episode_runs_like_the_agents(export, repo, capsys, tmp_path):
    data, path, _, _ = export
    state, roster, r = repo
    log = tmp_path / "fixed.jsonl"
    ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--epochs", "2", "--fixed", "9,13",
             "--yes", "--repo", r, "--log", str(log)])
    out, err = capsys.readouterr()
    assert applied_files(state) == ["warmup.conf", "decision_01.conf", "decision_02.conf", "restore_cfg1.conf"]
    want = [[n, str(w), str(i), str(d)] for n, w, i, d in ar.schedule_lines(data, [9, 13], STAS[:5])]
    sched = os.path.splitext(str(log))[0] + "_schedules"
    for k in (1, 2):
        assert [l.split() for l in open(os.path.join(sched, f"decision_{k:02d}.conf")) if not l.startswith("#")] == want
    recs = [json.loads(l) for l in open(log)]
    assert recs[0]["header"] and recs[0]["mode"] == "fixed" and recs[0]["fixed"] == [9, 13]
    decided = [r_ for r_ in recs if "decision" in r_]
    assert all(r_["action"] == [9, 13] and r_["mode"] == "fixed" and len(r_["agent_action"]) == 2 for r_ in decided)
    assert "fixed schedule (9, 13)" in err and "the agent would pick" in err


def test_fixed_refuses_an_illegal_or_unknown_schedule(export, repo, tmp_path):
    data, path, _, _ = export
    state, roster, r = repo
    with pytest.raises(SystemExit) as e:
        ar.main(["--agent", path, "--roster", roster, "--fixed", "0,0", "--yes", "--repo", r])
    assert "not legal on the bench" in str(e.value)
    with pytest.raises(SystemExit) as e:
        ar.main(["--agent", path, "--roster", roster, "--fixed", "best", "--yes", "--repo", r])
    assert "names no best fixed schedule" in str(e.value)
    with_best = json.loads(json.dumps(data))
    with_best["best_fixed"] = {"action": [8, 4], "wake_durations_ms": [20.0, 20.0], "ns3": {}}
    p = tmp_path / "agent_best.json"
    json.dump(with_best, open(p, "w"))
    ar.main(["--agent", str(p), "--roster", roster, "--enable", "--epoch", "0.25", "--epochs", "1", "--fixed", "best",
             "--yes", "--repo", r, "--log", str(tmp_path / "b.jsonl")])
    recs = [json.loads(l) for l in open(tmp_path / "b.jsonl") if '"decision"' in l]
    assert recs and all(r_["action"] == [8, 4] for r_ in recs)
    assert not (state / "agreements.conf").exists() or applied_files(state)[-1] == "restore_cfg1.conf"


def test_episodes_are_scored_from_the_logs(export, repo, tmp_path, capsys):
    import score_runs as sr
    _, path, _, _ = export
    state, roster, r = repo
    live, dry = tmp_path / "agent_1.jsonl", tmp_path / "cfg1_1.jsonl"
    ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--epochs", "2", "--live", "--yes",
             "--repo", r, "--log", str(live)])
    ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--epochs", "3", "--log", str(dry)])
    capsys.readouterr()
    scores = {}
    for p_ in (live, dry):
        log = sr.read_log(str(p_))
        scores[p_.name] = sr.score(log, sr.ICCCN_MODEL)
    assert scores["agent_1.jsonl"]["label"] == "agent" and scores["cfg1_1.jsonl"]["label"] == "cfg1"
    assert scores["agent_1.jsonl"]["epochs"] == 2 and scores["cfg1_1.jsonl"]["epochs"] == 2
    # one station by hand: ns-3's current model on the logged air time and commanded windows
    log = sr.read_log(str(live))
    first, last = log["decisions"][0], log["final"]
    tx = (last["inputs"][0]["airtime"] - first["inputs"][0]["airtime"]) / 1e6
    awake, asleep = last["raw"][5] / 1000, last["raw"][6] / 1000
    on = max(awake, tx)
    e = 3.0 * (232 * tx + 50 * (on - tx) + 0.12 * (awake + asleep - on))
    st = scores["agent_1.jsonl"]["stations"][0]
    assert abs(st["energy_mj"] - e) < 1e-6 and st["delivered"] > 0
    s = scores["agent_1.jsonl"]
    assert abs(s["mj_per_packet"] - s["energy_mj"] / s["delivered"]) < 1e-9
    sr.main([str(live), str(dry)])
    out = capsys.readouterr().out
    assert "agent" in out and "cfg1" in out and "mJ/packet" in out


def test_older_logs_without_a_header_or_data_counts_still_score(export, repo, tmp_path, capsys):
    """The lunch runs (runner c64625a) have no header; the first live run also no data counts."""
    import score_runs as sr
    _, path, _, _ = export
    state, roster, r = repo
    live, dry = tmp_path / "agent_9.jsonl", tmp_path / "cfg1_9.jsonl"
    ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--epochs", "2", "--live", "--yes",
             "--repo", r, "--log", str(live)])
    ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--epochs", "3", "--log", str(dry)])
    capsys.readouterr()
    for p_, strip_counts in ((live, True), (dry, False)):
        recs = [json.loads(l) for l in open(p_) if '"header"' not in l]
        for r_ in recs:
            r_.pop("mode", None)
            r_.pop("agent_action", None)
            for inp in r_.get("inputs", []):
                if strip_counts:
                    for k in ("data", "null", "unique", "never_heard", "ppdus"):
                        inp.pop(k, None)
        with open(p_, "w") as f:
            f.writelines(json.dumps(r_) + "\n" for r_ in recs)
    a_, d_ = (sr.score(sr.read_log(str(p_)), sr.ICCCN_MODEL) for p_ in (live, dry))
    assert a_["label"] == "agent" and d_["label"] == "cfg1"
    assert a_["delivered"] > 0 and any("QoS frames" in n for n in a_["notes"])   # fell back to data + null
    assert d_["delivered"] > 0 and not d_["notes"]


def test_a_run_starts_its_clock_at_the_first_frame_after_the_switch(export, bench, tmp_path, monkeypatch):
    """The lunch runs of 2026-12-05 took their start read just after --enable, while the probe's
    clock was still 0: 'last heard' then ran on the chip's clock (hours) instead of the run's."""
    _, path, _, _ = export
    state, roster = bench
    (state / "quiet").write_text("0.2")       # 20 bench seconds without a frame after the switch
    monkeypatch.setattr(ar.app, "SETTLE_WAIT_S", 0.3)
    log = tmp_path / "run.jsonl"
    ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--log", str(log)])
    recs = [json.loads(l) for l in open(log)]
    assert recs[0]["header"] and recs[0]["base_clock_us"] > 1000e6   # the chip had been up 1000 s
    decided = [r for r in recs if "decision" in r]
    assert len(decided) == 3
    for r in decided:
        for i in range(5):
            last = r["raw"][i * 13 + 4]
            assert 9.216e6 <= last < 9.216e6 + 200e6, (r["decision"], i, last)   # seconds into the run


def test_a_probe_that_hears_nothing_stops_the_run_before_anything_changes(export, repo, monkeypatch):
    _, path, _, _ = export
    state, roster, r = repo
    (state / "quiet").write_text("1e9")
    monkeypatch.setattr(ar.app, "SETTLE_TRIES", 3)
    monkeypatch.setattr(ar.app, "SETTLE_WAIT_S", 0.01)
    with pytest.raises(SystemExit) as e:
        ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--live", "--yes", "--repo", r])
    assert "no frame since the probe was switched on" in str(e.value) and "demo.sh status" in str(e.value)
    assert not (state / "applied.log").exists()


def as_before_the_clock_fix(data, clean, faulty):
    """The log runner c64625a would have written on the same bench: no header, every 'last heard'
    on the chip's clock (off by the start read's clock), and the agent's picks on those inputs."""
    recs = [json.loads(l) for l in open(clean)]
    offset = recs[0]["base_clock_us"]
    agent = ar.Agent(data)
    agent.reset()
    out = []
    for r in recs[1:]:
        if "raw" not in r:
            out.append(r)    # the restore record
            continue
        n = len(r["slots"])
        for i in range(n):
            if r["raw"][i * 13 + 4] > 0:
                r["raw"][i * 13 + 4] += offset
                r["inputs"][i]["last"] += offset
        r.pop("clock_us", None)
        if "decision" in r:
            neutral = [i * 13 for i, x in enumerate(r["inputs"]) if x.get("bsr") is None]
            _, net = agent.scale(r["raw"], n, neutral)
            logits, action = agent.step(net)
            r.update(net=net[:n * 13], logits=logits, agent_action=action)
            if r.get("mode") != "fixed":
                r["action"] = action
        out.append(r)
    with open(faulty, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    return offset


def test_replay_reproduces_a_log_and_finds_a_clock_fault(export, bench, tmp_path, capsys):
    import score_runs as sr
    data, path, _, _ = export
    state, roster = bench
    clean, faulty = tmp_path / "cfg1_1.jsonl", tmp_path / "cfg1_old.jsonl"
    ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--log", str(clean)])
    offset = as_before_the_clock_fix(data, clean, faulty)
    capsys.readouterr()
    res = {x["episode"]: x for x in ar.replay(ar.Agent(data), data, [str(faulty), str(clean)])}
    out = capsys.readouterr().out
    c, f = res["cfg1_1.jsonl"], res["cfg1_old.jsonl"]
    assert c["reproduced"] == c["decisions"] == 3 and c["clock_offset_s"] == 0 and c["corrected"] is None
    assert f["reproduced"] == f["decisions"] == 3 and f["logit_diff"] < 1e-4
    assert abs(f["clock_offset_s"] - offset / 1e6) < 30            # found to within seconds
    assert f["corrected"] is not None and len(f["corrected"]) == 3
    assert "on the chip's clock" in out and "nothing to correct" in out
    # Moved back by exactly the fault, the inputs are the sound run's again, and so are the picks.
    picks, _ = ar.replay_picks(ar.Agent(data), sr.read_log(str(faulty))["decisions"], offset,
                               data["timeline"]["first_update_s"])
    assert picks == [tuple(r["action"]) for r in sr.read_log(str(clean))["decisions"]]
    # and from the command line
    ar.main(["--agent", path, "--replay", str(faulty)])
    assert "picks reproduced" in capsys.readouterr().out


def test_scores_keep_bad_clock_and_partial_episodes_apart(export, repo, tmp_path, capsys):
    import score_runs as sr
    data, path, _, _ = export
    state, roster, r = repo
    clean, faulty, cut = tmp_path / "agent_1.jsonl", tmp_path / "agent_2.jsonl", tmp_path / "agent_3.jsonl"
    ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--live", "--yes", "--repo", r,
             "--log", str(clean)])
    offset = as_before_the_clock_fix(data, clean, faulty)
    with open(cut, "w") as f:   # stopped during decision 3: no decision 3, no final epoch
        f.writelines(l for l in open(clean) if '"final"' not in l and '"restored"' not in l
                     and '"decision": 3,' not in l)
    capsys.readouterr()
    tl = data["timeline"]
    sc = {p_.name: sr.score(sr.read_log(str(p_)), sr.ICCCN_MODEL, tl) for p_ in (clean, faulty, cut)}
    assert sc["agent_1.jsonl"]["group"] == "agent" and not sc["agent_1.jsonl"]["partial"]
    assert sc["agent_2.jsonl"]["group"] == "agent, bad clock" and not sc["agent_2.jsonl"]["partial"]
    assert abs(sc["agent_2.jsonl"]["clock_offset_s"] - offset / 1e6) < 30
    assert sc["agent_3.jsonl"]["partial"] and sc["agent_3.jsonl"]["last_decision"] == 2
    # the measurements are the same: only the agent's input was off
    assert sc["agent_2.jsonl"]["delivered"] == sc["agent_1.jsonl"]["delivered"]
    assert abs(sc["agent_2.jsonl"]["energy_mj"] - sc["agent_1.jsonl"]["energy_mj"]) < 1e-9
    import re
    assert re.fullmatch(r"\d+,\d+ x\d+", sc["agent_1.jsonl"]["pick"])
    sr.main([str(clean), str(faulty), str(cut), "--agent", path])
    out = capsys.readouterr().out
    assert "agent, bad clock" in out and "PARTIAL" in out
    assert "left out: agent_3.jsonl, partial (its last decision is 2 of 3, and no final epoch)" in out
    means = out.split("by what ran")[1]
    assert re.search(r"\n  agent +1 episode\(s\)", means) and re.search(r"\n  agent, bad clock +1 episode\(s\)", means)


def test_reported_queue_sizes_reach_the_agent_unless_the_stand_in_is_asked_for(export, bench, tmp_path, capsys):
    """Firmware built with BSR=1 fills the Queue Size field; the agent gets it as input 1, in
    256-byte units, where a station reports one, and the training average elsewhere or with
    --standin-bsr. The log keeps what each station reported either way, and --replay
    --standin-bsr says what the reports changed."""
    import re
    data, path, _, _ = export
    state, roster = bench
    (state / "bsr").write_text("1536")   # 6 units: one 1,460-byte iperf packet is a 1,526-byte MPDU
    used, avg = tmp_path / "used.jsonl", tmp_path / "avg.jsonl"
    ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--log", str(used)])
    err = capsys.readouterr().err
    recs = [json.loads(l) for l in open(used)]
    assert recs[0]["standin_bsr"] is False
    for r in recs[1:]:
        assert [x["bsr"] for x in r["inputs"]] == [None, 6.0, 6.0, 6.0, 6.0] and r["standin_bsr"] is False
        assert abs(r["net"][0]) < 1e-6                                  # sta1 reports none: the average
        assert all(r["raw"][i * 13] == 6.0 and abs(r["net"][i * 13]) > 1e-3 for i in range(1, 5))
    assert re.search(r"\nsta1 +-\+ ", err) and re.search(r"\nsta2 +6  ", err)
    assert "+ queue: the agent got the training average, as the station reports none" in err

    ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--standin-bsr", "--log", str(avg)])
    err = capsys.readouterr().err
    recs = [json.loads(l) for l in open(avg)]
    assert recs[0]["standin_bsr"] is True
    for r in recs[1:]:
        assert [x["bsr"] for x in r["inputs"]] == [None, 6.0, 6.0, 6.0, 6.0] and r["standin_bsr"] is True
        assert all(abs(r["net"][i * 13]) < 1e-6 for i in range(5))      # every station: the average
    assert re.search(r"\nsta2 +6\+ ", err) and "+ queue: the agent got the training average (--standin-bsr)" in err

    res = {x["episode"]: x for x in ar.replay(ar.Agent(data), data, [str(used), str(avg)], standin=True)}
    out = capsys.readouterr().out
    u, v = res["used.jsonl"], res["avg.jsonl"]
    assert u["reproduced"] == u["decisions"] == 3 and v["reproduced"] == v["decisions"] == 3  # each as logged
    assert u["standin"] is not None and len(u["standin"]) == 3 and v["standin"] is None
    assert "reported in 3 of 3 decisions; with the training average instead, the agent picks the same in" in out
    assert "no reported queue size reached the agent; nothing to compare" in out
    # the stand-in replay is the logged run with every report taken away
    import score_runs as sr
    blank = [dict(r, inputs=[dict(x, bsr=None) for x in r["inputs"]]) for r in sr.read_log(str(used))["decisions"]]
    picks, _ = ar.replay_picks(ar.Agent(data), blank, 0.0, data["timeline"]["first_update_s"])
    assert picks == u["standin"]
    ar.main(["--agent", path, "--replay", str(used), "--standin-bsr"])
    assert "with the training average instead" in capsys.readouterr().out


def test_the_agents_episodes_on_reported_queue_sizes_score_as_a_group_of_their_own(export, repo, tmp_path, capsys):
    import score_runs as sr
    _, path, _, _ = export
    state, roster, r = repo
    (state / "bsr").write_text("3072")
    runs = {"agent_q.jsonl": [], "agent_avg.jsonl": ["--standin-bsr"]}
    for name, extra in runs.items():
        ar.main(["--agent", path, "--roster", roster, "--enable", "--epoch", "0.25", "--epochs", "2", "--live",
                 "--yes", "--repo", r, "--log", str(tmp_path / name)] + extra)
    capsys.readouterr()
    sc = {n: sr.score(sr.read_log(str(tmp_path / n)), sr.ICCCN_MODEL) for n in runs}
    assert sc["agent_q.jsonl"]["group"] == "agent, real queue size"
    assert sc["agent_avg.jsonl"]["group"] == "agent"          # as on the stations that report none
    sr.main([str(tmp_path / n) for n in runs])
    out = capsys.readouterr().out.split("by what ran")[1]
    import re
    assert re.search(r"\n  agent, real queue size +1 episode\(s\)", out) and re.search(r"\n  agent +1 episode\(s\)", out)
