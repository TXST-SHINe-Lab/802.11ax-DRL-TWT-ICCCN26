"""bench/run_block.sh: agent, best fixed and cfg1 episodes taking turns, with a stand-in runner."""

import os
import signal
import subprocess
import sys
import time

import pytest

BENCH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench")
SCRIPT = os.path.join(BENCH, "run_block.sh")

FAKE_RUNNER = r'''#!/usr/bin/env python3
import os, signal, sys, time
state = os.environ["FAKE_STATE"]
args = sys.argv[1:]
with open(os.path.join(state, "calls"), "a") as f:
    f.write(os.getcwd() + " | " + " ".join(args) + "\n")
def term(*_):
    open(os.path.join(state, "restored"), "a").write("cfg1\n")
    sys.exit(0)
signal.signal(signal.SIGTERM, term)
if os.path.exists(os.path.join(state, "fail")):
    sys.exit(1)
p = os.path.join(state, "sleep")
time.sleep(float(open(p).read()) if os.path.exists(p) else 0)
open(args[args.index("--log") + 1], "w").write("{}\n")
'''


@pytest.fixture
def block(tmp_path):
    probe, repo, state = tmp_path / "probe", tmp_path / "hw-repo", tmp_path / "state"
    for d in (probe, repo, state):
        d.mkdir()
    runner = probe / "agent_runner.py"
    runner.write_text(FAKE_RUNNER)
    (probe / "agent.json").write_text("{}")
    env = dict(os.environ, PROBE=str(probe), REPO=str(repo), RUNS=str(probe / "runs"), RUNNER=str(runner),
               PYTHON=sys.executable, PAUSE="0", FAKE_STATE=str(state))
    return probe, repo, state, env


def calls(state):
    path = state / "calls"
    return [l.rstrip("\n").split(" | ") for l in open(path)] if path.exists() else []


def test_rounds_take_turns_and_each_kind_runs_as_it_should(block):
    probe, repo, state, env = block
    r = subprocess.run(["bash", SCRIPT, "2"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    got = calls(state)
    kinds = [a.split("--log ")[1].rsplit("/", 1)[1] for _, a in got]
    assert kinds == ["agent_1.jsonl", "fixed_1.jsonl", "cfg1_1.jsonl", "fixed_2.jsonl", "cfg1_2.jsonl", "agent_2.jsonl"]
    for cwd, a in got:
        assert cwd == str(repo)                                        # the hardware repo: apply script, roster
        assert f"--agent {probe}/agent.json --roster config/stations.conf --enable" in a
        kind = a.split("--log ")[1].rsplit("/", 1)[1].split("_")[0]
        assert ("--live --yes" in a) == (kind == "agent")
        assert ("--fixed best --yes" in a) == (kind == "fixed")
        assert kind != "cfg1" or ("--live" not in a and "--fixed" not in a)   # cfg1: a dry run
    blocks = [d for d in os.listdir(probe / "runs") if d.startswith("block_")]
    assert len(blocks) == 1 and len(os.listdir(probe / "runs" / blocks[0])) == 6
    assert "=== done" in r.stdout and "score_runs.py" in r.stdout


def test_it_refuses_to_start_while_another_runner_is_on_the_ap(block):
    probe, repo, state, env = block
    (probe / "runs").mkdir()
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "agent_runner"])
    try:
        (probe / "runs" / "runner.pid").write_text(str(other.pid))
        r = subprocess.run(["bash", SCRIPT, "1"], env=env, capture_output=True, text=True, timeout=30)
        assert r.returncode == 1 and "still running" in r.stderr and str(other.pid) in r.stderr
        assert calls(state) == []
    finally:
        other.kill()
        other.wait()
    # a stale PID file, now naming some other program, does not block it
    stranger = subprocess.Popen(["sleep", "30"])
    try:
        (probe / "runs" / "lunch.pid").write_text(str(stranger.pid))
        r = subprocess.run(["bash", SCRIPT, "1"], env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        assert len(calls(state)) == 3
    finally:
        stranger.kill()
        stranger.wait()


def test_three_failures_in_a_row_stop_the_block(block):
    probe, repo, state, env = block
    (state / "fail").touch()
    r = subprocess.run(["bash", SCRIPT, "3"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "three episodes in a row failed" in r.stdout
    assert len(calls(state)) == 3


def test_stopping_the_block_stops_the_episode_so_it_puts_cfg1_back(block):
    probe, repo, state, env = block
    (state / "sleep").write_text("30")
    proc = subprocess.Popen(["bash", SCRIPT, "2"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 20
    while time.time() < deadline and not calls(state):
        time.sleep(0.05)
    time.sleep(0.3)
    assert int((probe / "runs" / "block.pid").read_text()) == proc.pid
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=20)
    assert proc.returncode == 130 and "stopped" in out
    assert (state / "restored").read_text() == "cfg1\n"          # the runner got its SIGTERM
    assert len(calls(state)) == 1                                # and nothing else started


@pytest.mark.parametrize("arg", [[], ["0"], ["two"]])
def test_it_wants_a_number_of_rounds(block, arg):
    _, _, state, env = block
    r = subprocess.run(["bash", SCRIPT] + arg, env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and "usage" in r.stderr and calls(state) == []


def test_it_runs_the_runner_next_to_it(block, tmp_path):
    """Copied anywhere (~/probe, or agent/bench in the hardware repo), it uses the runner beside it."""
    probe, repo, state, env = block
    here = tmp_path / "elsewhere"
    here.mkdir()
    (here / "run_block.sh").write_text(open(SCRIPT).read())
    (here / "agent_runner.py").write_text(FAKE_RUNNER)
    env = {k: v for k, v in env.items() if k != "RUNNER"}
    r = subprocess.run(["bash", str(here / "run_block.sh"), "1"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(calls(state)) == 3
    assert f"Score: {sys.executable} {here}/score_runs.py" in r.stdout


def test_kinds_adds_the_agent_on_the_training_average(block):
    """KINDS="agent agent-avg fixed cfg1": four episodes a round, the order turning by one, and
    agent-avg is the agent, live, with the training average for its queue-size input."""
    probe, repo, state, env = block
    r = subprocess.run(["bash", SCRIPT, "2"], env=dict(env, KINDS="agent agent-avg fixed cfg1"),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    got = calls(state)
    names = [a.split("--log ")[1].rsplit("/", 1)[1] for _, a in got]
    assert names == ["agent_1.jsonl", "agent-avg_1.jsonl", "fixed_1.jsonl", "cfg1_1.jsonl",
                     "agent-avg_2.jsonl", "fixed_2.jsonl", "cfg1_2.jsonl", "agent_2.jsonl"]
    for _, a in got:
        kind = a.split("--log ")[1].rsplit("/", 1)[1].rsplit("_", 1)[0]
        assert ("--standin-bsr" in a) == (kind == "agent-avg")
        assert ("--live --yes" in a) == (kind in ("agent", "agent-avg"))
    assert "agent agent-avg fixed cfg1 episodes" in r.stdout


@pytest.mark.parametrize("kinds", ["agent avg", "   "])
def test_kinds_must_name_known_episodes(block, kinds):
    _, _, state, env = block
    r = subprocess.run(["bash", SCRIPT, "1"], env=dict(env, KINDS=kinds), capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and calls(state) == []

