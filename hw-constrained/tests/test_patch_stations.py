"""apply_hw_patch.py at 20 STAs: MAX_NUM_STA follows, all-sensor mix, idempotent, revertible."""

import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
TWT = os.path.dirname(PKG)
sys.path.insert(0, PKG)

FILES = ["twt-constants.h", "twt-simulation-config.cc", "twt-trace-callbacks.cc", "twt-metrics.cc",
         "exploration-scripts/run-single-spawn.py", "exploration-scripts/5-dial-constants.py",
         "exploration-scripts/1-collect-data.sh"]


@pytest.fixture
def tree(tmp_path):
    for f in FILES:
        dst = tmp_path / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = os.path.join(TWT, f)
        shutil.copy2(src + ".orig" if os.path.exists(src + ".orig") else src, dst)
    return tmp_path


def patch(tree, *args):
    script = os.path.join(PKG, "ns3-patch", "apply_hw_patch.py")
    return subprocess.run([sys.executable, script, "--twt-dir", str(tree), *args],
                          capture_output=True, text=True, check=True).stdout


def test_twenty_all_sensors(tree):
    patch(tree, "--num-sta", "20", "--streams", "0")
    const = (tree / "twt-constants.h").read_text()
    assert "#define MAX_NUM_STA 20" in const and "#define ACTIVE_NUM_STA 20" in const
    assert "#define HW_NUM_STREAMS 0" in const
    cc = (tree / "twt-simulation-config.cc").read_text()
    assert "i + HW_NUM_STREAMS < nStations" in cc and "i + 1 < nStations" not in cc
    patch(tree, "--num-sta", "20", "--streams", "0")  # idempotent
    assert (tree / "twt-simulation-config.cc").read_text().count("#ifdef HW_BENCH_MIX") == 1
    assert (tree / "twt-constants.h").read_text().count("#define HW_BENCH_MIX 1") == 1
    patch(tree, "--revert")
    for f in FILES:
        src = os.path.join(TWT, f)
        assert (tree / f).read_text() == open(src + ".orig" if os.path.exists(src + ".orig") else src).read()


def test_five_sta_keeps_sixteen_slots(tree):
    patch(tree, "--num-sta", "5", "--stream-rate-kbps", "1020")
    const = (tree / "twt-constants.h").read_text()
    assert "#define MAX_NUM_STA 16" in const and "#define HW_NUM_STREAMS 1" in const


def test_stream_rate_needed_only_with_streams(tree):
    script = os.path.join(PKG, "ns3-patch", "apply_hw_patch.py")
    r = subprocess.run([sys.executable, script, "--twt-dir", str(tree), "--num-sta", "20"], capture_output=True, text=True)
    assert r.returncode != 0 and "stream-rate-kbps" in r.stderr


def test_observation_refuses_more_stas_than_slots():
    from ap_observation import APObservationBuilder

    b = APObservationBuilder(wake_interval_ms=1000.0, fallback_epoch_ms=25000.0, max_sta=16)
    env = {"num_sta": 20, "sta_observations": [{} for _ in range(20)]}
    with pytest.raises(ValueError, match="20 STAs"):
        b.reset(env, (0, 0))
