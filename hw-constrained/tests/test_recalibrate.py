"""recalibrate_energy.py: only the energy constants change, and they are measured correctly."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import recalibrate_energy as rc  # noqa: E402
import seeds  # noqa: E402


def _rows():
    # Two episodes, two epochs, two STAs, with known values.
    def sta(e, a, s, d):
        return {"delta_energy_mj": e, "delta_awake_time_ms": a, "delta_sleep_time_ms": s, "duty_cycle": d,
                "delta_bytes_transmitted": 1.0}
    step = lambda *stas: {"action": [9, 4], "sta": list(stas)}  # noqa: E731
    return [
        {"ok": True, "label": "A", "steps": [step(sta(10, 1, 9, 0.1), sta(20, 2, 8, 0.2)),
                                             step(sta(30, 3, 7, 0.3), sta(40, 4, 6, 0.4))]},
        {"ok": True, "label": "B", "steps": [step(sta(50, 5, 5, 0.5), sta(60, 6, 4, 0.6))]},
    ]


def test_derive_measures_per_sta_per_epoch():
    arr = rc.step_arrays(_rows())
    assert arr["delta_energy_mj"].shape == (3, 2)
    new = rc.derive(arr)
    e = np.array([10, 20, 30, 40, 50, 60], float)
    assert new["delta_energy_mj"]["mean"] == pytest.approx(e.mean())
    assert new["delta_energy_mj"]["std"] == pytest.approx(e.std())
    assert new["duty_cycle"]["mean"] == pytest.approx(0.35)
    ratios = np.array([[0.9, 0.8], [0.7, 0.6], [0.5, 0.4]])
    assert new["sleep_ratio_mean"] == pytest.approx(ratios.mean())
    assert new["jain_sleep_ratio_mean"] == pytest.approx(rc.jains(ratios).mean())


def test_only_energy_constants_change():
    base = {
        "NORM": {"delta_energy_mj": {"mean": 1.0, "std": 1.0, "max": 9.0},
                 "duty_cycle": {"mean": 0.5, "std": 0.1, "max": 1.0},
                 "queue_size_bytes": {"mean": 7.0, "std": 2.0, "max": 30.0}},
        "_report_only": {"sleep_ratio_mean": 0.5, "jain_sleep_ratio_mean": 0.9, "arrival_rate_per_bi_mean": 3.0},
    }
    new = rc.derive(rc.step_arrays(_rows()))
    out = rc.build_constants(base, new, {"why": "test"})
    assert out["NORM"]["queue_size_bytes"] == base["NORM"]["queue_size_bytes"]
    assert out["_report_only"]["arrival_rate_per_bi_mean"] == 3.0
    assert out["NORM"]["delta_energy_mj"]["mean"] == pytest.approx(35.0)
    assert out["_recalibration"]["changed"]["NORM.delta_energy_mj"]["old"]["mean"] == 1.0
    assert base["NORM"]["delta_energy_mj"]["mean"] == 1.0  # base not modified
    with pytest.raises(SystemExit):
        rc.build_constants(out, new, {})  # a recalibrated file is never used as the base


def test_recal_seed_block_is_disjoint():
    recal = set(seeds.recal_seeds(1000))
    others = (set(seeds.test_seeds(seeds.N_TEST)) | set(seeds.eval_curve_seeds(10))
              | set(seeds.obs_stats_seeds(1000)) | set(seeds.fixed_search_seeds(1000)))
    assert not recal & others
    for s in list(range(1, 11)):
        assert not recal & set(range(seeds.train_env_base(s), seeds.train_env_base(s) + seeds.SPAN))
