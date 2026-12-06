"""bench/ap-probe (the AP driver's sta_probe) and bench/ap_probe.py.

The driver-side arithmetic, sta_probe.h, is compiled unchanged into a userspace harness that
prints exactly what the AP's debugfs file prints. Its numbers are checked against the
sniffer-side Python probe (frame_probe.py), and its output is read with ap_probe.parse_dump,
the same parser the bench uses on the AP.
"""

import json
import os
import shutil
import subprocess
import sys

import pytest

BENCH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench")
sys.path.insert(0, BENCH)

import ap_probe  # noqa: E402
import frame_probe as fp  # noqa: E402

AP = "0c:bf:74:00:0b:a3"
S1 = "28:d0:43:80:fe:25"
S2 = "28:d0:43:80:f6:8c"
AMPDU, ERROR, FCS_INCL, NDP = 1 << 4, 1 << 0, 1 << 2, 1 << 7
SHORT, LONG, ONE_M = 1, 0, 2           # driver preamble codes
BW_IDX = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4}


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    if not shutil.which("gcc"):
        pytest.skip("gcc not available")
    out = tmp_path_factory.mktemp("h") / "harness"
    src = os.path.join(BENCH, "ap-probe")
    subprocess.run(["gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-I", src, "-o", str(out),
                    os.path.join(src, "sta_probe_harness.c")], check=True)
    return str(out)


def run(harness, frames, tmp_path):
    """frames: (ts, flags, preamble, bw_idx, mcs, nss_idx, sgi, mpdu bytes) -> parsed dump."""
    path = tmp_path / "in.txt"
    with open(path, "w") as f:
        for ts, flags, pre, bw, mcs, nss, sgi, mpdu in frames:
            f.write(f"{ts} {flags} {pre} {bw} {mcs} {nss} {sgi} {mpdu.hex() or '-'}\n")
    out = subprocess.run([harness, str(path)], capture_output=True, text=True, check=True).stdout
    return ap_probe.parse_dump(out)


def qos_data(src, seq, *, tid=0, queue=None, retry=False, body=b"x" * 200):
    return fp.build_mac(2, 8, AP, src, AP, seq=seq, retry=retry, to_ds=True,
                        qos=fp.qos_control(tid, queue), body=body)


def sta(i):
    return f"02:00:00:00:00:{i:02x}"


def defined(bw_mhz, mcs):
    bits, rate = fp.S1G_MCS[mcs]
    return (mcs != 10 or bw_mhz == 1) and (fp.S1G_DATA_SUBCARRIERS[bw_mhz] * bits * rate).denominator == 1


def test_airtime_matches_the_python_probe_for_every_s1g_rate(harness, tmp_path):
    cases = [(pre, bw, mcs, sgi) for pre in (SHORT, ONE_M, LONG) for bw in (1, 2, 4, 8, 16)
             for mcs in range(11) for sgi in (0, 1)]
    for start in range(0, len(cases), 30):
        batch = cases[start:start + 30]
        frames = [(1000 + i, 0, pre, BW_IDX[bw], mcs, 0, sgi, qos_data(sta(i), 1))
                  for i, (pre, bw, mcs, sgi) in enumerate(batch)]
        rows = run(harness, frames, tmp_path)["stations"]
        for i, (pre, bw, mcs, sgi) in enumerate(batch):
            r = rows[sta(i)]
            psdu = len(qos_data(sta(i), 1)) + 4           # FCS not included by the chip here
            fmt = ap_probe.PREAMBLE_FMT[pre]
            if defined(bw, mcs):
                want = fp.s1g_txtime_us(psdu, fp.S1GPhy(fmt=fmt, bw_mhz=bw, mcs=mcs, short_gi=bool(sgi)))
                assert (r["airtime_us"], r["untimed"]) == (want, 0), (pre, bw, mcs, sgi)
            else:
                assert (r["airtime_us"], r["untimed"]) == (0, 1), (pre, bw, mcs, sgi)


def test_ampdu_error_frames_and_counts(harness, tmp_path):
    mcs7 = (SHORT, 3, 7, 0, 1)
    f = [(100, AMPDU, *mcs7, qos_data(S1, 1)), (100, AMPDU, *mcs7, qos_data(S1, 2, retry=True)),
         (100, AMPDU, *mcs7, qos_data(S1, 3)),                       # one A-MPDU of three
         (200, AMPDU, *mcs7, qos_data(S1, 4)),                       # an S-MPDU: delimiter, no padding
         (300, 0, *mcs7, qos_data(S1, 5)),                           # outside any A-MPDU
         (400, ERROR, *mcs7, qos_data(S1, 6)),                       # flagged in error
         (500, AMPDU | FCS_INCL, *mcs7, qos_data(S1, 7) + b"\0" * 4),  # FCS included; left open
         ]
    r = run(harness, f, tmp_path)["stations"][S1]
    phy = fp.S1GPhy(fmt=1, bw_mhz=8, mcs=7, short_gi=True)
    n = len(qos_data(S1, 1)) + 4
    want = (fp.s1g_txtime_us(fp.psdu_octets([n] * 3), phy) + fp.s1g_txtime_us(4 + n, phy)
            + 2 * fp.s1g_txtime_us(n, phy) + fp.s1g_txtime_us(4 + n, phy))
    assert r["airtime_us"] == want
    assert (r["good"], r["err"], r["data"], r["retries"]) == (6, 1, 6, 1)
    assert (r["ppdus"], r["mpdus"]) == (5, 7)
    assert r["last_rx_us"] == 500                                    # the error frame is no reception
    assert r["last_rate"] == "8M MCS7s"


def test_sequence_numbers_match_the_python_tracker(harness, tmp_path):
    seqs = [10, 11, 11, 15, 13, 16, 4094 - 4096 + 4096, 4095, 1]
    py = fp.SeqTrack()
    for s in seqs:
        py.add(s % 4096)
    frames = [(1000 * i, 0, SHORT, 3, 7, 0, 1, qos_data(S1, s % 4096)) for i, s in enumerate(seqs)]
    r = run(harness, frames, tmp_path)["stations"][S1]
    assert (r["unique"], r["gaps"]) == (py.unique, py.gaps)


def test_queue_size_and_frames_without_a_station(harness, tmp_path):
    rate = (SHORT, 1, 0, 0, 0)
    beacon = fp.build_mac(3, 1, AP, AP, AP, body=b"\0" * 20)
    frames = [(1, 0, *rate, qos_data(S1, 1, tid=0, queue=2560)),
              (2, 0, *rate, qos_data(S2, 1, tid=5, queue=512)),    # not best effort: no input 1
              (3, NDP, *rate, bytes(8)), (4, 0, *rate, beacon), (5, 0, *rate, b"\xd4\x00" + bytes(12)),
              (6, 0, *rate, fp.build_mac(2, 0, AP, S1, AP, pv=1))]
    d = run(harness, frames, tmp_path)
    assert d["stations"][S1]["bsr_be"] == 2560 and d["stations"][S2]["bsr_be"] == -1
    assert d["stations"][S2]["qs_frames"] == 1
    g = d["glob"]
    assert (g["frames"], g["ndp"], g["beacons"], g["no_addr"], g["pv1"], g["clock_us"]) == (6, 1, 1, 1, 1, 6)
    full = run(harness, [(i, 0, *rate, qos_data(sta(i), 1)) for i in range(33)], tmp_path)
    assert len(full["stations"]) == 32 and full["glob"]["table_full"] == 1


# --- the Pi-side reader ---------------------------------------------------------------------

DUMP0 = """# driver build f4c2883315aa
# sta_probe 1 frames 100 ndp 10 beacons 20 pv1 0 no_addr 0 table_full 0 clock_us 1000000
# mac good err airtime_us last_rx_us bsr_be qs_frames data null mgmt ctrl retries ppdus mpdus untimed unique gaps last_rate(preamble/bw/mcs/sgi)
28:d0:43:80:fe:25 50 0 30000 990000 -1 0 50 0 0 0 2 12 50 0 48 200 1/3/7/1
"""
DUMP1 = """# driver build f4c2883315aa
# sta_probe 1 frames 1500 ndp 300 beacons 264 pv1 0 no_addr 0 table_full 0 clock_us 26000000
# mac good err airtime_us last_rx_us bsr_be qs_frames data null mgmt ctrl retries ppdus mpdus untimed unique gaps last_rate(preamble/bw/mcs/sgi)
28:d0:43:80:fe:25 1250 3 780000 25950000 -1 0 1250 0 0 0 52 312 1250 0 1200 5200 1/3/7/1
"""


def test_snapshot_is_the_change_since_start():
    snap = ap_probe.snapshot(ap_probe.parse_dump(DUMP0), ap_probe.parse_dump(DUMP1),
                             {S1: "sta4", S2: "sta3"}, ap_rx={S1: 2300}, ap_rx_base={S1: 1150})
    s = snap["stations"]["sta4"]
    assert (s["rx_fragment_count"], s["fcs_error_count"], s["airtime_used_us"]) == (1200, 3, 750000)
    assert s["bsr_queue_ac_be"] is None and s["last_rx_s_ago"] == 0.05
    assert s["last_rx_timestamp_us"] == 25950000 - 1000000
    assert (s["ppdus"], s["mpdus_per_ppdu"], s["unique_msdus"], s["seq_never_heard"]) == (300, 4.0, 1152, 5000)
    assert s["ap_rx_packets"] == 1150 and s["last_rate"] == "8M MCS7s"
    assert snap["stations"]["sta3"] == {"mac": S2, "heard": False}
    assert snap["capture"]["frames"] == 1400
    text = "\n".join(ap_probe.notes(snap))
    assert "nothing from sta3" in text and "Queue Size" in text and "never reached the AP" in text
    assert "sta4" in ap_probe.summary(snap, 25.0)
    json.dumps(snap)


def test_ap_probe_over_stand_in_ssh(tmp_path, monkeypatch, capsys):
    (tmp_path / "d0").write_text(DUMP0)
    (tmp_path / "d1").write_text(DUMP1)
    n, log = tmp_path / "n", tmp_path / "log"
    ssh = tmp_path / "ssh"
    ssh.write_text(f"""#!/bin/bash
echo "$*" >> {log}
for x in "$@"; do [ "$x" = -O ] || [ "$x" = -N ] && exit 0; done
cmd="${{@: -1}}"
case "$cmd" in
  *@@STATIONS*) k=$(cat {n} 2>/dev/null || echo 0); echo $((k+1)) > {n}; cat {tmp_path}/d$(( k > 0 ? 1 : 0 ))
                echo @@STATIONS; printf 'Station {S1} (on wlan0)\\n\\trx packets:\\t%d\\n' $(( k * 1200 ))
                echo @@AGREEMENTS ;;
  *build_id*) echo f4c2883315aa ;;
  "echo 1 > /sys/module/morse/parameters/sta_probe") exit 0 ;;
  *) exit 1 ;;
esac
""")
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    ap_probe.main(["--sta", f"sta4={S1}", "--enable", "--epoch", "0.2", "--epochs", "1"])
    out, err = capsys.readouterr()
    snap = json.loads(out.strip().splitlines()[-1])
    assert snap["stations"]["sta4"]["rx_fragment_count"] == 1200 and snap["driver_build"] == "f4c2883315aa"
    assert "probe switched on" in err and "agent inputs 1-5, measured at the AP" in err
    assert any("echo 1 > /sys/module/morse/parameters/sta_probe" in c for c in log.read_text().splitlines())


def test_ap_probe_refuses_an_unpatched_driver(tmp_path, monkeypatch):
    ssh = tmp_path / "ssh"
    ssh.write_text("""#!/bin/bash
for x in "$@"; do [ "$x" = -O ] || [ "$x" = -N ] && exit 0; done
case "${@: -1}" in *build_id*) echo 9b8ffb8ca4e4 ;; *) exit 1 ;; esac
""")
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    with pytest.raises(SystemExit) as e:
        ap_probe.main(["--sta", f"sta4={S1}", "--epochs", "1"])
    assert "9b8ffb8ca4e4" in str(e.value) and "901-sta-probe.patch" in str(e.value)


def _probe_text(on, frames, clock):
    return (f"# driver build f4c2883315aa\n# sta_probe {on} frames {frames} ndp 0 beacons 0 pv1 0 no_addr 0 "
            f"table_full 0 clock_us {clock}\n@@STATIONS\n@@AGREEMENTS\n")


def test_a_start_read_waits_for_the_probes_first_frame(monkeypatch):
    """Just after the switch the probe's clock is 0 until a frame arrives; a run can't start there."""
    monkeypatch.setattr(ap_probe, "SETTLE_WAIT_S", 0.0)
    reads = iter([_probe_text(1, 0, 0), _probe_text(1, 0, 0), _probe_text(1, 3, 17339000000)])
    calls = []

    def run(cmd):
        calls.append(cmd)
        return next(reads)
    text = ap_probe.read_settled(run)
    assert "clock_us 17339000000" in text and len(calls) == 3 and all(c == ap_probe.READ_ALL for c in calls)
    assert ap_probe.read_settled(lambda cmd: None) is None                         # unreachable: say so
    assert "sta_probe 0" in ap_probe.read_settled(lambda cmd: _probe_text(0, 0, 0))  # off: the caller says so
    monkeypatch.setattr(ap_probe, "SETTLE_TRIES", 4)
    n = []
    quiet = ap_probe.read_settled(lambda cmd: n.append(1) or _probe_text(1, 0, 0))
    assert "clock_us 0" in quiet and len(n) == 4                                  # gives up; caller refuses
