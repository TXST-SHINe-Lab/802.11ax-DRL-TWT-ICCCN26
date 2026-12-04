"""bench/frame_probe.py: encode frames, decode them back, and count as ns-3 defines the inputs."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))

import frame_probe as fp  # noqa: E402

AP = "0c:bf:74:00:0b:a3"
S1 = "28:d0:43:80:fe:25"
S2 = "28:d0:43:80:f6:8c"
OTHER = "aa:bb:cc:dd:ee:ff"
STAS = {S1: "sta1", S2: "sta2"}


def rec(mac_bytes, **rt):
    return fp.build_radiotap(**rt) + mac_bytes


def qos_data(src, seq, *, tid=0, queue=None, retry=False, frag=0, body=b"x" * 100):
    return fp.build_mac(2, 8, AP, src, AP, seq=seq, frag=frag, retry=retry, to_ds=True,
                        qos=fp.qos_control(tid, queue), body=body)


def test_radiotap_roundtrip_with_alignment():
    hdr = fp.build_radiotap(tsft=123456789, flags=fp.RT_FLAG_BAD_FCS, ampdu_ref=42)
    rt = fp.parse_radiotap(hdr + b"\0" * 24)
    assert (rt.tsft, rt.flags, rt.ampdu_ref, rt.length) == (123456789, 0x40, 42, len(hdr))


def test_mac_and_queue_size_roundtrip():
    m = fp.parse_mac(qos_data(S1, 7, tid=3, queue=3000, retry=True, frag=2))
    assert (m.ftype, m.subtype, m.addr2, m.retry, m.frag) == (2, 8, S1, True, 2)
    assert fp.queue_size_bytes(m.qos) == (3, 12 * 256)  # 3000 bytes -> 12 units, rounded up
    assert fp.queue_size_bytes(fp.qos_control(0)) is None  # bit 4 clear: no queue size
    assert fp.queue_size_bytes(0x10 | (255 << 8)) is None  # 255 = unspecified


def test_twt_setup_roundtrip():
    body = fp.build_twt_setup(5, interval_us=102400, duration_us=15104, twt_us=17000, command=4)
    t = fp.find_twt_in_action(body)
    assert t["wake_interval_us"] == 102400
    assert t["wake_duration_us"] == 15104
    assert t["target_wake_time_us"] == 17000 and t["setup_command"] == "accept"
    big = fp.find_twt_in_action(fp.build_twt_setup(1, interval_us=1_000_000, duration_us=65280))
    assert big["wake_interval_us"] == 1_000_000 and big["wake_duration_us"] == 65280


def test_probe_counts_like_ns3(tmp_path):
    recs = [
        # sta1: two single MPDUs, the second reporting 2560 bytes queued on BE
        rec(qos_data(S1, 1), tsft=1000),
        rec(qos_data(S1, 2, queue=2560), tsft=2000),
        # sta1: an A-MPDU of 3 subframes (one PPDU), one a retry
        rec(qos_data(S1, 3), tsft=3000, ampdu_ref=9),
        rec(qos_data(S1, 4, retry=True), tsft=3000, ampdu_ref=9),
        rec(qos_data(S1, 5), tsft=3000, ampdu_ref=9),
        # sta1: a bad-FCS frame (input 3), not counted as received
        rec(qos_data(S1, 6), tsft=4000, flags=fp.RT_FLAG_BAD_FCS),
        # sta2: one frame with a video-TID queue size (not BE, so not input 1)
        rec(qos_data(S2, 1, tid=5, queue=512), tsft=5000),
        # other BSS and a PV1 frame: ignored / counted
        rec(qos_data(OTHER, 1), tsft=6000),
        rec(fp.build_mac(2, 0, AP, S1, AP, pv=1), tsft=7000),
        # the AP's TWT Setup to sta2 (management action frame)
        rec(fp.build_mac(0, 13, S2, AP, AP,
                         body=fp.build_twt_setup(2, interval_us=102400, duration_us=15104, twt_us=17000)),
            tsft=8000),
    ]
    path = tmp_path / "t.pcap"
    fp.write_pcap(str(path), recs)

    probe = fp.FrameProbe(stations=STAS, airtime_model=(100.0, 2.0))
    with open(path, "rb") as fh:
        for d, orig in fp.read_pcap(fh):
            probe.feed(d, orig)
    snap = probe.snapshot()
    s1, s2 = snap["stations"]["sta1"], snap["stations"]["sta2"]

    assert s1["rx_fragment_count"] == 5          # 2 singles + 3 A-MPDU subframes
    assert s1["fcs_error_count"] == 1
    assert s1["bsr_queue_ac_be"] == 2560
    assert s1["retries"] == 1
    assert s1["ppdus"] == 3                      # the A-MPDU is one PPDU
    assert s1["last_rx_timestamp_us"] == 3000
    octets = len(qos_data(S1, 1))
    assert s1["airtime_used_us"] == round(3 * 100.0 + 2.0 * (5 * octets), 1)

    assert s2["rx_fragment_count"] == 1 and s2["bsr_queue_ac_be"] is None  # TID 5 is not BE
    assert snap["pv1_frames"] == 1
    assert snap["twt_setup"]["sta2"]["wake_interval_us"] == 102400
    assert snap["twt_setup"]["sta2"]["direction"] == "from_ap"
    json.dumps(snap)  # serializable


def test_airtime_unknown_without_model(tmp_path):
    path = tmp_path / "u.pcap"
    fp.write_pcap(str(path), [rec(qos_data(S1, 1), tsft=1)])
    probe = fp.FrameProbe(stations=STAS)
    with open(path, "rb") as fh:
        for d, orig in fp.read_pcap(fh):
            probe.feed(d, orig)
    assert probe.snapshot()["stations"]["sta1"]["airtime_used_us"] is None
