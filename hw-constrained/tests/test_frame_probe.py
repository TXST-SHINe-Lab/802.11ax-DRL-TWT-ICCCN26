"""bench/frame_probe.py + live_probe.py: encode frames, decode them back, count as ns-3 defines the inputs."""

import argparse
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))

import frame_probe as fp  # noqa: E402
import live_probe  # noqa: E402

AP = "0c:bf:74:00:0b:a3"
S1 = "28:d0:43:80:fe:25"
S2 = "28:d0:43:80:f6:8c"
OTHER = "aa:bb:cc:dd:ee:ff"
STAS = {S1: "sta1", S2: "sta2"}
HDR = 26  # QoS data header built below: FC, duration, 3 addresses, sequence, QoS Control


def rec(mac_bytes, **rt):
    return fp.build_radiotap(**rt) + mac_bytes


def qos_data(src, seq, *, tid=0, queue=None, retry=False, frag=0, body=b"x" * 100):
    return fp.build_mac(2, 8, AP, src, AP, seq=seq, frag=frag, retry=retry, to_ds=True,
                        qos=fp.qos_control(tid, queue), body=body)


def run(records, stations=STAS, model=None, tmp_path=None):
    probe = fp.FrameProbe(stations=stations, airtime_model=model)
    for r in records:
        probe.feed(r, len(r))
    return probe


def test_radiotap_roundtrip_with_alignment():
    hdr = fp.build_radiotap(tsft=123456789, flags=fp.RT_FLAG_BAD_FCS, ampdu_ref=42)
    rt = fp.parse_radiotap(hdr + b"\0" * 24)
    assert (rt.tsft, rt.flags, rt.ampdu_ref, rt.length) == (123456789, 0x40, 42, len(hdr))
    assert rt.present == ((1 << 0) | (1 << 1) | (1 << 20),)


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
        # sta1: a bad-FCS frame: input 3, not received, but the station did send it (air time)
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
        # an S1G beacon (extension type 3, subtype 1)
        rec(fp.build_mac(3, 1, AP, AP, AP, body=b"\0" * 20), tsft=9000),
    ]
    path = tmp_path / "t.pcap"
    fp.write_pcap(str(path), recs)

    probe = fp.FrameProbe(stations=STAS, airtime_model=(100.0, 2.0))
    with open(path, "rb") as fh:
        for d, orig in fp.read_pcap(fh):
            probe.feed(d, orig)
    probe.flush()
    snap = probe.snapshot()
    s1, s2 = snap["stations"]["sta1"], snap["stations"]["sta2"]

    assert s1["rx_fragment_count"] == 5          # 2 singles + 3 A-MPDU subframes
    assert s1["fcs_error_count"] == 1
    assert s1["bsr_queue_ac_be"] == 2560
    assert s1["retries"] == 1
    assert s1["ppdus"] == 4                      # the A-MPDU is one PPDU; the bad frame is one
    assert s1["last_rx_timestamp_us"] == 3000    # a bad frame is not a reception
    octets = len(qos_data(S1, 1))
    assert s1["ppdu_octets"] == 6 * octets
    assert s1["airtime_used_us"] == round(4 * 100.0 + 2.0 * (6 * octets), 1)

    assert s2["rx_fragment_count"] == 1 and s2["bsr_queue_ac_be"] is None  # TID 5 is not BE
    cap = snap["capture"]
    assert (cap["records"], cap["beacons"], cap["pv1_frames"]) == (11, 1, 1)
    assert (cap["bad_fcs_total"], cap["bad_fcs_other"], cap["other_frames"]) == (1, 0, 2)
    assert (cap["tsft_first_us"], cap["tsft_last_us"]) == (1000, 9000)
    assert {"TSFT", "Flags", "A-MPDU status"} <= set(cap["radiotap_fields"])
    assert snap["twt_setup"]["sta2"]["wake_interval_us"] == 102400
    assert snap["twt_setup"]["sta2"]["direction"] == "from_ap"
    json.dumps(snap)  # serializable


def test_subframes_sharing_a_tsft_are_one_ppdu():
    # The bench sniffer stamps one TSFT per PPDU and emits no A-MPDU status field.
    recs = [rec(qos_data(S1, i), tsft=5000) for i in range(3)] + [rec(qos_data(S1, 9), tsft=6000)]
    probe = run(recs, model=(100.0, 2.0))
    s = probe.snapshot()["stations"]["sta1"]  # the open PPDU is counted without closing it
    assert s["ppdus"] == 2 and s["ppdu_octets"] == 4 * (HDR + 100)
    assert s["airtime_used_us"] == 2 * 100.0 + 2.0 * 4 * (HDR + 100)


def _ppdus_on_a_line(a, b, sizes, reps=6, start=10_000):
    """Back-to-back PPDUs: after the first of each size the gap is exactly a + b*size, else +37 us."""
    recs, t, seq = [], start, 0
    for s in sizes:
        for r in range(reps):
            recs.append(rec(qos_data(S1, seq % 4096, body=b"x" * (s - HDR)), tsft=t))
            seq += 1
            t += int(a + b * s) + (0 if r == 0 else 37)
    return recs


def test_airtime_model_fitted_from_the_capture():
    a, b = 160.0, 1.25
    probe = run(_ppdus_on_a_line(a, b, [1000, 3000, 5000, 7000]), model="auto")
    probe.flush()
    model, source = probe.model()
    assert source == "fitted from this capture"
    assert model == pytest.approx((a, b))
    s = probe.snapshot()["stations"]["sta1"]
    assert s["airtime_used_us"] == pytest.approx(a * s["ppdus"] + b * s["ppdu_octets"], abs=0.1)
    # frozen once found, so the cumulative counter cannot go backwards when new minima arrive
    for r in _ppdus_on_a_line(10.0, 0.5, [1000, 3000, 5000], start=10_000_000):
        probe.feed(r, len(r))
    assert probe.model()[0] == pytest.approx((a, b))


def test_airtime_model_not_fittable_is_unknown_not_zero():
    probe = run(_ppdus_on_a_line(160.0, 1.25, [1000, 3000]), model="auto")  # 2 classes < 3
    snap = probe.snapshot()
    assert snap["stations"]["sta1"]["airtime_used_us"] is None
    assert snap["airtime_model_source"].startswith("not fittable yet")
    assert any("Air time unknown" in n for n in fp.notes(snap))
    assert run([rec(qos_data(S1, 1), tsft=1)]).snapshot()["stations"]["sta1"]["airtime_used_us"] is None


def test_model_argument():
    assert fp.parse_model_arg("auto") == "auto" and fp.parse_model_arg(None) == "auto"
    assert fp.parse_model_arg("none") is None
    assert fp.parse_model_arg("160, 1.25") == (160.0, 1.25)
    for bad in ("A,B", "160", "1,2,3", "160,-1"):
        with pytest.raises(argparse.ArgumentTypeError):
            fp.parse_model_arg(bad)


def test_roster_file(tmp_path):
    p = tmp_path / "stations.conf"
    p.write_text("# name mac tty serial ip\n\nsta1  28:d0:43:80:fb:5d  /dev/ttyACM0  0023  192.168.1.101\n"
                 "sta2  28:D0:43:80:FD:2E  /dev/ttyACM0  001B  192.168.1.152  # note\n")
    assert fp.load_roster(str(p)) == {"28:d0:43:80:fb:5d": "sta1", "28:d0:43:80:fd:2e": "sta2"}
    st = fp.stations_from_args(str(p), ["sta9=aa:bb:cc:dd:ee:01"])
    assert st["aa:bb:cc:dd:ee:01"] == "sta9" and len(st) == 3
    with pytest.raises(SystemExit):
        fp.stations_from_args(None, ["sta1=A,B"])


def test_notes_flag_what_cannot_be_trusted():
    assert "Captured nothing" in fp.notes(fp.FrameProbe(stations=STAS).snapshot())[0]
    snap = run([rec(qos_data(S1, 1), tsft=1)]).snapshot()  # sta2 silent, no beacons, no queue size
    text = "\n".join(fp.notes(snap))
    assert "No beacons in the capture although stations were heard" in text  # filtered, not off-channel
    silent_bss = run([rec(qos_data(OTHER, 1), tsft=1)]).snapshot()
    assert "probably not on the bench channel" in "\n".join(fp.notes(silent_bss))
    assert "Nothing heard from sta2" in text
    assert "No station filled the Queue Size field" in text
    assert "No bad-FCS frames at all" in text
    assert "sta1" in fp.summary(snap)


def test_live_probe_replays_a_capture(tmp_path, capsys):
    recs = [rec(fp.build_mac(3, 1, AP, AP, AP, body=b"\0" * 20), tsft=1)]
    recs += [rec(qos_data(S1, i, queue=1024), tsft=1000 * (i + 1)) for i in range(5)]
    path = tmp_path / "r.pcap"
    fp.write_pcap(str(path), recs)
    save = tmp_path / "saved.pcap"
    live_probe.main(["--capture-cmd", f"cat {path}; sleep 3", "--epoch", "0.5", "--epochs", "1",
                     "--sta", f"sta1={S1}", "--airtime-model", "100,2", "--save", str(save)])
    out, err = capsys.readouterr()
    snap = json.loads(out.strip().splitlines()[-1])
    s = snap["stations"]["sta1"]
    assert (s["rx_fragment_count"], s["bsr_queue_ac_be"], s["ppdus"]) == (5, 1024, 5)
    assert snap["epoch"] == 1 and snap["capture"]["beacons"] == 1
    assert "=== epoch 1 ===" in err and "No bad-FCS frames" in err
    assert save.read_bytes() == path.read_bytes()  # the saved capture is the stream, byte for byte

    # a stream that ends before the epoch does: said so, and the partial epoch still reported
    live_probe.main(["--capture-cmd", f"cat {path}", "--epoch", "30", "--epochs", "1",
                     "--sta", f"sta1={S1}"])
    out, err = capsys.readouterr()
    assert "ended after" in err
    assert json.loads(out.strip().splitlines()[-1])["stations"]["sta1"]["rx_fragment_count"] == 5


def test_live_probe_rejects_a_placeholder_model(capsys):
    with pytest.raises(SystemExit) as e:
        live_probe.main(["--capture-cmd", "true", "--sta", f"sta1={S1}", "--airtime-model", "A,B"])
    assert e.value.code == 2
    assert "two numbers a,b" in capsys.readouterr().err


# --- S1G: the bench sniffer's NDP frames, PHY TLV and protected management frames ----------

SHORT_2M_MCS0 = fp.S1GPhy(fmt=1, bw_mhz=2, mcs=0)
SHORT_8M_MCS7_SGI = fp.S1GPhy(fmt=1, bw_mhz=8, mcs=7, short_gi=True)


def test_s1g_rates_match_the_published_halow_table():
    # data bits per symbol / symbol time = the 1-SS HaLow rates: 0.3, 0.65, 1.35, 2.925, 5.85 Mbit/s at
    # MCS0 (long GI), 32.5 Mbit/s at 8 MHz MCS7 short GI, 0.15 Mbit/s at 1 MHz MCS10
    def mbps(bw, mcs, sgi=False):
        nbpscs, r = fp.S1G_MCS[mcs]
        return float(fp.S1G_DATA_SUBCARRIERS[bw] * nbpscs * r) / fp.S1G_T_SYM_US[sgi]
    assert [round(mbps(bw, 0), 3) for bw in (1, 2, 4, 8, 16)] == [0.3, 0.65, 1.35, 2.925, 5.85]
    assert round(mbps(8, 7, True), 2) == 32.5 and round(mbps(1, 10), 2) == 0.15


def test_s1g_txtime():
    # QoS Null (30 octets) at 2 MHz MCS0: ceil((240 + 8 + 6) / 26) = 10 symbols after a 240 us preamble
    assert fp.s1g_txtime_us(30, SHORT_2M_MCS0) == 240 + 10 * 40
    # 138-octet QoS Data at 8 MHz MCS7 short GI: one 36 us symbol
    assert fp.s1g_txtime_us(138, SHORT_8M_MCS7_SGI) == 240 + 36
    # 1 MHz, MCS10: 560 us preamble, 6 data bits per symbol
    assert fp.s1g_txtime_us(30, fp.S1GPhy(fmt=0, bw_mhz=1, mcs=10)) == 560 + 43 * 40
    # A-MPDU: 4-octet delimiters, every subframe but the last padded to 4 octets
    assert fp.psdu_octets([100, 101, 102]) == 104 + 108 + 106 and fp.psdu_octets([77]) == 77


def test_s1g_tlv_roundtrip_and_exact_airtime():
    hdr = fp.build_radiotap(tsft=5, flags=fp.RT_FLAG_FCS_AT_END, s1g=SHORT_8M_MCS7_SGI)
    rt = fp.parse_radiotap(hdr + b"\0" * 30)
    assert rt.s1g == SHORT_8M_MCS7_SGI and rt.tlv_types == (fp.S1G_TLV_TYPE,)
    null = fp.build_mac(2, 12, AP, S1, AP, to_ds=True, qos=fp.qos_control(0))   # 26 octets
    data = qos_data(S1, 1, body=b"x" * 108)                                     # 134 octets
    recs = [rec(null, tsft=1000, s1g=SHORT_2M_MCS0),
            rec(data, tsft=2000, s1g=SHORT_8M_MCS7_SGI),
            rec(data, tsft=2000, s1g=SHORT_8M_MCS7_SGI)]                        # 2-subframe A-MPDU
    snap = run(recs, model=None).snapshot()   # no line needed: every PPDU carries its TXVECTOR
    s = snap["stations"]["sta1"]
    want = fp.s1g_txtime_us(26, SHORT_2M_MCS0) + fp.s1g_txtime_us(fp.psdu_octets([134, 134]), SHORT_8M_MCS7_SGI)
    assert s["airtime_used_us"] == want and s["ppdus"] == 2 and s["ppdus_timed_by_line"] == 0
    assert s["phy"] == {"2M MCS0": 1, "8M MCS7s": 1}
    assert snap["airtime_method"].startswith("exact")
    assert (s["rx_fragment_count"], s["null_frames"], s["data_frames"]) == (3, 1, 2)


def test_ndp_records_are_not_read_as_mac_frames():
    # The sniffer delivers S1G NDP frames as radiotap (0-length PSDU = 2) + 8 octets of NDP content;
    # read as a header, those octets look like random frame types, some with PV = 1.
    ndp = fp.build_radiotap(tsft=7, zero_length_psdu=2) + bytes.fromhex("b2cc0f0080000000")
    probe = run([ndp, rec(qos_data(S1, 1), tsft=8)])
    cap = probe.snapshot()["capture"]
    assert (cap["ndp_frames"], cap["pv1_frames"], cap["other_frames"]) == (1, 0, 0)
    assert probe.snapshot()["stations"]["sta1"]["rx_fragment_count"] == 1


def test_encrypted_action_frames_are_counted_not_decoded():
    body = fp.build_twt_setup(1, interval_us=102400, duration_us=15104)
    frame = bytearray(fp.build_mac(0, 13, S1, AP, AP, body=body))
    frame[1] |= 0x40  # Protected Frame
    snap = run([rec(bytes(frame), tsft=1)]).snapshot()
    assert snap["capture"]["protected_mgmt"] == 1 and snap["twt_setup"] == {}
    assert any("encrypted" in n for n in fp.notes(snap))


# Real bench captures stay in the lab's private hardware repo; point HALOW_CAPTURES at its
# captures/ folder to check the decoder against them.
CAPTURES = os.environ.get("HALOW_CAPTURES", "")


@pytest.mark.skipif(not os.path.isfile(os.path.join(CAPTURES, "twt_air_update.pcap")),
                    reason="set HALOW_CAPTURES to the hardware repo's captures/ folder")
def test_real_bench_capture():
    stations = {"28:d0:43:80:fb:5d": "sta1", "28:d0:43:80:fe:25": "sta4",
                "28:d0:43:80:f8:81": "sta5", "28:d0:43:80:f6:93": "old"}
    probe = fp.FrameProbe(stations=stations, airtime_model=None)
    with open(os.path.join(CAPTURES, "twt_air_update.pcap"), "rb") as fh:
        for d, orig in fp.read_pcap(fh):
            probe.feed(d, orig)
    probe.flush()
    snap = probe.snapshot()
    cap = snap["capture"]
    assert cap["ndp_frames"] == 689 and cap["pv1_frames"] == 0 and cap["beacons"] == 485
    assert cap["protected_mgmt"] == 4          # the AP's TWT updates, sent while the BSS used MFP
    assert snap["airtime_method"].startswith("exact")
    for s in snap["stations"].values():
        assert s["rx_fragment_count"] > 100 and s["qos_queue_frames"] == 0
        assert s["airtime_used_us"] > 0 and s["ppdus_timed_by_line"] == 0


def test_ap_station_dump_and_verdicts():
    dump = ("Station 28:d0:43:80:fe:25 (on wlan0)\n\tinactive time:\t40 ms\n\trx bytes:\t9000\n"
            "\trx packets:\t1500\n\ttx packets:\t30\n"
            "Station 28:D0:43:80:F6:8C (on wlan0)\n\trx packets:\t7\n")
    assert live_probe.parse_station_dump(dump) == {S1: 1500, S2: 7}
    assert live_probe.ap_verdict(1000, 1010, 50.0) == "match"
    assert "one burst" in live_probe.ap_verdict(1094, 1037, 41.5)
    assert "never received" in live_probe.ap_verdict(1000, 1300, 40.0)
    assert "missed 300" in live_probe.ap_verdict(1300, 1000, 40.0)
    snap = run([rec(qos_data(S1, i), tsft=i + 1) for i in range(9)]).snapshot()
    snap["ap"] = {"host": "mmap", "reachable": True, "window_s": 25.0,
                  "stations": {"sta1": {"ap": 9, "sniffer": 9}, "sta2": {"ap": None, "sniffer": 0}}}
    text = "\n".join(live_probe.ap_lines(snap))
    assert "sta1: AP 9, sniffer 9 (100%) - match" in text and "sta2: not associated at the AP" in text
    snap["ap"] = {"host": "mmap", "reachable": False}
    assert "could not read the AP" in live_probe.ap_lines(snap)[0]


# --- the 2.8.5 sniffer: an A-MPDU status field that never changes --------------------------
# Seen on the bench (probe1.pcap --dump): reference 1 and flags 0x004c ("last subframe known",
# "is last", EOF) on every subframe, while subframes of one PPDU share a TSFT.
CONST_FLAGS = fp.AMPDU_LAST_KNOWN | fp.AMPDU_IS_LAST | 0x40


def _bench_285(n_bursts=3, ampdus_per_burst=4, per_ampdu=5, ref=1, flags=CONST_FLAGS, skip=0):
    """Bursts 1 s apart; in each, A-MPDUs of per_ampdu subframes sharing one TSFT. skip: sequence
    numbers the station uses between bursts without sending (dropped before the air)."""
    recs, seq = [], 0
    for b in range(n_bursts):
        t = 1_000_000 * (b + 1)
        for _ in range(ampdus_per_burst):
            for _ in range(per_ampdu):
                recs.append(rec(qos_data(S1, seq % 4096, body=b"x" * 1500), tsft=t, ampdu_ref=ref,
                                ampdu_flags=flags, s1g=SHORT_8M_MCS7_SGI))
                seq += 1
            t += 2500
        seq += skip
    return recs


def test_constant_ampdu_field_still_splits_ppdus_by_tsft():
    snap = run(_bench_285()).snapshot()
    s = snap["stations"]["sta1"]
    assert s["ppdus"] == 12 and s["mpdus_per_ppdu"] == 5.0          # 3 bursts x 4 A-MPDUs of 5
    assert s["bursts"] == 3 and s["frames_per_burst"] == 20.0 and s["burst_period_ms"] == 1000.0
    one = fp.s1g_txtime_us(fp.psdu_octets([HDR + 1500] * 5), SHORT_8M_MCS7_SGI)
    assert s["airtime_used_us"] == 12 * one                          # neither one giant PPDU nor 60
    cap = snap["capture"]
    assert cap["ampdu_refs_distinct"] == 1 and cap["ampdu_flag_values"] == ["0x004c"]
    assert any("A-MPDU field is constant" in n for n in fp.notes(snap))


def test_ampdu_last_flag_is_used_only_without_a_timestamp():
    last = fp.AMPDU_LAST_KNOWN | fp.AMPDU_IS_LAST
    no_ts = [rec(qos_data(S1, 1), ampdu_ref=3, ampdu_flags=fp.AMPDU_LAST_KNOWN),
             rec(qos_data(S1, 2), ampdu_ref=3, ampdu_flags=last),
             rec(qos_data(S1, 3), ampdu_ref=3, ampdu_flags=last)]
    assert run(no_ts).snapshot()["stations"]["sta1"]["ppdus"] == 2
    with_ts = [rec(qos_data(S1, i), tsft=7, ampdu_ref=1, ampdu_flags=last) for i in range(3)]
    assert run(with_ts).snapshot()["stations"]["sta1"]["ppdus"] == 1   # every frame says "last"


def test_sequence_numbers_unique_and_never_heard():
    t = fp.SeqTrack()
    for q in (10, 11, 11, 15, 13, 16):          # copy of 11; 12-14 skipped, then 13 arrives late
        t.add(q)
    assert (t.unique, t.gaps) == (5, 2)          # 10 11 15 13 16 heard; 12 and 14 never
    w = fp.SeqTrack()
    for q in (4094, 4095, 1):                    # wraps at 4096: 0 skipped
        w.add(q)
    assert (w.unique, w.gaps) == (3, 1)
    snap = run(_bench_285(skip=40)).snapshot()   # 20 sent per burst, 40 more numbers used between
    s = snap["stations"]["sta1"]
    assert (s["unique_msdus"], s["seq_never_heard"]) == (60, 80)
    assert any("never appeared on the air" in n for n in fp.notes(snap))


def test_dump_shows_tsft_reference_and_sequence(tmp_path, capsys):
    path = tmp_path / "d.pcap"
    fp.write_pcap(str(path), _bench_285(n_bursts=1, ampdus_per_burst=2, per_ampdu=2))
    fp.main([str(path), "--sta", f"sta1={S1}", "--dump", "sta1:3"])
    out = capsys.readouterr().out
    rows = out.split("first 3 records from sta1:")[1].strip().splitlines()[1:]
    assert len(rows) == 3
    assert rows[0].split()[:3] == ["1000000", "sta1", "QoS"]
    assert rows[1].split()[1] == "+0" and rows[2].split()[1] == "+2500"   # shared TSFT, then next PPDU
    assert "1/0x004c" in rows[0] and "8M MCS7s" in rows[0]


def test_live_probe_over_stand_in_ssh(tmp_path, monkeypatch, capsys):
    """The whole ssh path: channel set, tcpdump, a reused AP connection, same-window AP check."""
    pcap = tmp_path / "live.pcap"
    fp.write_pcap(str(pcap), _bench_285())
    counter = tmp_path / "n"
    log = tmp_path / "log"
    ssh = tmp_path / "ssh"
    ssh.write_text(f"""#!/bin/bash
echo "$*" >> {log}
for x in "$@"; do [ "$x" = -O ] || [ "$x" = -N ] && exit 0; done
cmd="${{@: -1}}"
case "$cmd" in
  morse_cli*) exit 0 ;;
  tcpdump*) cat {pcap}; sleep 20 ;;
  "iw dev wlan0 station dump")
     n=$(cat {counter} 2>/dev/null || echo 0); echo $((n+1)) > {counter}
     printf 'Station {S1} (on wlan0)\n\trx packets:\t%d\n' $((500 + n*60)) ;;
  *) exit 1 ;;
esac
""")
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    live_probe.main(["--sta", f"sta1={S1}", "--epoch", "1", "--epochs", "1"])
    out, err = capsys.readouterr()
    snap = json.loads(out.strip().splitlines()[-1])
    assert snap["stations"]["sta1"]["ppdus"] == 12
    # both sides are deltas over the same window: the AP's counter moved 60 between its two reads,
    # and the sniffer's window count is whatever of the replayed 60 frames arrived after the baseline
    v = snap["ap"]["stations"]["sta1"]
    assert v["ap"] == 60 and 0 <= v["sniffer"] <= snap["stations"]["sta1"]["unique_msdus"] == 60
    calls = log.read_text().splitlines()
    assert any("-M" in c and "ControlPersist=120" in c for c in calls)          # master opened
    assert sum("station dump" in c and "ControlMaster=no" in c for c in calls) == 2
    assert any("-O exit" in c for c in calls)                                  # and closed
    assert "AP check: mmap" in err


def test_burst_period_counts_one_service_period_once():
    # 2.4.4-era pattern: a QoS Null at the start and one 63.5 ms later, at the end of each 65 ms
    # service period, once a second: one burst per second, not two.
    null = fp.build_mac(2, 12, AP, S1, AP, to_ds=True, qos=fp.qos_control(0))
    recs = []
    for k in range(6):
        recs += [rec(null, tsft=1_000_000 * k + 37), rec(null, tsft=1_000_000 * k + 63_537)]
    s = run(recs).snapshot()["stations"]["sta1"]
    assert s["bursts"] == 6 and s["burst_period_ms"] == 1000.0
    fast = [rec(qos_data(S1, i), tsft=102_400 * i) for i in range(8)]   # one frame per 102.4 ms
    assert run(fast).snapshot()["stations"]["sta1"]["burst_period_ms"] == 102.4


def test_sequence_tracking_survives_wraparound_when_most_numbers_are_never_heard():
    # What the bench showed: a station uses ~6,400 numbers in 25 s (they wrap at 4096) and only
    # about 1 in 5 reaches the air. Reused numbers after a wrap are new frames, not copies.
    t = fp.SeqTrack()
    heard = list(range(0, 3 * 4096, 8))                 # every 8th number, three wraps' worth
    for i, s in enumerate(heard):
        t.add(s % 4096)
        if i % 10 == 0:
            t.add(s % 4096)                              # a retransmitted copy: not new
    span = heard[-1] - heard[0] + 1
    assert t.unique == len(heard) == 1536
    assert t.gaps == span - len(heard)
