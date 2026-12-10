#!/usr/bin/env python3
"""ap_probe.py - The agent's inputs, measured inside the AP by its driver (901-sta-probe.patch).

Runs on the bench host (cnc-rpi). The patched Morse driver on the AP counts, for every station,
what the chip delivers: the queue size it reports, the air time of its PPDUs (from each
frame's S1G rate code), frames received and frames flagged in error, the time of its last
frame. This reads that table from the AP's debugfs over one ssh connection, once per epoch,
and prints the agent's inputs 1-5 for each station, plus how each station is sending.

    python3 ap_probe.py --roster config/stations.conf --epochs 1
    python3 ap_probe.py --roster config/stations.conf --enable --epochs 1

The probe is off until enabled. --enable switches it on (writes 1 to the driver's sta_probe
parameter on the AP, which also clears the table); without --enable this only reads. Counters
are cumulative in the driver; each report shows the change since this program started, which
is what the agent's observation is built from.

Read-only apart from --enable: it never touches the schedule or the stations. It also reads
the AP's `iw station dump` beside the probe, so the probe's frame counts can be checked
against mac80211's own.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frame_probe as fp  # noqa: E402
import live_probe as lp  # noqa: E402

DEBUGFS = "D=$(ls -d /sys/kernel/debug/ieee80211/*/morse 2>/dev/null | head -1); cat $D/sta_probe"
# The probe, mac80211's station dump and the TWT agreements in ONE command, so all three are
# read at the same moment. Read one after the other, a station's whole TWT burst can land
# between two of them, and the counters disagree by that burst (seen: 96 frames on sta4).
STATIONS_MARK, AGREEMENTS_MARK = "@@STATIONS", "@@AGREEMENTS"
READ_ALL = (DEBUGFS + f"; echo {STATIONS_MARK}; iw dev wlan0 station dump; echo {AGREEMENTS_MARK}; "
            "cat $D/twt_sta_agreements 2>/dev/null")
PARAM = "/sys/module/morse/parameters/sta_probe"
BUILD = "cat /sys/module/morse/parameters/build_id"

FIELDS = ("good", "err", "airtime_us", "last_rx_us", "bsr_be", "qs_frames", "data", "null", "mgmt",
          "ctrl", "retries", "ppdus", "mpdus", "untimed", "unique", "gaps")
CUMULATIVE = ("good", "err", "airtime_us", "qs_frames", "data", "null", "mgmt", "ctrl", "retries",
              "ppdus", "mpdus", "untimed", "unique", "gaps")
GLOBAL = ("frames", "ndp", "beacons", "pv1", "no_addr", "table_full", "clock_us")
PREAMBLE_FMT = {0: 2, 1: 1, 2: 0}  # driver S1G_LONG/SHORT/1M -> radiotap PPDU format
BW_MHZ = {0: 1, 1: 2, 2: 4, 3: 8, 4: 16}


def parse_dump(text: str) -> Dict:
    """The driver's sta_probe file: build, on/off, global counters, one row per transmitter."""
    out: Dict = {"build": None, "enabled": None, "glob": {}, "stations": {}}
    for line in text.splitlines():
        t = line.split()
        if not t:
            continue
        if line.startswith("# driver build"):
            out["build"] = t[3] if len(t) > 3 else None
        elif line.startswith("# sta_probe"):
            out["enabled"] = int(t[2])
            for k, v in zip(t[3::2], t[4::2]):
                if k in GLOBAL:
                    out["glob"][k] = int(v)
        elif not line.startswith("#") and len(t) == len(FIELDS) + 2 and fp.MAC_RE.fullmatch(t[0]):
            row = {k: int(v) for k, v in zip(FIELDS, t[1:-1])}
            pre, bw, mcs, sgi = (int(x) for x in t[-1].split("/"))
            row["last_rate"] = (f"{BW_MHZ.get(bw, '?')}M MCS{mcs}{'s' if sgi else ''}"
                                if row["good"] else "-")
            row["preamble"] = pre
            out["stations"][t[0].lower()] = row
    return out


def split_all(text: str):
    """READ_ALL's output -> (probe file, station dump, agreements); the last two may be empty."""
    probe, _, rest = text.partition(STATIONS_MARK)
    stations, _, agreements = rest.partition(AGREEMENTS_MARK)
    return probe, stations, agreements


SETTLE_TRIES, SETTLE_WAIT_S = 60, 0.5


def read_settled(run) -> Optional[str]:
    """READ_ALL, once the probe has a clock a run can start from.

    The probe's clock (clock_us) is the chip time of the newest frame it has seen. Switching the
    probe on clears it to 0, and it stays 0 until the next frame arrives. A start read taken in
    that gap measures every later "last heard" from when the chip started (hours ago) instead of
    from the start of the run (the lunch runs of 2026-12-05, before this was added). So read
    again until a frame has arrived: under cfg1 that takes at most about a second.
    None if the AP can't be reached; the last read if nothing arrived in time (clock still 0)."""
    text = None
    for k in range(SETTLE_TRIES):
        if k:
            time.sleep(SETTLE_WAIT_S)
        text = run(READ_ALL)
        if text is None:
            return None
        probe, _, _ = split_all(text)
        if "# sta_probe" not in probe:
            return text
        now = parse_dump(probe)
        if not now["enabled"] or now["glob"].get("clock_us", 0) > 0:
            return text
    return text


def snapshot(base: Dict, now: Dict, stations: Dict[str, str], ap_rx: Optional[Dict[str, int]] = None,
             ap_rx_base: Optional[Dict[str, int]] = None) -> Dict:
    """The agent's inputs per station as the change since `base`, in frame_probe's key names."""
    clock = now["glob"].get("clock_us", 0)
    clock0 = base["glob"].get("clock_us", 0)
    out: Dict = {"source": "AP driver sta_probe", "driver_build": now["build"], "probe_on": now["enabled"],
                 "capture": {k: now["glob"].get(k, 0) - base["glob"].get(k, 0) for k in GLOBAL if k != "clock_us"},
                 "clock_us": clock, "stations": {}}
    for mac, name in stations.items():
        n = now["stations"].get(mac)
        b = base["stations"].get(mac, {})
        if n is None:
            out["stations"][name] = {"mac": mac, "heard": False}
            continue
        d = {k: n[k] - b.get(k, 0) for k in CUMULATIVE}
        s = {
            "mac": mac, "heard": True,
            # the agent's inputs 1-5
            "bsr_queue_ac_be": None if n["bsr_be"] < 0 else n["bsr_be"],
            "airtime_used_us": d["airtime_us"],
            "fcs_error_count": d["err"],
            "rx_fragment_count": d["good"],
            "last_rx_timestamp_us": max(0, n["last_rx_us"] - clock0) if n["last_rx_us"] else 0,
            # how they were obtained
            "last_rx_s_ago": round((clock - n["last_rx_us"]) / 1e6, 2) if n["last_rx_us"] else None,
            "ppdus": d["ppdus"], "mpdus_per_ppdu": round(d["mpdus"] / d["ppdus"], 2) if d["ppdus"] else None,
            "ppdus_untimed": d["untimed"], "data_frames": d["data"], "null_frames": d["null"],
            "mgmt_frames": d["mgmt"], "ctrl_frames": d["ctrl"], "retries": d["retries"],
            "qos_queue_frames": d["qs_frames"], "unique_msdus": d["unique"], "seq_never_heard": d["gaps"],
            "last_rate": n["last_rate"],
        }
        if ap_rx is not None and ap_rx_base is not None and mac in ap_rx and mac in ap_rx_base:
            s["ap_rx_packets"] = ap_rx[mac] - ap_rx_base[mac]
        out["stations"][name] = s
    return out


def summary(snap: Dict, seconds: Optional[float] = None) -> str:
    cap = snap["capture"]
    span = f" in {seconds:.1f} s" if seconds else ""
    lines = [f"AP driver probe (build {snap['driver_build']}): {cap['frames']} frames{span} | beacons "
             f"{cap['beacons']} | S1G NDP {cap['ndp']} | PV1 {cap['pv1']} | no address {cap['no_addr']} | "
             f"table full {cap['table_full']}", "", "agent inputs 1-5, measured at the AP:"]
    hdr = f"{'station':<9}{'1 BSR_BE':>10}{'2 airtime':>11}{'3 err':>8}{'4 RX MPDUs':>12}{'5 last RX':>11}"
    lines += [hdr, f"{'':<9}{'bytes':>10}{'ms':>11}{'frames':>8}{'':>12}{'s ago':>11}", "-" * len(hdr)]
    for name in sorted(snap["stations"]):
        s = snap["stations"][name]
        if not s["heard"]:
            lines.append(f"{name:<9}{'not heard by the AP':>40}")
            continue
        bsr = "unknown" if s["bsr_queue_ac_be"] is None else str(s["bsr_queue_ac_be"])
        ago = "never" if s["last_rx_s_ago"] is None else f"{s['last_rx_s_ago']:.2f}"
        lines.append(f"{name:<9}{bsr:>10}{s['airtime_used_us'] / 1000:>11.1f}{s['fcs_error_count']:>8}"
                     f"{s['rx_fragment_count']:>12}{ago:>11}")
    lines += ["", "how each station is sending:"]
    hdr2 = (f"{'station':<9}{'data':>6}{'null':>5}{'PPDUs':>7}{'MPDU/':>6}{'retry':>6}{'unique':>7}"
            f"{'never':>7}{'AP rx':>7}  last PHY")
    lines += [hdr2, f"{'':<9}{'':>6}{'':>5}{'':>7}{'PPDU':>6}{'':>6}{'MSDUs':>7}{'heard':>7}{'pkts':>7}",
              "-" * (len(hdr2) + 10)]
    for name in sorted(snap["stations"]):
        s = snap["stations"][name]
        if not s["heard"]:
            continue
        per = "-" if s["mpdus_per_ppdu"] is None else f"{s['mpdus_per_ppdu']:.1f}"
        rx = str(s.get("ap_rx_packets", "-"))
        lines.append(f"{name:<9}{s['data_frames']:>6}{s['null_frames']:>5}{s['ppdus']:>7}{per:>6}{s['retries']:>6}"
                     f"{s['unique_msdus']:>7}{s['seq_never_heard']:>7}{rx:>7}  {s['last_rate']}")
    return "\n".join(lines)


def notes(snap: Dict) -> List[str]:
    out = []
    stas = snap["stations"]
    heard = [n for n, s in sorted(stas.items()) if s["heard"] and s["rx_fragment_count"] + s["fcs_error_count"] > 0]
    silent = [n for n in sorted(stas) if n not in heard]
    if silent:
        out.append(f"The AP received nothing from {', '.join(silent)} in this window. Check they are powered and "
                   "associated (./scripts/demo.sh status) before reading their zeros as data.")
    if heard and not any(stas[n]["qos_queue_frames"] for n in heard):
        out.append("No station filled the Queue Size field (QoS Control bit 4): input 1 has no source "
                   "with this station firmware, at the AP or anywhere else.")
    if heard and not any(stas[n]["fcs_error_count"] for n in heard):
        out.append("No frame arrived flagged in error. Either none failed, or the chip drops failed frames "
                   "before the host sees them; input 3 = 0 cannot tell the two apart yet.")
    for n in heard:
        s = stas[n]
        used = s["unique_msdus"] + s["seq_never_heard"]
        if used and s["seq_never_heard"] > 0.2 * used:
            out.append(f"{n}: {s['seq_never_heard']} of the {used} sequence numbers it used never reached the AP "
                       f"({100 * s['seq_never_heard'] // used}%): packets it dropped before sending, or lost after "
                       "every retry.")
        if s["ppdus_untimed"]:
            out.append(f"{n}: {s['ppdus_untimed']} PPDUs used a rate with no defined S1G duration and are not in "
                       "its air time.")
        # mac80211 counts every frame it accepts from the station, null frames included, after
        # dropping repeated copies: the probe's distinct data frames plus its null and management
        # frames. On the bench they agreed exactly for every station read in one go.
        rx = s.get("ap_rx_packets")
        mine = s["unique_msdus"] + s["null_frames"] + s["mgmt_frames"]
        if rx is not None and abs(mine - rx) > max(3, 0.02 * rx):
            out.append(f"{n}: the probe saw {mine} frames (distinct data + null + management), mac80211 counted {rx}.")
    if snap["capture"]["table_full"]:
        out.append(f"{snap['capture']['table_full']} frames came from addresses the probe's 32-entry table had "
                   "no room for.")
    if snap["capture"]["pv1"]:
        out.append(f"{snap['capture']['pv1']} PV1 short-header frames were counted but not attributed.")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="mmap", help="the AP (ssh name)")
    p.add_argument("--roster", default=None, help="config/stations.conf of the hardware repo")
    p.add_argument("--sta", action="append", default=None, help="name=MAC (adds to / overrides the roster)")
    p.add_argument("--enable", action="store_true", help="switch the probe on first (clears its table)")
    p.add_argument("--epoch", type=float, default=25.0, help="seconds per report")
    p.add_argument("--epochs", type=int, default=1, help="reports, 0 = until Ctrl-C")
    a = p.parse_args(argv)

    stations = fp.stations_from_args(a.roster, a.sta)
    ap = lp.ApReader(a.host)
    ap.open()
    try:
        build = (ap.run(BUILD) or "").strip() or "unknown"
        if a.enable:
            if ap.run(f"echo 1 > {PARAM}") is None:
                raise SystemExit(f"could not switch the probe on: the driver on {a.host} (build {build}) has no "
                                 "sta_probe parameter. It needs 901-sta-probe.patch (bench/ap-probe/README.md).")
            print(f"probe switched on (table cleared) on {a.host}", file=sys.stderr)
        text = read_settled(ap.run)
        probe, dump, _ = split_all(text or "")
        if "# sta_probe" not in probe:
            raise SystemExit(f"no sta_probe file on {a.host}: its driver (build {build}) is not the patched one. "
                             "Deploy 901-sta-probe.patch first (bench/ap-probe/README.md).")
        base = parse_dump(probe)
        if not base["enabled"]:
            raise SystemExit(f"the probe on {a.host} is off. Run again with --enable (that clears it), or on the AP: "
                             f"echo 1 > {PARAM}")
        if not base["glob"].get("clock_us"):
            raise SystemExit(f"the AP has received no frame since the probe was switched on "
                             f"({SETTLE_TRIES * SETTLE_WAIT_S:.0f} s). Check the stations are up "
                             "(./scripts/demo.sh status) before reading anything.")
        ap_rx_base = lp.parse_station_dump(dump)
        t0 = time.time()
        print(f"reading {a.host} every {a.epoch:.0f} s ...", file=sys.stderr)
        done = 0
        while a.epochs == 0 or done < a.epochs:
            time.sleep(max(0.0, t0 + a.epoch * (done + 1) - time.time()))
            text = ap.run(READ_ALL)
            probe, dump, _ = split_all(text or "")
            if "# sta_probe" not in probe:
                print(f"NOTE: could not read the probe on {a.host} this epoch.", file=sys.stderr)
                done += 1
                continue
            now = parse_dump(probe)
            if now["glob"].get("frames", 0) < base["glob"].get("frames", 0):
                print("NOTE: the probe's table was cleared since the last read (re-enabled?); starting over.",
                      file=sys.stderr)
                base, ap_rx_base, t0, done = now, lp.parse_station_dump(dump), time.time(), 0
                continue
            done += 1
            snap = snapshot(base, now, stations, lp.parse_station_dump(dump), ap_rx_base)
            snap.update(epoch=done, seconds=round(time.time() - t0, 1), wall_time=round(time.time(), 3))
            print(f"\n=== epoch {done} ===", file=sys.stderr)
            print(summary(snap, snap["seconds"]), file=sys.stderr)
            if done == a.epochs:
                for n in notes(snap):
                    print("NOTE: " + n, file=sys.stderr)
            print(json.dumps(snap), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        ap.close()


if __name__ == "__main__":
    main()
