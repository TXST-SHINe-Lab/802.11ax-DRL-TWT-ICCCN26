#!/usr/bin/env python3
"""frame_probe.py - Recover the agent's four frame-level inputs from captured 802.11 frames.

On the bench the AP's `iw station dump` has no queue size, its tx/rx duration reads 0 us, and it
keeps no per-station FCS-error or per-MPDU count. ns-3 derived these four inputs from the
frames the AP received (twt-trace-callbacks.cc), so the same definitions can be recovered by
decoding the same frames, captured as radiotap (DLT 127) on a monitor interface:

  input                 ns-3 definition (twt-trace-callbacks.cc)          decoded here from
  --------------------  ------------------------------------------------  ---------------------------------
  bsr_queue_ac_be       last Queue Size the STA reported for TID 0 or 3   QoS Control, bit 4 = 1:
                        (bytes)                                            bits 8-15 x 256 octets
  airtime_used_us       running sum of the STA's PPDU durations           MPDUs grouped into PPDUs (A-MPDU
                                                                           reference, else timestamp), each
                                                                           PPDU timed by its on-air length
  fcs_error_count       failed MPDUs attributed by address 2              radiotap Flags "bad FCS" (0x40),
                                                                           address 2 = the STA
  rx_fragment_count     MPDUs received successfully                       good MPDUs whose address 2 is the
                                                                           STA, A-MPDU subframes included
  last_rx_timestamp_us  time of the STA's last received frame             radiotap TSFT of its last good frame

Everything is cumulative from the start of the capture, like the ns-3 counters, so the
observation's deltas work unchanged.

Limits, stated so nobody mistakes them for measurements:
  * Queue size exists only if the station's firmware sets QoS Control bit 4. If it never does,
    `qos_queue_frames` stays 0 and bsr_queue_ac_be is reported as unknown (None), not 0.
  * Bad-FCS frames are delivered only by a monitor interface with the `fcsfail` flag, and the
    header of a corrupted frame can itself be corrupt: attribution by address 2 is the same
    best effort ns-3 makes.
  * Airtime needs a duration per PPDU: pass the model (us = a + b * on-air octets) that
    scripts/sniff_sp_check.py prints as "PPDU air-time model fitted from this capture".
    Without one, airtime_used_us is reported as unknown (None).
  * 802.11ah PV1 (short-header) frames are counted, not decoded: `pv1_frames` says whether
    the stations use them at all.

usage:
    frame_probe.py capture.pcap --sta sta1=28:d0:43:80:fe:25 --sta sta2=... [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from dataclasses import dataclass, field
from typing import BinaryIO, Dict, Iterator, List, Optional, Tuple

DLT_RADIOTAP = 127

# Radiotap fields (bit: (alignment, size)), present-bitmap namespace 0. Enough to skip to and
# read the fields used here; an unknown bit before the last one needed stops the parse safely.
RT_FIELDS = {
    0: (8, 8),   # TSFT
    1: (1, 1),   # Flags
    2: (1, 1),   # Rate
    3: (2, 4),   # Channel
    4: (2, 2),   # FHSS
    5: (1, 1),   # dBm antenna signal
    6: (1, 1),   # dBm antenna noise
    7: (2, 2),   # Lock quality
    8: (2, 2),   # TX attenuation
    9: (2, 2),   # dB TX attenuation
    10: (1, 1),  # dBm TX power
    11: (1, 1),  # Antenna
    12: (1, 1),  # dB antenna signal
    13: (1, 1),  # dB antenna noise
    14: (2, 2),  # RX flags
    15: (2, 2),  # TX flags
    16: (1, 1),  # RTS retries
    17: (1, 1),  # Data retries
    18: (4, 8),  # XChannel
    19: (1, 3),  # MCS
    20: (4, 8),  # A-MPDU status
    21: (2, 12), # VHT
    22: (8, 12), # Timestamp
    23: (2, 12), # HE
    24: (2, 12), # HE-MU
    25: (2, 6),  # HE-MU-other-user
    26: (1, 1),  # 0-length PSDU
    27: (2, 4),  # L-SIG
}
RT_FLAG_FCS_AT_END = 0x10
RT_FLAG_BAD_FCS = 0x40

QUEUE_UNIT_OCTETS = 256
QUEUE_UNSPECIFIED = 255
BE_TIDS = (0, 3)


# --- decoding -----------------------------------------------------------------------------


@dataclass
class Radiotap:
    length: int
    tsft: Optional[int] = None
    flags: int = 0
    ampdu_ref: Optional[int] = None


def parse_radiotap(d: bytes) -> Radiotap:
    """Header length, TSFT, Flags and A-MPDU reference. Raises ValueError on a malformed header."""
    if len(d) < 8:
        raise ValueError("short radiotap header")
    _ver, _pad, length = struct.unpack_from("<BBH", d, 0)
    if length < 8 or length > len(d):
        raise ValueError("bad radiotap length")
    words, off = [], 4
    while True:  # present bitmaps chain through bit 31
        (w,) = struct.unpack_from("<I", d, off)
        words.append(w)
        off += 4
        if not (w & 0x80000000):
            break
        if off + 4 > length:
            raise ValueError("present bitmap overruns the header")
    rt = Radiotap(length=length)
    present = words[0]
    if words[0] & (1 << 29 | 1 << 30):
        # A namespace switch in the first word: fields after it cannot be located without
        # knowing every vendor field. Read only what precedes the switch.
        present &= (1 << 29) - 1
    for bit in range(29):
        if not present & (1 << bit):
            continue
        if bit not in RT_FIELDS:
            break  # unknown field: stop, keep what was read
        align, size = RT_FIELDS[bit]
        off = (off + align - 1) & ~(align - 1)
        if off + size > length:
            break
        if bit == 0:
            (rt.tsft,) = struct.unpack_from("<Q", d, off)
        elif bit == 1:
            rt.flags = d[off]
        elif bit == 20:
            (rt.ampdu_ref,) = struct.unpack_from("<I", d, off)
        off += size
    return rt


@dataclass
class Mac:
    pv: int
    ftype: int
    subtype: int
    retry: bool
    addr2: Optional[str]
    frag: int = 0
    qos: Optional[int] = None  # QoS Control, little-endian 16 bits


def _mac_str(b: bytes) -> str:
    return ":".join(f"{x:02x}" for x in b)


def parse_mac(m: bytes) -> Optional[Mac]:
    """PV0 802.11 header fields used here. PV1 (S1G short header) is identified, not decoded."""
    if len(m) < 2:
        return None
    (fc,) = struct.unpack_from("<H", m, 0)
    pv, ftype, sub = fc & 0x3, (fc >> 2) & 0x3, (fc >> 4) & 0xF
    if pv != 0:
        return Mac(pv=pv, ftype=ftype, subtype=sub, retry=False, addr2=None)
    flags = fc >> 8
    to_ds, from_ds, retry, order = flags & 0x1, flags & 0x2, bool(flags & 0x08), flags & 0x80
    addr2 = _mac_str(m[10:16]) if len(m) >= 16 else None
    mac = Mac(pv=0, ftype=ftype, subtype=sub, retry=retry, addr2=addr2)
    if ftype == 2 and len(m) >= 24:  # data
        (seq,) = struct.unpack_from("<H", m, 22)
        mac.frag = seq & 0xF
        off = 24 + (6 if (to_ds and from_ds) else 0)
        if sub & 0x8 and len(m) >= off + 2:  # QoS subtypes carry QoS Control
            (mac.qos,) = struct.unpack_from("<H", m, off)
    return mac


def queue_size_bytes(qos: Optional[int]) -> Optional[Tuple[int, int]]:
    """(TID, queue bytes) if this QoS Control carries a Queue Size, else None.

    Non-AP STA, QoS Data/Null: bit 4 = 1 means bits 8-15 are Queue Size in 256-octet units
    (IEEE 802.11-2020, 9.2.4.5.6); 255 means unspecified and is not reported.
    """
    if qos is None or not qos & 0x10:
        return None
    q = (qos >> 8) & 0xFF
    if q == QUEUE_UNSPECIFIED:
        return None
    return qos & 0xF, q * QUEUE_UNIT_OCTETS


def read_pcap(fh: BinaryIO) -> Iterator[Tuple[bytes, int]]:
    """(record bytes, original length) for every record of a classic radiotap pcap."""
    gh = fh.read(24)
    if len(gh) < 24:
        return
    (magic,) = struct.unpack("<I", gh[:4])
    if magic in (0xA1B2C3D4, 0xA1B23C4D):
        e = "<"
    elif magic in (0xD4C3B2A1, 0x4D3CB2A1):
        e = ">"
    else:
        raise ValueError(f"not a classic pcap (magic {magic:#x})")
    (dlt,) = struct.unpack(e + "I", gh[20:24])
    if dlt != DLT_RADIOTAP:
        raise ValueError(f"link type {dlt}, expected radiotap ({DLT_RADIOTAP})")
    while True:
        ph = fh.read(16)
        if len(ph) < 16:
            return
        _s, _us, incl, orig = struct.unpack(e + "IIII", ph)
        d = fh.read(incl)
        if len(d) < incl:
            return
        yield d, orig


# --- TWT Setup (management action frames) -------------------------------------------------
#
# The AP negotiates each station's schedule with TWT Setup action frames carrying a TWT element
# (Element ID 216). Decoding them shows, from the air, which wake interval and duration the AP
# actually set for each station: the bench's independent check that a decision was adopted.

TWT_ELEMENT_ID = 216
TWT_SETUP_ACTION = 6       # S1G Action field value "TWT Setup" (IEEE 802.11-2020, Table 9-?? S1G)
TWT_ACTION_CATEGORIES = (22, 23, 30)  # S1G, Unprotected S1G, HE: accept any that carries it
SETUP_COMMANDS = {0: "request", 1: "suggest", 2: "demand", 3: "grouping", 4: "accept",
                  5: "alternate", 6: "dictate", 7: "reject"}


def parse_twt_element(e: bytes) -> Optional[Dict]:
    """Individual TWT parameter set: Control, Request Type, TWT, wake duration, interval mantissa."""
    if len(e) < 1 + 2 + 8 + 1 + 2:
        return None
    control = e[0]
    (req,) = struct.unpack_from("<H", e, 1)
    if control & 0x10:  # broadcast TWT: a different layout, not used on this bench
        return {"broadcast": True}
    (twt,) = struct.unpack_from("<Q", e, 3)
    dur = e[11]
    (mant,) = struct.unpack_from("<H", e, 12)
    exp = (req >> 10) & 0x1F
    unit_us = 1024 if control & 0x02 else 256  # Wake Duration Unit: 0 = 256 us, 1 = 1 TU
    return {
        "setup_command": SETUP_COMMANDS.get((req >> 1) & 0x7, str((req >> 1) & 0x7)),
        "request": bool(req & 0x1),
        "implicit": bool(req & 0x20),
        "flow_id": (req >> 7) & 0x7,
        "target_wake_time_us": twt,
        "wake_duration_us": dur * unit_us,
        "wake_interval_us": mant * (1 << exp),
    }


def find_twt_in_action(body: bytes) -> Optional[Dict]:
    """TWT element of a TWT Setup action frame body (category, action, dialog token, elements)."""
    if len(body) < 3 or body[0] not in TWT_ACTION_CATEGORIES or body[1] != TWT_SETUP_ACTION:
        return None
    off = 3
    while off + 2 <= len(body):
        eid, ln = body[off], body[off + 1]
        if eid == TWT_ELEMENT_ID:
            return parse_twt_element(body[off + 2: off + 2 + ln])
        off += 2 + ln
    return None


# --- encoders (used by the tests, and for crafting reference frames) ------------------------


def _mac_bytes(s: str) -> bytes:
    return bytes(int(x, 16) for x in s.split(":"))


def build_radiotap(tsft: Optional[int] = None, flags: int = 0, ampdu_ref: Optional[int] = None) -> bytes:
    present, fields = 0, b""
    off = 8
    if tsft is not None:
        present |= 1 << 0
        fields += struct.pack("<Q", tsft); off += 8
    present |= 1 << 1
    fields += bytes([flags]); off += 1
    if ampdu_ref is not None:
        present |= 1 << 20
        pad = (-off) % 4
        fields += b"\0" * pad + struct.pack("<IHBB", ampdu_ref, 0, 0, 0); off += pad + 8
    return struct.pack("<BBHI", 0, 0, 8 + len(fields), present) + fields


def build_mac(ftype: int, subtype: int, addr1: str, addr2: str, addr3: str, *, seq: int = 0,
              frag: int = 0, retry: bool = False, to_ds: bool = False, from_ds: bool = False,
              qos: Optional[int] = None, pv: int = 0, body: bytes = b"") -> bytes:
    flags = (1 if to_ds else 0) | (2 if from_ds else 0) | (0x08 if retry else 0)
    fc = pv | (ftype << 2) | (subtype << 4) | (flags << 8)
    h = struct.pack("<HH", fc, 0) + _mac_bytes(addr1) + _mac_bytes(addr2) + _mac_bytes(addr3)
    h += struct.pack("<H", (seq << 4) | frag)
    if qos is not None:
        h += struct.pack("<H", qos)
    return h + body


def qos_control(tid: int, queue_bytes: Optional[int] = None) -> int:
    """QoS Control for a non-AP STA; with queue_bytes, bit 4 set and Queue Size in 256-octet units."""
    q = 0 if queue_bytes is None else 0x10 | (min(254, -(-queue_bytes // QUEUE_UNIT_OCTETS)) << 8)
    return (tid & 0xF) | q


def build_twt_setup(dialog: int, *, interval_us: int, duration_us: int, twt_us: int = 0,
                    command: int = 4, flow_id: int = 0, request: bool = False, category: int = 22) -> bytes:
    """TWT Setup action body: category, S1G action 6, dialog token, TWT element (256 us units)."""
    exp = 0
    mant = interval_us
    while mant > 0xFFFF:
        mant >>= 1; exp += 1
    req = (1 if request else 0) | (command << 1) | 0x20 | (flow_id << 7) | (exp << 10)
    elem = bytes([0]) + struct.pack("<HQ", req, twt_us) + bytes([duration_us // 256]) + struct.pack("<HB", mant, 0)
    return bytes([category, TWT_SETUP_ACTION, dialog, TWT_ELEMENT_ID, len(elem)]) + elem


def write_pcap(path: str, records: List[bytes]) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, DLT_RADIOTAP))
        for i, r in enumerate(records):
            f.write(struct.pack("<IIII", i, 0, len(r), len(r)) + r)


# --- per-station counters -----------------------------------------------------------------


@dataclass
class StaCounters:
    rx_fragment_count: int = 0     # good MPDUs (input 4)
    fcs_error_count: int = 0       # bad-FCS MPDUs attributed to this STA (input 3)
    airtime_used_us: float = 0.0   # sum of PPDU durations (input 2)
    bsr_queue_ac_be: Optional[int] = None  # last reported BE queue bytes (input 1)
    last_rx_timestamp_us: int = 0  # TSFT of last good frame (input 5)
    qos_queue_frames: int = 0      # frames that carried a Queue Size at all
    retries: int = 0
    fragments_nonzero: int = 0     # MPDUs with fragment number > 0
    ppdus: int = 0                 # PPDUs timed for airtime

    def realistic(self, airtime_known: bool = True) -> Dict[str, Optional[float]]:
        return {
            "bsr_queue_ac_be": self.bsr_queue_ac_be,
            "airtime_used_us": round(self.airtime_used_us, 1) if airtime_known else None,
            "fcs_error_count": self.fcs_error_count,
            "rx_fragment_count": self.rx_fragment_count,
            "last_rx_timestamp_us": self.last_rx_timestamp_us,
        }


@dataclass
class FrameProbe:
    """Feed it records (live or from a file); read per-station counters at any time."""

    stations: Dict[str, str]  # MAC -> name
    airtime_model: Optional[Tuple[float, float]] = None  # us = a + b * octets per PPDU
    sta: Dict[str, StaCounters] = field(default_factory=dict)
    twt: Dict[str, Dict] = field(default_factory=dict)  # name -> last TWT Setup seen
    pv1_frames: int = 0
    unparsed: int = 0
    no_tsft: int = 0
    _open: Dict[str, Tuple[int, int]] = field(default_factory=dict)  # MAC -> (A-MPDU ref, octets)

    def __post_init__(self):
        self.stations = {m.lower(): n for m, n in self.stations.items()}
        for m in self.stations:
            self.sta.setdefault(m, StaCounters())

    def feed(self, d: bytes, orig_len: int) -> None:
        try:
            rt = parse_radiotap(d)
        except ValueError:
            self.unparsed += 1
            return
        body = d[rt.length:]
        mac = parse_mac(body)
        if mac is None:
            self.unparsed += 1
            return
        if mac.pv != 0:
            self.pv1_frames += 1
            return
        if mac.ftype == 0 and mac.subtype in (13, 14) and not rt.flags & RT_FLAG_BAD_FCS:
            twt = find_twt_in_action(body[24:])
            if twt is not None:
                addr1 = _mac_str(body[4:10]) if len(body) >= 10 else ""
                peer, direction = (addr1, "from_ap") if addr1 in self.stations else (mac.addr2, "from_sta")
                if peer in self.stations:
                    self.twt[self.stations[peer]] = dict(twt, direction=direction, tsft=rt.tsft)
        c = self.sta.get(mac.addr2 or "")
        if c is None:
            return  # not from a station of interest (the AP, beacons, other BSS)
        if rt.flags & RT_FLAG_BAD_FCS:
            c.fcs_error_count += 1
            return
        if mac.ftype == 2:  # data frames: the MPDUs ns-3 counts
            c.rx_fragment_count += 1
            if mac.retry:
                c.retries += 1
            if mac.frag:
                c.fragments_nonzero += 1
            qs = queue_size_bytes(mac.qos)
            if qs is not None:
                c.qos_queue_frames += 1
                tid, q = qs
                if tid in BE_TIDS:
                    c.bsr_queue_ac_be = q
        if rt.tsft is None:
            self.no_tsft += 1
        else:
            c.last_rx_timestamp_us = max(c.last_rx_timestamp_us, rt.tsft)
        # Airtime: group MPDUs into PPDUs. MPDUs of one A-MPDU share a reference number and are
        # timed as one PPDU when the reference changes; any other MPDU is its own PPDU.
        on_air = max(0, orig_len - rt.length - (4 if rt.flags & RT_FLAG_FCS_AT_END else 0))
        if rt.ampdu_ref is None:
            self._close_ampdu(mac.addr2)
            self._add_ppdu(c, on_air)
        else:
            ref, octets = self._open.get(mac.addr2, (None, 0))
            if ref != rt.ampdu_ref:
                self._close_ampdu(mac.addr2)
                ref, octets = rt.ampdu_ref, 0
            self._open[mac.addr2] = (ref, octets + on_air)

    def _add_ppdu(self, c: "StaCounters", octets: int) -> None:
        c.ppdus += 1
        if self.airtime_model is not None:
            a, b = self.airtime_model
            c.airtime_used_us += a + b * octets

    def _close_ampdu(self, mac: str) -> None:
        ref, octets = self._open.pop(mac, (None, 0))
        if ref is not None:
            self._add_ppdu(self.sta[mac], octets)

    def flush(self) -> None:
        """Time any A-MPDU still open (call before reading counters at an epoch boundary)."""
        for m in list(self._open):
            self._close_ampdu(m)

    def snapshot(self) -> Dict:
        self.flush()
        timed = self.airtime_model is not None
        return {
            "airtime_model_us": list(self.airtime_model) if timed else None,
            "stations": {self.stations[m]: {"mac": m, **c.realistic(timed), "ppdus": c.ppdus, "qos_queue_frames": c.qos_queue_frames,
                                             "retries": c.retries, "fragments_nonzero": c.fragments_nonzero}
                         for m, c in self.sta.items()},
            "twt_setup": self.twt,
            "pv1_frames": self.pv1_frames,
            "unparsed": self.unparsed,
            "no_tsft": self.no_tsft,
        }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pcap")
    p.add_argument("--sta", action="append", required=True, help="name=MAC, one per station")
    p.add_argument("--airtime-model", default=None,
                   help="a,b: PPDU air time in us = a + b * on-air octets (from sniff_sp_check.py)")
    p.add_argument("--json", default=None)
    a = p.parse_args(argv)
    stations = {}
    for s in a.sta:
        name, mac = s.split("=", 1)
        stations[mac.strip().lower()] = name.strip()
    model = tuple(float(x) for x in a.airtime_model.split(",")) if a.airtime_model else None
    probe = FrameProbe(stations=stations, airtime_model=model)
    with open(a.pcap, "rb") as fh:
        for d, orig in read_pcap(fh):
            probe.feed(d, orig)
    snap = probe.snapshot()
    out = json.dumps(snap, indent=2)
    if a.json:
        open(a.json, "w").write(out + "\n")
    print(out)
    if not snap["twt_setup"]:
        print("\nNOTE: no TWT Setup frames in this capture (they appear only when a schedule changes).", file=sys.stderr)
    no_q = [n for n, s in snap["stations"].items() if s["qos_queue_frames"] == 0]
    if no_q:
        print(f"\nNOTE: no Queue Size field from {', '.join(no_q)}: their firmware does not report it "
              "in QoS Control, so bsr_queue_ac_be is unknown for them.", file=sys.stderr)
    if snap["pv1_frames"]:
        print(f"NOTE: {snap['pv1_frames']} PV1 (short-header) frames were counted but not decoded.", file=sys.stderr)


if __name__ == "__main__":
    main()
