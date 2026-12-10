#!/usr/bin/env python3
"""frame_probe.py - Recover the agent's frame-level inputs from captured 802.11 frames.

On the bench the AP's `iw station dump` has no queue size, its tx/rx duration reads 0 us, and it
keeps no per-station FCS-error or per-MPDU count. ns-3 derived these inputs from the frames the
AP received (twt-trace-callbacks.cc), so the same definitions can be recovered by decoding the
same frames, captured as radiotap (DLT 127) on a monitor interface:

  input                 ns-3 definition (twt-trace-callbacks.cc)          decoded here from
  --------------------  ------------------------------------------------  ---------------------------------
  bsr_queue_ac_be       last Queue Size the STA reported for TID 0 or 3   QoS Control, bit 4 = 1:
                        (bytes)                                            bits 8-15 x 256 octets
  airtime_used_us       sum of CalculateTxDuration over every PSDU the    the STA's PPDUs (see below), each
                        STA's PHY sent (PhyTxPsduBegin)                    timed as a + b x on-air octets
  fcs_error_count       failed MPDUs attributed by address 2              radiotap Flags "bad FCS" (0x40),
                                                                           address 2 = the STA
  rx_fragment_count     MPDUs received successfully                       good data MPDUs whose address 2
                                                                           is the STA, A-MPDU subframes too
  last_rx_timestamp_us  time of the STA's last received frame             radiotap TSFT of its last good
                                                                           frame (the sniffer's clock)

Everything is cumulative from the start of the capture, like the ns-3 counters, so the
observation's deltas work unchanged. tsft_first_us / tsft_last_us give the capture's own clock
so a runner can turn last_rx_timestamp_us into elapsed time.

PPDUs. The bench sniffer stamps one TSFT per PPDU, so every subframe of an A-MPDU carries the
same TSFT (scripts/sniff_sp_check.py, AUDIT F16 in the hardware repo). Frames from one station
with the same TSFT are therefore one PPDU; an A-MPDU status field, when present, is used instead.
On-air octets are the frame's original length minus the radiotap header, as sniff_sp_check.py
counts them, so a model it printed can be passed in unchanged.

Air time. A sniffer sees no TXVECTOR duration, so each PPDU is timed with a straight line
us = a + b x octets, fitted from the capture itself by the method of sniff_sp_check.py: the
minimum gap after a bulk PPDU in each 2000-octet size class is that PPDU's air time plus the
least possible overhead, and a line is fitted through those minima. The line therefore errs
high by one minimum inter-PPDU gap; ns-3's figure is the bare PPDU duration. The fitted line is
frozen once found so the cumulative counter never goes backwards.

Limits, stated so nobody mistakes them for measurements:
  * Queue size exists only if the station's firmware sets QoS Control bit 4. If it never does,
    `qos_queue_frames` stays 0 and bsr_queue_ac_be is reported as unknown (None), not 0.
  * Bad-FCS frames are delivered only by a monitor interface with the `fcsfail` flag, and the
    header of a corrupted frame can itself be corrupt: attribution by address 2 is the same
    best effort ns-3 makes. `bad_fcs_total` says whether the sniffer passes any at all.
  * Frames without address 2 (ACK, CTS, S1G NDP frames) cannot be attributed to a station, so
    their air time is missing; on this bench's uplink-heavy traffic they are a small share.
  * 802.11ah PV1 (short-header) frames are counted, not decoded: `pv1_frames` says whether
    the stations use them at all.

usage:
    frame_probe.py capture.pcap --roster config/stations.conf [--airtime-model auto|none|a,b]
    frame_probe.py capture.pcap --sta sta1=28:d0:43:80:fb:5d --sta sta2=... [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
from collections import Counter, deque
from dataclasses import dataclass, field
from fractions import Fraction
from statistics import median
from typing import BinaryIO, Deque, Dict, Iterator, List, Optional, Set, Tuple, Union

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
RT_FIELD_NAMES = {
    0: "TSFT", 1: "Flags", 2: "Rate", 3: "Channel", 4: "FHSS", 5: "dBm signal", 6: "dBm noise",
    7: "Lock quality", 8: "TX attenuation", 9: "dB TX attenuation", 10: "dBm TX power",
    11: "Antenna", 12: "dB signal", 13: "dB noise", 14: "RX flags", 15: "TX flags",
    16: "RTS retries", 17: "Data retries", 18: "XChannel", 19: "MCS", 20: "A-MPDU status",
    21: "VHT", 22: "Timestamp", 23: "HE", 24: "HE-MU", 25: "HE-MU-other-user",
    26: "0-length PSDU", 27: "L-SIG", 28: "TLV",
}
RT_FLAG_FCS_AT_END = 0x10
AMPDU_LAST_KNOWN = 0x0004
AMPDU_IS_LAST = 0x0008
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
    ampdu_flags: Optional[int] = None   # 0x0004 last subframe known, 0x0008 this is the last
    present: Tuple[int, ...] = ()     # every present-bitmap word, for diagnostics
    tlv_types: Tuple[int, ...] = ()   # radiotap TLV types (bit 28); 32 is S1G
    zero_length_psdu: Optional[int] = None  # field 26: 2 = S1G NDP (no MAC frame follows)
    s1g: Optional["S1GPhy"] = None    # TXVECTOR of the PPDU, from the S1G TLV


@dataclass(frozen=True)
class S1GPhy:
    """What the sniffer's S1G TLV (radiotap TLV type 32: u16 known, data1, data2) says of a PPDU."""
    fmt: int          # 0 S1G_1M, 1 S1G_SHORT, 2 S1G_LONG
    bw_mhz: int       # 1, 2, 4, 8, 16
    mcs: int          # 0-10
    nss: int = 1
    short_gi: bool = False

    def label(self) -> str:
        return f"{self.bw_mhz}M MCS{self.mcs}{'s' if self.short_gi else ''}"


S1G_TLV_TYPE = 32
S1G_KNOWN_FORMAT, S1G_KNOWN_GI, S1G_KNOWN_NSS, S1G_KNOWN_BW, S1G_KNOWN_MCS = 0x01, 0x04, 0x08, 0x10, 0x20
S1G_BW = {0: 1, 1: 2, 2: 4, 3: 8, 4: 16}


def parse_s1g_tlv(v: bytes) -> Optional[S1GPhy]:
    """data1: format 0x0003, GI 0x0020, NSS-1 0x00C0, bandwidth 0x0F00, MCS 0xF000.

    None unless format, bandwidth and MCS are all marked known: without them no duration follows.
    """
    if len(v) < 6:
        return None
    known, d1, _d2 = struct.unpack_from("<HHH", v, 0)
    need = S1G_KNOWN_FORMAT | S1G_KNOWN_BW | S1G_KNOWN_MCS
    bw = S1G_BW.get((d1 >> 8) & 0xF)
    if known & need != need or bw is None or (d1 & 3) > 2 or (d1 >> 12) > 10:
        return None
    return S1GPhy(fmt=d1 & 3, bw_mhz=bw, mcs=(d1 >> 12) & 0xF,
                  nss=((d1 >> 6) & 3) + 1 if known & S1G_KNOWN_NSS else 1,
                  short_gi=bool(known & S1G_KNOWN_GI and d1 & 0x20))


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
    rt = Radiotap(length=length, present=tuple(words))
    present = words[0]
    if words[0] & (1 << 29 | 1 << 30):
        # A namespace switch in the first word: fields after it cannot be located without
        # knowing every vendor field. Read only what precedes the switch.
        present &= (1 << 29) - 1
    complete = True
    for bit in range(28):
        if not present & (1 << bit):
            continue
        if bit not in RT_FIELDS:
            complete = False
            break  # unknown field: stop, keep what was read
        align, size = RT_FIELDS[bit]
        off = (off + align - 1) & ~(align - 1)
        if off + size > length:
            complete = False
            break
        if bit == 0:
            (rt.tsft,) = struct.unpack_from("<Q", d, off)
        elif bit == 1:
            rt.flags = d[off]
        elif bit == 20:
            rt.ampdu_ref, rt.ampdu_flags = struct.unpack_from("<IH", d, off)
        elif bit == 26:
            rt.zero_length_psdu = d[off]
        off += size
    if complete and present & (1 << 28) and len(words) == 1:
        # TLV list after the fixed fields: u16 type, u16 length, data padded to 4 octets.
        types = []
        off = (off + 3) & ~3
        while off + 4 <= length:
            t, ln = struct.unpack_from("<HH", d, off)
            types.append(t)
            if t == S1G_TLV_TYPE and off + 4 + ln <= length:
                rt.s1g = parse_s1g_tlv(d[off + 4: off + 4 + ln])
            off = (off + 4 + ln + 3) & ~3
        rt.tlv_types = tuple(types)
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
    protected: bool = False    # Protected Frame bit: the body is encrypted
    seq: Optional[int] = None  # sequence number (data and management frames)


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
    to_ds, from_ds, retry = flags & 0x1, flags & 0x2, bool(flags & 0x08)
    addr2 = _mac_str(m[10:16]) if len(m) >= 16 else None
    mac = Mac(pv=0, ftype=ftype, subtype=sub, retry=retry, addr2=addr2, protected=bool(flags & 0x40))
    if ftype in (0, 2) and len(m) >= 24:
        (seq,) = struct.unpack_from("<H", m, 22)
        mac.frag, mac.seq = seq & 0xF, seq >> 4
    if ftype == 2 and len(m) >= 24:  # data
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


def build_radiotap(tsft: Optional[int] = None, flags: int = 0, ampdu_ref: Optional[int] = None,
                   s1g: Optional[S1GPhy] = None, zero_length_psdu: Optional[int] = None,
                   ampdu_flags: int = 0) -> bytes:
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
        fields += b"\0" * pad + struct.pack("<IHBB", ampdu_ref, ampdu_flags, 0, 0); off += pad + 8
    if zero_length_psdu is not None:
        present |= 1 << 26
        fields += bytes([zero_length_psdu]); off += 1
    if s1g is not None:  # TLV list: type 32, length 6, known, data1, data2
        present |= 1 << 28
        pad = (-off) % 4
        bw = {v: k for k, v in S1G_BW.items()}[s1g.bw_mhz]
        d1 = s1g.fmt | (0x20 if s1g.short_gi else 0) | ((s1g.nss - 1) << 6) | (bw << 8) | (s1g.mcs << 12)
        known = S1G_KNOWN_FORMAT | S1G_KNOWN_GI | S1G_KNOWN_NSS | S1G_KNOWN_BW | S1G_KNOWN_MCS
        fields += b"\0" * pad + struct.pack("<HHHHH", S1G_TLV_TYPE, 6, known, d1, 0); off += pad + 10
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


# --- air-time model, fitted from the capture (scripts/sniff_sp_check.py's method) ----------

FIT_CLASS_OCTETS = 2000   # PPDU-size class width
FIT_MAX_GAP_US = 50_000   # longer gaps are not back-to-back transmissions
FIT_MIN_SAMPLES = 5       # gaps a size class needs before its minimum is trusted
FIT_MIN_CLASSES = 3       # size classes needed for a line
BURST_GAP_US = 50_000     # a silence this long ends a station's burst (TWT service period) ...
MIN_BURST_US = 70_000     # ... once the burst is longer than the bench's longest service period
                          # (65.28 ms), so frames at both ends of one service period stay one burst

Model = Tuple[float, float]


def is_bulk(ftype: int, subtype: int) -> bool:
    """Data frames that carry payload: everything of type 2 except Null (4) and QoS Null (12)."""
    return ftype == 2 and subtype not in (4, 12)


def fit_airtime_model(gaps: Dict[int, Tuple[int, int]]) -> Optional[Model]:
    """Line through (size-class centre, minimum gap after a PPDU of that class); None if unfit.

    gaps maps size class -> (number of gaps seen, smallest gap in us).
    """
    pts = sorted((k * FIT_CLASS_OCTETS + FIT_CLASS_OCTETS // 2, mn)
                 for k, (n, mn) in gaps.items() if n >= FIT_MIN_SAMPLES)
    if len(pts) < FIT_MIN_CLASSES:
        return None
    n = len(pts)
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    if sxx <= 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in pts) / sxx
    if slope <= 0:
        return None  # more octets cannot take less time: the minima are not air time
    return my - slope * mx, slope


# --- exact S1G PPDU duration (IEEE 802.11-2020 clause 23; S1G is VHT clocked down 10x) -------

S1G_DATA_SUBCARRIERS = {1: 24, 2: 52, 4: 108, 8: 234, 16: 468}
S1G_MCS = {0: (1, Fraction(1, 2)), 1: (2, Fraction(1, 2)), 2: (2, Fraction(3, 4)), 3: (4, Fraction(1, 2)),
           4: (4, Fraction(3, 4)), 5: (6, Fraction(2, 3)), 6: (6, Fraction(3, 4)), 7: (6, Fraction(5, 6)),
           8: (8, Fraction(3, 4)), 9: (8, Fraction(5, 6)),
           10: (1, Fraction(1, 4))}  # MCS10: BPSK 1/2 sent twice (1 MHz only)
S1G_N_SERVICE = 8   # S1G SERVICE field: 7-bit scrambler seed + 1 reserved bit
S1G_N_TAIL = 6      # BCC, one encoder
S1G_T_SYM_US = {False: 40, True: 36}  # 32 us symbol + 8 us (long) or 4 us (short) guard interval
S1G_N_LTF = {1: 1, 2: 2, 3: 4, 4: 4}


def s1g_preamble_us(fmt: int, nss: int = 1) -> int:
    n_ltf = S1G_N_LTF.get(nss, 4)
    if fmt == 0:  # S1G_1M: STF 4 + LTF1 4 + SIG 6 symbols, then the extra LTFs
        return 160 + 160 + 240 + 40 * (n_ltf - 1)
    if fmt == 1:  # S1G_SHORT (>= 2 MHz): STF 2 + LTF1 2 + SIG 2 symbols
        return 80 + 80 + 80 + 40 * (n_ltf - 1)
    # S1G_LONG: STF 2 + LTF1 2 + SIG-A 2, then D-STF 1 + D-LTF x N_LTF + SIG-B 1
    return 80 + 80 + 80 + 40 + 40 * n_ltf + 40


def s1g_txtime_us(psdu_octets: int, phy: S1GPhy) -> int:
    """TXTIME = preamble + N_SYM x T_SYM, N_SYM = ceil((8 L + N_service + N_tail) / N_DBPS) (BCC, no STBC)."""
    nbpscs, rate = S1G_MCS[phy.mcs]
    ndbps = S1G_DATA_SUBCARRIERS[phy.bw_mhz] * nbpscs * rate * phy.nss
    nsym = math.ceil(Fraction(8 * psdu_octets + S1G_N_SERVICE + S1G_N_TAIL) / ndbps)
    return s1g_preamble_us(phy.fmt, phy.nss) + nsym * S1G_T_SYM_US[phy.short_gi]


def psdu_octets(mpdu_lengths: List[int]) -> int:
    """PSDU length: one MPDU as is; an A-MPDU adds a 4-octet delimiter per subframe and pads every
    subframe but the last to 4 octets. (A lone MPDU sent as an S-MPDU would be 4 octets longer.)"""
    if len(mpdu_lengths) == 1:
        return mpdu_lengths[0]
    total = 0
    for i, n in enumerate(mpdu_lengths):
        sub = 4 + n
        total += sub + ((-sub) % 4 if i < len(mpdu_lengths) - 1 else 0)
    return total


def parse_model_arg(s: Optional[str]) -> Union[None, str, Model]:
    """'auto' (fit from the capture), 'none', or 'a,b' in us and us/octet."""
    if s is None:
        return "auto"
    t = s.strip().lower()
    if t in ("auto", ""):
        return "auto"
    if t in ("none", "off"):
        return None
    parts = t.split(",")
    try:
        if len(parts) != 2:
            raise ValueError
        a, b = float(parts[0]), float(parts[1])
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--airtime-model takes auto, none, or two numbers a,b such as 160,1.25 (got {s!r})")
    if b <= 0:
        raise argparse.ArgumentTypeError("--airtime-model: the per-octet term b must be positive")
    return a, b


MAC_RE = re.compile(r"(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}")


def load_roster(path: str) -> Dict[str, str]:
    """MAC -> name from the hardware repo's config/stations.conf ('name mac tty serial ip')."""
    out: Dict[str, str] = {}
    with open(path) as fh:
        for line in fh:
            parts = line.split("#", 1)[0].split()
            if len(parts) >= 2 and MAC_RE.fullmatch(parts[1]):
                out[parts[1].lower()] = parts[0]
    if not out:
        raise SystemExit(f"no 'name MAC' lines in {path}")
    return out


def stations_from_args(roster: Optional[str], sta: Optional[List[str]]) -> Dict[str, str]:
    stations = load_roster(roster) if roster else {}
    for s in sta or []:
        if "=" not in s or not MAC_RE.fullmatch(s.split("=", 1)[1].strip()):
            raise SystemExit(f"--sta takes name=MAC, e.g. sta1=28:d0:43:80:fb:5d (got {s!r})")
        name, mac = s.split("=", 1)
        stations[mac.strip().lower()] = name.strip()
    if not stations:
        raise SystemExit("name the stations: --roster config/stations.conf, or --sta name=MAC ...")
    return stations


# --- per-station counters -----------------------------------------------------------------


SEQ_MOD = 4096


SEQ_COPY_WINDOW = 512  # how far behind the newest number a frame can still be a copy or late retry


@dataclass
class SeqTrack:
    """Sequence numbers of one station's data on one TID: distinct MSDUs heard, numbers skipped.

    A retransmission keeps its sequence number, so a number heard again is a copy, not a new
    MSDU. A number that jumps ahead by k leaves k - 1 numbers that never appeared on the air,
    unless one turns up later (a late retry), which then stops counting as skipped. "Heard
    before" is judged within SEQ_COPY_WINDOW numbers of the newest one, never by how many
    frames were heard: a station whose frames mostly never reach the air reuses its numbers
    (they wrap at 4096) before a fixed-size list of heard numbers would forget them.
    """
    last: Optional[int] = None
    unique: int = 0
    gaps: int = 0
    order: Deque[int] = field(default_factory=deque)
    seen: Set[int] = field(default_factory=set)

    def _behind(self, seq: int) -> int:
        return (self.last - seq) % SEQ_MOD

    def add(self, seq: int) -> None:
        if self.last is None:
            self.last, self.unique = seq, 1
        else:
            adv = (seq - self.last) % SEQ_MOD
            if adv == 0:
                return                        # a copy of the newest
            if adv < SEQ_MOD // 2:            # ahead: a new MSDU
                self.unique += 1
                self.gaps += adv - 1
                self.last = seq
            elif adv > SEQ_MOD - SEQ_COPY_WINDOW and seq not in self.seen:
                self.unique += 1              # late, never heard: no longer a gap
                if self.gaps:
                    self.gaps -= 1
            else:
                return                        # a copy, or too old to be anything but one
        self.order.append(seq)
        self.seen.add(seq)
        while self.order and self._behind(self.order[0]) >= SEQ_COPY_WINDOW:
            self.seen.discard(self.order.popleft())


@dataclass
class StaCounters:
    rx_fragment_count: int = 0     # good MPDUs of any type (input 4), as ns-3's MonitorSnifferRx counts
    fcs_error_count: int = 0       # bad-FCS MPDUs attributed to this STA (input 3)
    bsr_queue_ac_be: Optional[int] = None  # last reported BE queue bytes (input 1)
    last_rx_timestamp_us: int = 0  # TSFT of last good frame (input 5)
    ppdus: int = 0                 # closed PPDUs
    ppdu_octets: int = 0           # their MPDU octets (what the fitted line is applied to)
    airtime_exact_us: int = 0      # closed PPDUs timed from their S1G TXVECTOR
    ppdus_untimed: int = 0         # closed PPDUs without S1G PHY info (timed by the line, if any)
    untimed_octets: int = 0
    data_frames: int = 0           # good frames by kind: data with payload
    null_frames: int = 0           # Null / QoS Null
    mgmt_frames: int = 0
    ctrl_frames: int = 0
    qos_queue_frames: int = 0      # frames that carried a Queue Size at all
    retries: int = 0
    fragments_nonzero: int = 0     # MPDUs with fragment number > 0
    phy: Counter = field(default_factory=Counter)  # PPDUs per "8M MCS7s"-style label
    mpdus: int = 0                 # every MPDU from the station, good or bad FCS
    bursts: int = 0                # runs of frames separated by >= BURST_GAP_US of silence
    last_tsft: Optional[int] = None
    burst_starts: Deque[int] = field(default_factory=lambda: deque(maxlen=4096))
    seq: Dict[int, SeqTrack] = field(default_factory=dict)  # TID (16 = non-QoS) -> tracker

    def unique_msdus(self) -> int:
        return sum(t.unique for t in self.seq.values())

    def seq_gaps(self) -> int:
        return sum(t.gaps for t in self.seq.values())

    def burst_period_ms(self) -> Optional[float]:
        b = list(self.burst_starts)
        return round(median(y - x for x, y in zip(b, b[1:])) / 1000, 1) if len(b) >= 3 else None


@dataclass
class _Ppdu:
    key: Optional[Tuple]
    start: Optional[int]
    phy: Optional[S1GPhy]
    octets: int = 0
    bulk_octets: int = 0
    lengths: List[int] = field(default_factory=list)

    def exact_us(self) -> Optional[int]:
        return s1g_txtime_us(psdu_octets(self.lengths), self.phy) if self.phy else None


@dataclass
class FrameProbe:
    """Feed it records (live or from a file); read per-station counters at any time.

    Air time of a PPDU comes from its S1G TXVECTOR (the sniffer's S1G TLV) when present, which is
    exact. A PPDU without it is timed by airtime_model: (a, b) for a given line, "auto" to fit the
    line from the capture (frozen once found), or None to leave such PPDUs untimed (then the
    station's air time is reported unknown rather than short).
    """

    stations: Dict[str, str]  # MAC -> name
    airtime_model: Union[None, str, Model] = None
    sta: Dict[str, StaCounters] = field(default_factory=dict)
    twt: Dict[str, Dict] = field(default_factory=dict)  # name -> last TWT Setup seen
    records: int = 0
    beacons: int = 0
    ndp_frames: int = 0            # S1G NDP (no MAC header, no address): ACK, BA, PS-Poll, CTS
    protected_mgmt: int = 0        # encrypted management frames: their elements cannot be read
    bad_fcs_total: int = 0         # every bad-FCS frame, attributed or not
    bad_fcs_other: int = 0         # bad-FCS frames not attributable to a station
    other_frames: int = 0          # good frames from the AP, other BSSs, or without address 2
    pv1_frames: int = 0
    unparsed: int = 0
    no_tsft: int = 0
    tsft_first_us: Optional[int] = None
    tsft_last_us: Optional[int] = None
    rt_fields: set = field(default_factory=set)
    rt_tlv_types: set = field(default_factory=set)
    ampdu_frames: int = 0          # station frames carrying the A-MPDU status field
    ampdu_last_known: int = 0      # ... with "last subframe known" set
    ampdu_refs: set = field(default_factory=set)  # distinct reference numbers (capped)
    ampdu_flag_values: set = field(default_factory=set)
    _open: Dict[str, _Ppdu] = field(default_factory=dict)
    _last_bulk: Dict[str, Tuple[int, int]] = field(default_factory=dict)  # MAC -> (start, octets)
    _gaps: Dict[int, Tuple[int, int]] = field(default_factory=dict)       # class -> (n, min gap)
    _fitted: Optional[Model] = None

    def __post_init__(self):
        self.stations = {m.lower(): n for m, n in self.stations.items()}
        for m in self.stations:
            self.sta.setdefault(m, StaCounters())

    # -- feeding --

    def feed(self, d: bytes, orig_len: int) -> None:
        self.records += 1
        try:
            rt = parse_radiotap(d)
        except ValueError:
            self.unparsed += 1
            return
        for w, word in enumerate(rt.present):
            for bit in range(29):  # 29-31 switch namespace / extend the bitmap
                if word & (1 << bit):
                    self.rt_fields.add(32 * w + bit)
        self.rt_tlv_types.update(rt.tlv_types)
        if rt.tsft is None:
            self.no_tsft += 1
        else:
            self.tsft_first_us = rt.tsft if self.tsft_first_us is None else min(self.tsft_first_us, rt.tsft)
            self.tsft_last_us = rt.tsft if self.tsft_last_us is None else max(self.tsft_last_us, rt.tsft)
        bad = bool(rt.flags & RT_FLAG_BAD_FCS)
        if bad:
            self.bad_fcs_total += 1
        if rt.zero_length_psdu is not None:
            # No MAC frame follows (S1G NDP CMAC frames carry 8 octets of NDP content instead):
            # reading those octets as a header would invent frames.
            self.ndp_frames += 1
            if bad:
                self.bad_fcs_other += 1
            return
        body = d[rt.length:]
        mac = parse_mac(body)
        if mac is None:
            self.unparsed += 1
            return
        if mac.pv != 0:
            self.pv1_frames += 1
            return
        if (mac.ftype, mac.subtype) in ((3, 1), (0, 8)):  # S1G beacon (extension type), beacon
            if bad:
                self.bad_fcs_other += 1
            else:
                self.beacons += 1
            return
        if mac.ftype == 0 and mac.subtype in (13, 14) and not bad:  # Action / Action No Ack
            if mac.protected:
                self.protected_mgmt += 1
            else:
                twt = find_twt_in_action(body[24:])
                if twt is not None:
                    addr1 = _mac_str(body[4:10]) if len(body) >= 10 else ""
                    peer, direction = (addr1, "from_ap") if addr1 in self.stations else (mac.addr2, "from_sta")
                    if peer in self.stations:
                        name = self.stations[peer]
                        n = self.twt.get(name, {}).get("count", 0) + 1
                        self.twt[name] = dict(twt, direction=direction, tsft=rt.tsft, count=n)
        m = mac.addr2 or ""
        c = self.sta.get(m)
        if c is None:
            if bad:
                self.bad_fcs_other += 1
            else:
                self.other_frames += 1
            return
        c.mpdus += 1
        if rt.tsft is not None:
            if c.last_tsft is None or (rt.tsft - c.last_tsft >= BURST_GAP_US
                                       and rt.tsft - c.burst_starts[-1] >= MIN_BURST_US):
                c.bursts += 1
                c.burst_starts.append(rt.tsft)
            c.last_tsft = rt.tsft
        # The station transmitted this frame whether or not it arrived intact: its air time counts.
        self._add_to_ppdu(m, rt, mac, max(0, orig_len - rt.length))
        if bad:
            c.fcs_error_count += 1
            return
        c.rx_fragment_count += 1
        if mac.ftype == 2:
            if is_bulk(mac.ftype, mac.subtype):
                c.data_frames += 1
            else:
                c.null_frames += 1
            if mac.retry:
                c.retries += 1
            if mac.frag:
                c.fragments_nonzero += 1
            if is_bulk(mac.ftype, mac.subtype) and mac.seq is not None and not mac.frag:
                tid = (mac.qos & 0xF) if mac.qos is not None else 16
                c.seq.setdefault(tid, SeqTrack()).add(mac.seq)
            qs = queue_size_bytes(mac.qos)
            if qs is not None:
                c.qos_queue_frames += 1
                tid, q = qs
                if tid in BE_TIDS:
                    c.bsr_queue_ac_be = q
        elif mac.ftype == 0:
            c.mgmt_frames += 1
        elif mac.ftype == 1:
            c.ctrl_frames += 1
        if rt.tsft is not None:
            c.last_rx_timestamp_us = max(c.last_rx_timestamp_us, rt.tsft)

    def _add_to_ppdu(self, m: str, rt: Radiotap, mac: Mac, octets: int) -> None:
        # One PPDU = consecutive frames of one station sharing the A-MPDU reference AND the TSFT.
        # The sniffer stamps one TSFT per PPDU, and the 2.8.5 sniffer's A-MPDU status field is
        # constant (reference 1, flags 0x004c, i.e. "last subframe" on every subframe), so the
        # timestamp is what separates PPDUs; the "last" flag is used only without a timestamp.
        if rt.ampdu_ref is not None:
            self.ampdu_frames += 1
            if len(self.ampdu_refs) < 10_000:
                self.ampdu_refs.add(rt.ampdu_ref)
            self.ampdu_flag_values.add(rt.ampdu_flags or 0)
            if rt.ampdu_flags and rt.ampdu_flags & AMPDU_LAST_KNOWN:
                self.ampdu_last_known += 1
        key = (rt.ampdu_ref, rt.tsft) if (rt.ampdu_ref is not None or rt.tsft is not None) else None
        p = self._open.get(m)
        if p is not None and (key is None or p.key != key):
            self._close(m)
            p = None
        if p is None:
            p = self._open[m] = _Ppdu(key=key, start=rt.tsft, phy=rt.s1g)
        p.octets += octets
        p.lengths.append(octets)
        if is_bulk(mac.ftype, mac.subtype):
            p.bulk_octets += octets
        last = (rt.tsft is None and rt.ampdu_flags is not None and rt.ampdu_flags & AMPDU_LAST_KNOWN
                and rt.ampdu_flags & AMPDU_IS_LAST)
        if key is None or last:
            self._close(m)

    def _close(self, m: str) -> None:
        p = self._open.pop(m, None)
        if p is None:
            return
        c = self.sta[m]
        c.ppdus += 1
        c.ppdu_octets += p.octets
        if p.phy is not None:
            c.airtime_exact_us += p.exact_us()
            c.phy[p.phy.label()] += 1
        else:
            c.ppdus_untimed += 1
            c.untimed_octets += p.octets
        if p.bulk_octets and p.start is not None:
            prev = self._last_bulk.get(m)
            if prev is not None:
                g = p.start - prev[0]
                if 0 < g < FIT_MAX_GAP_US:
                    k = prev[1] // FIT_CLASS_OCTETS
                    n, mn = self._gaps.get(k, (0, g))
                    self._gaps[k] = (n + 1, min(mn, g))
            self._last_bulk[m] = (p.start, p.bulk_octets)

    def flush(self) -> None:
        """Close every open PPDU (end of a file). A live reader need not call it: snapshot()
        counts open PPDUs without closing them, so an epoch boundary never splits an A-MPDU."""
        for m in list(self._open):
            self._close(m)

    # -- reading --

    def model(self) -> Tuple[Optional[Model], str]:
        """The line used for PPDUs that carry no S1G PHY information."""
        if isinstance(self.airtime_model, tuple):
            return self.airtime_model, "given"
        if self.airtime_model != "auto":
            return None, "off"
        if self._fitted is None:
            self._fitted = fit_airtime_model(self._gaps)
        if self._fitted is None:
            usable = sum(1 for n, _ in self._gaps.values() if n >= FIT_MIN_SAMPLES)
            return None, (f"not fittable yet: back-to-back bulk PPDUs in {usable} of the "
                          f"{FIT_MIN_CLASSES} size classes needed")
        return self._fitted, "fitted from this capture"

    def _station_view(self, m: str, model: Optional[Model]) -> Dict:
        c, p = self.sta[m], self._open.get(m)
        ppdus, octets = c.ppdus, c.ppdu_octets
        exact, untimed, untimed_octets = c.airtime_exact_us, c.ppdus_untimed, c.untimed_octets
        phy = Counter(c.phy)
        if p is not None:  # counted without closing it
            ppdus, octets = ppdus + 1, octets + p.octets
            if p.phy is not None:
                exact += p.exact_us()
                phy[p.phy.label()] += 1
            else:
                untimed, untimed_octets = untimed + 1, untimed_octets + p.octets
        if untimed == 0:
            airtime = float(exact)
        elif model is not None:
            airtime = round(exact + model[0] * untimed + model[1] * untimed_octets, 1)
        else:
            airtime = None
        return {"airtime": airtime, "ppdus": ppdus, "octets": octets, "exact_ppdus": ppdus - untimed,
                "untimed": untimed, "phy": phy}

    def snapshot(self) -> Dict:
        model, source = self.model()
        stations, n_exact, n_untimed = {}, 0, 0
        for m, c in self.sta.items():
            v = self._station_view(m, model)
            n_exact += v["exact_ppdus"]
            n_untimed += v["untimed"]
            stations[self.stations[m]] = {
                "mac": m,
                # the agent's inputs 1-5
                "bsr_queue_ac_be": c.bsr_queue_ac_be,
                "airtime_used_us": v["airtime"],
                "fcs_error_count": c.fcs_error_count,
                "rx_fragment_count": c.rx_fragment_count,
                "last_rx_timestamp_us": c.last_rx_timestamp_us,
                # how they were obtained
                "ppdus": v["ppdus"], "ppdu_octets": v["octets"],
                "ppdus_timed_by_phy": v["exact_ppdus"], "ppdus_timed_by_line": v["untimed"],
                "phy": dict(v["phy"].most_common()),
                "data_frames": c.data_frames, "null_frames": c.null_frames,
                "mgmt_frames": c.mgmt_frames, "ctrl_frames": c.ctrl_frames,
                "qos_queue_frames": c.qos_queue_frames, "retries": c.retries,
                "fragments_nonzero": c.fragments_nonzero,
                "mpdus_per_ppdu": round(c.mpdus / v["ppdus"], 2) if v["ppdus"] else None,
                "bursts": c.bursts,
                "frames_per_burst": round(c.mpdus / c.bursts, 1) if c.bursts else None,
                "burst_period_ms": c.burst_period_ms(),
                "unique_msdus": c.unique_msdus(),
                "seq_never_heard": c.seq_gaps(),
            }
        if n_untimed == 0 and n_exact:
            method = "exact: each PPDU's S1G TXVECTOR from the radiotap S1G TLV"
        elif n_exact == 0 and n_untimed:
            method = (f"line a + b x octets ({source})" if model else
                      f"unknown: no S1G PHY information, and the line is {source}")
        elif n_exact and n_untimed:
            method = (f"S1G TXVECTOR for {n_exact} PPDUs; {n_untimed} without one "
                      + (f"timed by the line ({source})" if model else f"left untimed (line {source})"))
        else:
            method = "no station PPDUs yet"
        return {
            "airtime_method": method,
            "airtime_model_us": [round(model[0], 1), round(model[1], 5)] if model else None,
            "airtime_model_source": source,
            "stations": stations,
            "twt_setup": self.twt,
            "capture": {
                "records": self.records, "beacons": self.beacons, "ndp_frames": self.ndp_frames,
                "protected_mgmt": self.protected_mgmt,
                "bad_fcs_total": self.bad_fcs_total, "bad_fcs_other": self.bad_fcs_other,
                "other_frames": self.other_frames, "pv1_frames": self.pv1_frames,
                "unparsed": self.unparsed, "no_tsft": self.no_tsft,
                "tsft_first_us": self.tsft_first_us, "tsft_last_us": self.tsft_last_us,
                "radiotap_fields": [RT_FIELD_NAMES.get(b, f"bit {b}") for b in sorted(self.rt_fields)],
                "radiotap_tlv_types": sorted(self.rt_tlv_types),
                "ampdu_frames": self.ampdu_frames,
                "ampdu_refs_distinct": len(self.ampdu_refs),
                "ampdu_flag_values": [f"0x{f:04x}" for f in sorted(self.ampdu_flag_values)],
                "ampdu_last_known": self.ampdu_last_known,
            },
        }


# --- reporting ----------------------------------------------------------------------------


def summary(snap: Dict, seconds: Optional[float] = None) -> str:
    """Two tables a person can read: the agent's inputs, then how each station is sending."""
    cap = snap["capture"]
    span = f" in {seconds:.1f} s" if seconds else ""
    lines = [
        f"capture: {cap['records']} records{span} | beacons {cap['beacons']} | S1G NDP {cap['ndp_frames']}"
        f" | bad FCS {cap['bad_fcs_total']} ({cap['bad_fcs_other']} not from a station)"
        f" | encrypted mgmt {cap['protected_mgmt']} | PV1 {cap['pv1_frames']}",
        "radiotap fields: " + (", ".join(cap["radiotap_fields"]) or "none")
        + (f" | TLV types {cap['radiotap_tlv_types']}" if cap["radiotap_tlv_types"] else ""),
        f"air time: {snap['airtime_method']}",
        "",
        "agent inputs 1-5, as ns-3 defines them:",
    ]
    now = cap["tsft_last_us"]
    hdr = f"{'station':<9}{'1 BSR_BE':>10}{'2 airtime':>11}{'3 FCS err':>11}{'4 RX MPDUs':>12}{'5 last RX':>11}"
    lines += [hdr, f"{'':<9}{'bytes':>10}{'ms':>11}{'':>11}{'':>12}{'s ago':>11}", "-" * len(hdr)]
    for name in sorted(snap["stations"]):
        s = snap["stations"][name]
        bsr = "unknown" if s["bsr_queue_ac_be"] is None else str(s["bsr_queue_ac_be"])
        air = "unknown" if s["airtime_used_us"] is None else f"{s['airtime_used_us'] / 1000:.1f}"
        ago = (f"{(now - s['last_rx_timestamp_us']) / 1e6:.2f}"
               if now and s["last_rx_timestamp_us"] else "never")
        lines.append(f"{name:<9}{bsr:>10}{air:>11}{s['fcs_error_count']:>11}{s['rx_fragment_count']:>12}{ago:>11}")
    lines += ["", "how each station is sending:"]
    hdr2 = (f"{'station':<9}{'data':>6}{'null':>5}{'PPDUs':>7}{'MPDU/':>6}{'retry':>6}{'unique':>7}"
            f"{'never':>7}{'burst':>7}  main PHY")
    lines += [hdr2, f"{'':<9}{'':>6}{'':>5}{'':>7}{'PPDU':>6}{'':>6}{'MSDUs':>7}{'heard':>7}{'every':>7}",
              "-" * (len(hdr2) + 14)]
    for name in sorted(snap["stations"]):
        s = snap["stations"][name]
        per = "-" if s["mpdus_per_ppdu"] is None else f"{s['mpdus_per_ppdu']:.1f}"
        bp = "-" if s["burst_period_ms"] is None else f"{s['burst_period_ms']:.0f}ms"
        tot = sum(s["phy"].values())
        main = ", ".join(f"{k} {100 * v // tot}%" for k, v in list(s["phy"].items())[:2]) if tot else "-"
        lines.append(f"{name:<9}{s['data_frames']:>6}{s['null_frames']:>5}{s['ppdus']:>7}{per:>6}{s['retries']:>6}"
                     f"{s['unique_msdus']:>7}{s['seq_never_heard']:>7}{bp:>7}  {main}")
    for name, t in sorted(snap["twt_setup"].items()):
        lines.append(f"TWT Setup {t['direction']} {name}: {t['setup_command']}, interval {t['wake_interval_us']} us, "
                     f"duration {t['wake_duration_us']} us, flow {t['flow_id']} (seen {t['count']}x)")
    return "\n".join(lines)


def notes(snap: Dict) -> List[str]:
    """What the numbers can and cannot be trusted for, worst first."""
    cap, out = snap["capture"], []
    if cap["records"] == 0:
        return ["Captured nothing. Check that `ssh mmsniff true` works and that the sniffer is on the "
                "bench channel (mon0 reverts to 5 GHz on reload). No counter below means anything."]
    stas = snap["stations"]
    silent = [n for n, s in sorted(stas.items())
              if s["data_frames"] + s["null_frames"] + s["mgmt_frames"] + s["ctrl_frames"] + s["fcs_error_count"] == 0]
    heard = [n for n in sorted(stas) if n not in silent]
    if cap["beacons"] == 0 and not heard:
        out.append("No beacons and nothing from any station: the sniffer is probably not on the bench "
                   "channel. Treat every count as unverified.")
    elif cap["beacons"] == 0:
        out.append("No beacons in the capture although stations were heard (the AP beacons every 102.4 ms): "
                   "the capture may be filtered. Station counts are unaffected.")
    if silent:
        out.append(f"Nothing heard from {', '.join(silent)}. Check they are powered and associated "
                   "(./scripts/demo.sh status) before reading their zeros as data.")
    with_q = [n for n in heard if stas[n]["qos_queue_frames"] > 0]
    if heard and not with_q:
        out.append("No station filled the Queue Size field (QoS Control bit 4) in any QoS Data or QoS Null "
                   "frame: with this firmware input 1 (bsr_queue_ac_be) cannot come from the air.")
    elif with_q and len(with_q) < len(heard):
        out.append(f"Queue Size reported by {', '.join(with_q)} only.")
    if cap["bad_fcs_total"] == 0:
        out.append("No bad-FCS frames at all. Either the channel is clean or the sniffer drops them "
                   "(monitor flag fcsfail), so fcs_error_count = 0 is not yet proof of a clean channel.")
    if any(s["airtime_used_us"] is None for n, s in stas.items() if n in heard):
        out.append(f"Air time unknown for some stations: {snap['airtime_method']}.")
    if cap["ampdu_frames"] and cap["ampdu_refs_distinct"] == 1:
        out.append(f"The sniffer's A-MPDU field is constant (one reference, flags {', '.join(cap['ampdu_flag_values'])}), "
                   "so PPDUs are told apart by timestamp: subframes of one PPDU share its TSFT.")
    for n in heard:
        s = stas[n]
        used = s["unique_msdus"] + s["seq_never_heard"]
        if used and s["seq_never_heard"] > 0.2 * used:
            out.append(f"{n}: {s['seq_never_heard']} of the {used} sequence numbers it used never appeared on the "
                       f"air ({100 * s['seq_never_heard'] // used}%): packets it dropped before sending, or lost "
                       "after every retry. The AP check shows whether the AP got them.")
    if cap["ndp_frames"]:
        out.append(f"{cap['ndp_frames']} S1G NDP frames (NDP ACK / Block Ack / PS-Poll) carry no address, so "
                   "they are not in any station's air time or MPDU count.")
    if cap["protected_mgmt"]:
        out.append(f"{cap['protected_mgmt']} management frames were encrypted (protected management frames): "
                   "any TWT Setup among them cannot be read. On an open BSS they are in the clear.")
    if cap["pv1_frames"]:
        out.append(f"{cap['pv1_frames']} PV1 (short-header) frames were counted but not decoded.")
    if not snap["twt_setup"]:
        out.append("No TWT Setup frames decoded: they are sent only when a schedule is negotiated or "
                   "changed, so none is expected while the schedule is steady.")
    return out


FRAME_NAMES = {(2, 8): "QoS Data", (2, 12): "QoS Null", (2, 0): "Data", (2, 4): "Null",
               (0, 13): "Action", (0, 14): "ActionNoAck", (3, 1): "S1G Beacon", (0, 8): "Beacon"}


def dump_line(d: bytes, orig: int, stations: Dict[str, str], want: str, prev_tsft: Optional[int]):
    """One readable line per record for --dump, or None if the record is not the one wanted."""
    try:
        rt = parse_radiotap(d)
    except ValueError:
        return None
    if rt.zero_length_psdu is not None:
        who, what, mac = "-", "S1G NDP", None
    else:
        mac = parse_mac(d[rt.length:])
        if mac is None:
            return None
        who = stations.get(mac.addr2 or "", mac.addr2 or "-")
        what = FRAME_NAMES.get((mac.ftype, mac.subtype), f"type {mac.ftype}/{mac.subtype}")
        if mac.pv:
            what = "PV1"
    if want != "any" and who != want:
        return None
    dt = "" if prev_tsft is None or rt.tsft is None else f"{rt.tsft - prev_tsft:+d}"
    amp = "-" if rt.ampdu_ref is None else f"{rt.ampdu_ref}/0x{rt.ampdu_flags or 0:04x}"
    seq = "-" if mac is None or mac.seq is None else str(mac.seq)
    retry = "R" if mac is not None and mac.retry else ""
    bad = "BADFCS" if rt.flags & RT_FLAG_BAD_FCS else ""
    phy = rt.s1g.label() if rt.s1g else "-"
    line = (f"{'-' if rt.tsft is None else rt.tsft:>14} {dt:>9} {who:<8} {what:<11} {orig - rt.length:>5} "
            f"{seq:>5}{retry:<2} {amp:>13} {phy:<11} {bad}")
    return line, rt.tsft


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pcap")
    p.add_argument("--roster", default=None, help="config/stations.conf of the hardware repo")
    p.add_argument("--sta", action="append", default=None, help="name=MAC, one per station")
    p.add_argument("--airtime-model", type=parse_model_arg, default="auto",
                   help="auto (fit from the capture, default), none, or a,b: PPDU us = a + b * octets "
                        "(only for PPDUs without S1G PHY information)")
    p.add_argument("--dump", default=None, metavar="STATION:N",
                   help="also print the first N records from STATION (a roster name, or 'any')")
    p.add_argument("--json", default=None)
    a = p.parse_args(argv)
    stations = stations_from_args(a.roster, a.sta)
    want, left = None, 0
    if a.dump:
        want, _, n = a.dump.partition(":")
        left = int(n) if n.isdigit() else 40
    probe = FrameProbe(stations=stations, airtime_model=a.airtime_model)
    dumped: List[str] = []
    prev = None
    with open(a.pcap, "rb") as fh:
        for d, orig in read_pcap(fh):
            probe.feed(d, orig)
            if left:
                got = dump_line(d, orig, probe.stations, want, prev)
                if got:
                    dumped.append(got[0])
                    prev = got[1] if got[1] is not None else prev
                    left -= 1
    probe.flush()
    snap = probe.snapshot()
    if a.json:
        with open(a.json, "w") as f:
            f.write(json.dumps(snap, indent=2) + "\n")
    print(summary(snap))
    for n in notes(snap):
        print("NOTE: " + n)
    if a.dump:
        print(f"\nfirst {len(dumped)} records from {want}:")
        print(f"{'TSFT us':>14} {'dt us':>9} {'from':<8} {'frame':<11} {'octets':>5} {'seq':>5}   "
              f"{'A-MPDU ref/flags':>13} {'PHY':<11}")
        print("\n".join(dumped) if dumped else "  (none)")


if __name__ == "__main__":
    main()
