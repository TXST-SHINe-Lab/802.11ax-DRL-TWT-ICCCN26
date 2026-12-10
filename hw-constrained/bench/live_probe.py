#!/usr/bin/env python3
"""live_probe.py - Stream 802.11 frames from the bench sniffer into frame_probe, epoch by epoch.

Runs on the bench host (cnc-rpi). It opens one ssh to the box that holds the monitor
interface, runs tcpdump there writing radiotap pcap to stdout, decodes every frame as it
arrives (frame_probe.FrameProbe) and, at the end of each epoch, prints a table to the terminal
(stderr) and one JSON line (stdout) with each station's cumulative counters: the agent's
inputs 1-5 as ns-3 defines them, plus any TWT Setup seen.

It changes nothing on the AP or the stations: tcpdump on a monitor interface transmits
nothing. Before capturing it sets the sniffer's S1G channel (the same command the bench's
run_sniff_check.sh runs every time), because mon0 silently reverts to 5 GHz and then captures
nothing. It never brings an interface down. The air-time model is fitted from the capture
itself, so the bench's own capture run (demo.sh capture) is not needed.

From the hardware repo's directory:

    python3 ~/probe/live_probe.py --roster config/stations.conf --epochs 1 --save /tmp/probe1.pcap

It also reads the AP's own `rx packets` per station (`iw dev wlan0 station dump`, read-only) at
the start and at every epoch, over one reused ssh connection, and prints them beside the
sniffer's MPDU count for the same window: the check that the sniffer hears what the AP
receives. --ap none turns that off.

Options: --epoch seconds per report (25), --epochs N (0 = until Ctrl-C), --airtime-model a,b to
use a known line for PPDUs without S1G PHY info, --sta name=MAC to add or replace stations.
"""

from __future__ import annotations

import argparse
import json
import os
import select
import shlex
import struct
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frame_probe as fp  # noqa: E402

CHANNEL_CMD = "morse_cli -i mon0 channel -c 908000 -o 8 -p 2 -n 3"


class Stream:
    """Buffered reads from a pipe with a deadline; tells a timeout from the end of the stream."""

    def __init__(self, f):
        self.fd = f.fileno()
        self.buf = b""
        self.eof = False

    def read(self, n: int, deadline: float):
        while len(self.buf) < n:
            if self.eof:
                return None
            left = deadline - time.time()
            if left <= 0:
                return None
            r, _, _ = select.select([self.fd], [], [], left)
            if not r:
                return None
            chunk = os.read(self.fd, 65536)
            if not chunk:
                self.eof = True
                return None
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out


def _tail(f, n: int = 8) -> str:
    f.seek(0)
    lines = f.read().decode(errors="replace").strip().splitlines()
    return "\n".join("    " + x for x in lines[-n:]) or "    (no error text)"


class ApReader:
    """The AP's per-station `rx packets` (`iw dev wlan0 station dump`, read-only), over one ssh
    connection opened before the capture, so each read takes tens of milliseconds instead of a
    new login: a read that is slow lets a station's whole TWT burst fall inside it."""

    def __init__(self, host: str, iface: str = "wlan0"):
        self.host, self.iface = host, iface
        self.ctl = os.path.join(tempfile.gettempdir(), f"live_probe_{os.getpid()}.ctl")
        self.base = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", f"ControlPath={self.ctl}"]

    def open(self) -> None:
        # -f -N -M: a background master with no command; it ends on close(), or by itself after
        # two idle minutes if this program dies. Its output goes nowhere, so nothing waits on it.
        try:
            subprocess.run(["ssh", "-f", "-N", "-M", *self.base, "-o", "ControlPersist=120", self.host],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=30)
        except subprocess.TimeoutExpired:
            pass  # reads still work, each over its own connection

    def run(self, cmd: str) -> Optional[str]:
        """Output of one command on the AP, or None if it failed or the AP can't be reached."""
        try:
            r = subprocess.run(["ssh", "-n", *self.base, "-o", "ControlMaster=no", self.host, cmd],
                               capture_output=True, timeout=30)
        except subprocess.TimeoutExpired:
            return None
        if r.returncode != 0:
            return None
        return r.stdout.decode(errors="replace")

    def read(self) -> Optional[Dict[str, int]]:
        out = self.run(f"iw dev {shlex.quote(self.iface)} station dump")
        return None if out is None else parse_station_dump(out)

    def close(self) -> None:
        try:
            subprocess.run(["ssh", *self.base, "-O", "exit", self.host], stdin=subprocess.DEVNULL,
                           capture_output=True, timeout=10)
        except subprocess.TimeoutExpired:
            pass


def parse_station_dump(text: str) -> Dict[str, int]:
    """MAC -> `rx packets` from `iw dev <if> station dump` output."""
    out: Dict[str, int] = {}
    mac = None
    for line in text.splitlines():
        t = line.split()
        if line.startswith("Station") and len(t) >= 2:
            mac = t[1].lower()
        elif mac and len(t) >= 3 and t[0] == "rx" and t[1] == "packets:":
            out[mac] = int(t[2])
    return out


def ap_verdict(ap: int, sniffer: int, per_burst: Optional[float]) -> str:
    """Both sides count distinct frames: the AP's counter drops duplicate copies, and the
    sniffer side counts distinct sequence numbers."""
    diff = sniffer - ap
    if abs(diff) <= max(3, round(0.02 * ap)):
        return "match"
    if per_burst and abs(diff) <= 1.5 * per_burst:
        return (f"off by about one burst (~{per_burst:.0f} frames): a burst that fell inside an "
                f"AP read, not a coverage gap")
    if diff > 0:
        return f"sniffer heard {diff} frames the AP never received, even after retries"
    return f"sniffer missed {-diff} frames the AP received (placement, or frames it heard corrupted)"


def ap_lines(snap: Dict) -> List[str]:
    ap = snap.get("ap")
    if not ap:
        return []
    if not ap["reachable"]:
        return [f"NOTE: could not read the AP's station dump on {ap['host']}: no AP cross-check this epoch."]
    lines = [f"AP check: {ap['host']} `rx packets` (distinct frames) vs the distinct frames the sniffer heard, "
             f"same {ap['window_s']} s window:"]
    for name in sorted(ap["stations"]):
        v, s = ap["stations"][name], snap["stations"][name]
        if v["ap"] is None:
            lines.append(f"  {name}: not associated at the AP")
        elif v["ap"] == 0:
            lines.append(f"  {name}: AP 0, sniffer {v['sniffer']}")
        else:
            lines.append(f"  {name}: AP {v['ap']}, sniffer {v['sniffer']} ({100 * v['sniffer'] / v['ap']:.0f}%) - "
                         + ap_verdict(v["ap"], v["sniffer"], s["frames_per_burst"]))
    return lines


def report(probe: fp.FrameProbe, epoch: int, seconds: float, final_notes: bool,
           ap: Optional[Dict] = None) -> None:
    snap = probe.snapshot()
    snap.update(epoch=epoch, seconds=round(seconds, 1), wall_time=round(time.time(), 3))
    if ap is not None:
        snap["ap"] = ap
    print(f"\n=== epoch {epoch} ===", file=sys.stderr)
    print(fp.summary(snap, seconds), file=sys.stderr)
    for line in ap_lines(snap):
        print(line, file=sys.stderr)
    if final_notes:
        for n in fp.notes(snap):
            print("NOTE: " + n, file=sys.stderr)
    print(json.dumps(snap), flush=True)
    sys.stderr.flush()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="mmsniff", help="box with the monitor interface (ssh name)")
    p.add_argument("--iface", default="morse0", help="radiotap capture interface on that box")
    p.add_argument("--no-set-channel", dest="set_channel", action="store_false",
                   help="do not set the sniffer's channel first")
    p.add_argument("--epoch", type=float, default=25.0, help="seconds per reported epoch")
    p.add_argument("--epochs", type=int, default=1, help="epochs to report, 0 = until Ctrl-C")
    p.add_argument("--roster", default=None, help="config/stations.conf of the hardware repo")
    p.add_argument("--sta", action="append", default=None, help="name=MAC (adds to / overrides the roster)")
    p.add_argument("--airtime-model", type=fp.parse_model_arg, default="auto",
                   help="auto (fit from this capture, default), none, or a,b: PPDU us = a + b * octets "
                        "(only for PPDUs without S1G PHY information)")
    p.add_argument("--ap", default="mmap", help="AP to cross-check rx packets on (ssh name), or none")
    p.add_argument("--snaplen", type=int, default=300)
    p.add_argument("--save", default=None, help="also write the raw pcap here")
    p.add_argument("--capture-cmd", default=None, help=argparse.SUPPRESS)  # tests: replay a file
    a = p.parse_args(argv)

    probe = fp.FrameProbe(stations=fp.stations_from_args(a.roster, a.sta), airtime_model=a.airtime_model)
    print(f"stations: {', '.join(f'{n}={m}' for m, n in sorted(probe.stations.items(), key=lambda x: x[1]))}",
          file=sys.stderr)
    use_ap = bool(a.ap) and a.ap.lower() != "none" and not a.capture_cmd
    ap = ApReader(a.ap) if use_ap else None

    if a.capture_cmd:
        cmd = ["sh", "-c", a.capture_cmd]
        where = "the capture command"
    else:
        if a.set_channel:
            r = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", a.host, CHANNEL_CMD],
                               capture_output=True, timeout=30)
            if r.returncode != 0:
                print(f"WARNING: setting the channel on {a.host} failed (rc {r.returncode}): "
                      f"{r.stderr.decode(errors='replace').strip()[:200]}", file=sys.stderr)
        cmd = ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=10", a.host,
               f"tcpdump -i {shlex.quote(a.iface)} -U -w - -s {int(a.snaplen)}"]
        where = f"{a.host}:{a.iface}"
    if ap is not None:
        ap.open()

    err = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=0)
    stream = Stream(proc.stdout)
    save = open(a.save, "wb") if a.save else None
    endian = ["<"]

    def pump(deadline: float) -> bool:
        """Feed records until the deadline (True) or the end of the stream (False)."""
        while True:
            ph = stream.read(16, deadline)
            if ph is None:
                return not stream.eof
            _s, _us, incl, orig = struct.unpack(endian[0] + "IIII", ph)
            d = stream.read(incl, time.time() + 5)
            if d is None:
                return False
            if save:
                save.write(ph + d)
            probe.feed(d, orig)

    def counts() -> Dict[str, int]:
        return {n: probe.sta[m].unique_msdus() for m, n in probe.stations.items()}

    base: Dict = {}

    def ap_view() -> Optional[Dict]:
        """Both counts over the same window: drain what has arrived, then read the AP at once."""
        if ap is None:
            return None
        if base.get("ap") is None:
            return {"host": a.ap, "reachable": False}
        pump(time.time() + 0.05)
        sn, now = counts(), ap.read()
        if now is None:
            return {"host": a.ap, "reachable": False}
        st = {}
        for mac, name in probe.stations.items():
            apd = now[mac] - base["ap"][mac] if (mac in now and mac in base["ap"]) else None
            st[name] = {"ap": apd, "sniffer": sn[name] - base["sn"][name]}
        return {"host": a.ap, "reachable": True, "window_s": round(time.time() - base["t"], 1), "stations": st}

    done, t0 = 0, time.time()
    try:
        gh = stream.read(24, time.time() + 20)
        if gh is None:
            raise SystemExit(f"no capture from {where} within 20 s. Its error output:\n{_tail(err)}\n"
                             f"Check: ssh {a.host} true   and   ssh {a.host} which tcpdump")
        (magic,) = struct.unpack("<I", gh[:4])
        endian[0] = "<" if magic in (0xA1B2C3D4, 0xA1B23C4D) else ">"
        if struct.unpack(endian[0] + "I", gh[20:24])[0] != fp.DLT_RADIOTAP:
            raise SystemExit("capture is not radiotap: use the radiotap interface (morse0 on the sniffer)")
        if save:
            save.write(gh)
        if ap is not None:
            pump(time.time() + 0.05)
            base.update(sn=counts(), ap=ap.read(), t=time.time())
            if base["ap"] is None:
                print(f"WARNING: could not read the station dump on {a.ap}; continuing without the AP check",
                      file=sys.stderr)
        print(f"capturing on {where}, {a.epoch:.0f} s per epoch ...", file=sys.stderr)
        t0 = time.time()
        t_end = t0 + a.epoch
        ended = False
        while a.epochs == 0 or done < a.epochs:
            if not pump(t_end):
                ended = True
                break
            done += 1
            report(probe, done, time.time() - t0, final_notes=(done == a.epochs), ap=ap_view())
            t_end += a.epoch
        if ended:
            print(f"\nthe capture stream from {where} ended after {time.time() - t0:.1f} s, "
                  f"before epoch {done + 1} finished. Its error output:\n{_tail(err)}", file=sys.stderr)
            report(probe, done + 1, time.time() - t0, final_notes=True, ap=ap_view())
    except KeyboardInterrupt:
        report(probe, done + 1, time.time() - t0, final_notes=True, ap=ap_view())
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        if ap is not None:
            ap.close()
        if save:
            save.close()
            print(f"raw capture saved: {a.save}", file=sys.stderr)


if __name__ == "__main__":
    main()
