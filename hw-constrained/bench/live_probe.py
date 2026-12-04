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

Options: --epoch seconds per report (25), --epochs N (0 = until Ctrl-C), --airtime-model a,b to
use a known line instead of fitting one, --sta name=MAC to add or replace stations.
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


def report(probe: fp.FrameProbe, epoch: int, seconds: float, final_notes: bool) -> None:
    snap = probe.snapshot()
    snap.update(epoch=epoch, seconds=round(seconds, 1), wall_time=round(time.time(), 3))
    print(f"\n=== epoch {epoch} ===", file=sys.stderr)
    print(fp.summary(snap, seconds), file=sys.stderr)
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
                   help="auto (fit from this capture, default), none, or a,b: PPDU us = a + b * octets")
    p.add_argument("--snaplen", type=int, default=300)
    p.add_argument("--save", default=None, help="also write the raw pcap here")
    p.add_argument("--capture-cmd", default=None, help=argparse.SUPPRESS)  # tests: replay a file
    a = p.parse_args(argv)

    probe = fp.FrameProbe(stations=fp.stations_from_args(a.roster, a.sta), airtime_model=a.airtime_model)
    print(f"stations: {', '.join(f'{n}={m}' for m, n in sorted(probe.stations.items(), key=lambda x: x[1]))}",
          file=sys.stderr)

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

    err = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=0)
    stream = Stream(proc.stdout)
    save = open(a.save, "wb") if a.save else None
    done, t0 = 0, time.time()
    try:
        gh = stream.read(24, time.time() + 20)
        if gh is None:
            raise SystemExit(f"no capture from {where} within 20 s. Its error output:\n{_tail(err)}\n"
                             f"Check: ssh {a.host} true   and   ssh {a.host} which tcpdump")
        (magic,) = struct.unpack("<I", gh[:4])
        e = "<" if magic in (0xA1B2C3D4, 0xA1B23C4D) else ">"
        if struct.unpack(e + "I", gh[20:24])[0] != fp.DLT_RADIOTAP:
            raise SystemExit("capture is not radiotap: use the radiotap interface (morse0 on the sniffer)")
        if save:
            save.write(gh)
        print(f"capturing on {where}, {a.epoch:.0f} s per epoch ...", file=sys.stderr)
        t0 = time.time()
        t_end = t0 + a.epoch
        ended = False
        while a.epochs == 0 or done < a.epochs:
            ph = stream.read(16, t_end)
            if ph is not None:
                _s, _us, incl, orig = struct.unpack(e + "IIII", ph)
                d = stream.read(incl, time.time() + 5)
                if d is None:
                    ended = True
                    break
                if save:
                    save.write(ph + d)
                probe.feed(d, orig)
            elif stream.eof:
                ended = True
                break
            if time.time() >= t_end:
                done += 1
                report(probe, done, time.time() - t0, final_notes=(done == a.epochs))
                t_end += a.epoch
        if ended:
            print(f"\nthe capture stream from {where} ended after {time.time() - t0:.1f} s, "
                  f"before epoch {done + 1} finished. Its error output:\n{_tail(err)}", file=sys.stderr)
            report(probe, done + 1, time.time() - t0, final_notes=True)
    except KeyboardInterrupt:
        report(probe, done + 1, time.time() - t0, final_notes=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        if save:
            save.close()
            print(f"raw capture saved: {a.save}", file=sys.stderr)


if __name__ == "__main__":
    main()
