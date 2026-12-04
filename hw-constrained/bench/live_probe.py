#!/usr/bin/env python3
"""live_probe.py - Stream 802.11 frames from a bench monitor interface into frame_probe.

Runs on the bench host (cnc-rpi). It opens one ssh to the box that holds the monitor
interface, runs tcpdump there writing radiotap pcap to stdout, decodes every frame as it
arrives (frame_probe.FrameProbe) and prints one JSON line per epoch with each station's
cumulative counters: the agent's inputs 1-5 as ns-3 defines them, plus any TWT Setup seen.

Only reads: tcpdump on a monitor interface transmits nothing. Before capturing it sets the
sniffer's S1G channel, because mon0 silently reverts to 5 GHz and then captures nothing
(ap-config/HARDWARE-WIRING.md). It never brings an interface down.

    python3 live_probe.py --host mmsniff --iface morse0 --epoch 25 --epochs 2 \\
        --sta sta1=28:d0:43:80:fe:25 --sta sta2=28:d0:43:80:f6:8c --airtime-model 160,1.25

Add --save run.pcap to keep the raw capture for frame_probe.py or sniff_sp_check.py.
"""

from __future__ import annotations

import argparse
import json
import os
import select
import struct
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frame_probe as fp  # noqa: E402

CHANNEL_CMD = "morse_cli -i mon0 channel -c 908000 -o 8 -p 2 -n 3"


def _readn(f, n: int, deadline: float):
    buf = b""
    while len(buf) < n:
        if time.time() > deadline:
            return None
        r, _, _ = select.select([f], [], [], max(0.0, deadline - time.time()))
        if not r:
            return None
        chunk = os.read(f.fileno(), n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="mmsniff", help="box with the monitor interface (ssh name)")
    p.add_argument("--iface", default="morse0", help="radiotap capture interface on that box")
    p.add_argument("--set-channel", action="store_true", default=True)
    p.add_argument("--no-set-channel", dest="set_channel", action="store_false")
    p.add_argument("--epoch", type=float, default=25.0, help="seconds per reported epoch")
    p.add_argument("--epochs", type=int, default=1, help="epochs to report, 0 = until Ctrl-C")
    p.add_argument("--sta", action="append", required=True, help="name=MAC")
    p.add_argument("--airtime-model", default=None, help="a,b: PPDU us = a + b * on-air octets")
    p.add_argument("--snaplen", type=int, default=300)
    p.add_argument("--save", default=None, help="also write the raw pcap here")
    a = p.parse_args(argv)

    stations = {}
    for s in a.sta:
        name, mac = s.split("=", 1)
        stations[mac.strip().lower()] = name.strip()
    model = tuple(float(x) for x in a.airtime_model.split(",")) if a.airtime_model else None
    probe = fp.FrameProbe(stations=stations, airtime_model=model)

    if a.set_channel:
        subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", a.host, CHANNEL_CMD],
                       capture_output=True, timeout=30)
    proc = subprocess.Popen(
        ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=10", a.host,
         f"tcpdump -i {a.iface} -U -w - -s {a.snaplen} 2>/dev/null"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    save = open(a.save, "wb") if a.save else None
    try:
        gh = _readn(proc.stdout, 24, time.time() + 20)
        if gh is None:
            raise SystemExit(f"no capture from {a.host}:{a.iface} (is the monitor interface up?)")
        (magic,) = struct.unpack("<I", gh[:4])
        e = "<" if magic in (0xA1B2C3D4, 0xA1B23C4D) else ">"
        if struct.unpack(e + "I", gh[20:24])[0] != fp.DLT_RADIOTAP:
            raise SystemExit("capture is not radiotap: use the radiotap interface (morse0 on the sniffer)")
        if save:
            save.write(gh)
        done, t_end = 0, time.time() + a.epoch
        while a.epochs == 0 or done < a.epochs:
            ph = _readn(proc.stdout, 16, t_end)
            if ph is not None:
                _s, _us, incl, orig = struct.unpack(e + "IIII", ph)
                d = _readn(proc.stdout, incl, time.time() + 5)
                if d is None:
                    break
                if save:
                    save.write(ph + d)
                probe.feed(d, orig)
            if time.time() >= t_end:
                done += 1
                snap = probe.snapshot()
                snap.update(epoch=done, wall_time=round(time.time(), 3))
                print(json.dumps(snap), flush=True)
                t_end += a.epoch
    except KeyboardInterrupt:
        pass
    finally:
        proc.terminate()
        if save:
            save.close()


if __name__ == "__main__":
    main()
