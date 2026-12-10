# sta_probe: the agent's inputs, measured inside the AP

A patch to the AP's Morse driver (`901-sta-probe.patch`) that counts, for every station, what the AP's radio actually receives from it, and a reader on the bench host (`../ap_probe.py`) that turns those counts into the TWT agent's inputs every 25 s epoch.

It applies on top of Ahmed's `900-twt-ap-update.patch`, in the same place, and builds the same way.
Nothing existing changes behaviour: the probe is off by default, and costs one branch per received frame while off.

## What it measures

The hook sits at the top of `morse_mac_skb_recv()`, next to Ahmed's RX timestamp log and before any exit, so it sees every frame the chip hands the host, with that frame's RX status.

| Agent input | ns-3 definition | Measured at the AP from |
|---|---|---|
| 1 `bsr_queue_ac_be` | last queue size the station reported, TID 0/3 | QoS Control bit 4 in the station's frames |
| 2 `airtime_used_us` | sum of the station's PPDU durations | each PPDU's S1G duration, from the RX rate code (preamble, bandwidth, MCS, streams, guard interval) |
| 3 `fcs_error_count` | MPDUs from the station the AP failed to receive | frames the chip delivers flagged `MORSE_RX_STATUS_FLAGS_ERROR` |
| 4 `rx_fragment_count` | MPDUs the AP received from the station | frames delivered without that flag |
| 5 `last_rx_timestamp_us` | time of the station's last received frame | `rx_timestamp_us` of that frame, on the chip's microsecond counter |

The driver also counts frames by kind, retries, PPDUs and their MPDUs, distinct MSDUs, and sequence numbers that never arrived. Those counts show how far each input can be trusted.

Subframes of one A-MPDU share a timestamp, so frames from one station with the same `rx_timestamp_us` and the A-MPDU flag are timed as one PPDU. Each subframe adds a 4-byte delimiter, plus padding after every subframe but the last.

Two limits come from the stations and the chip, not from the probe:
- **Input 1:** the station firmware never sets the queue-size bit (0 of about 6,400 frames on the bench), so input 1 has no source anywhere until that changes.
- **Input 3:** if the chip drops corrupted frames before the host sees them, the error count stays 0. The probe reports that case rather than hiding it.

## Files

| File | What it is |
|---|---|
| `901-sta-probe.patch` | the driver patch: `sta_probe.h` (new), and additions to `mac.c`, `mac.h`, `debug.c` |
| `sta_probe.h` | the probe's arithmetic, identical to the copy inside the patch; pure C, no kernel API |
| `sta_probe_harness.c` | compiles `sta_probe.h` in userspace and prints exactly what the AP's debugfs file prints |
| `deploy.sh` | installs the new driver on the AP and reboots it, after saving the AP's own driver; `rollback` puts that back |
| `../ap_probe.py` | reads the AP's `sta_probe` file over ssh each epoch and prints the inputs (stdlib only) |
| `../../tests/test_ap_probe.py` | checks the C arithmetic against the Python sniffer probe, and the reader end to end |
| `../../tests/test_ap_deploy.py` | runs `deploy.sh` against a stand-in AP: install, rollback, a driver that won't load, and every refusal |

## How it was checked

- **Same source as the AP:** the base tree is `morse_driver` tag 1.15.3 with the `mm_rate_control` submodule at `cf45ca75`, Morse's feed patches (morse-feed `bc0f26e4`, the pin in Morse's OpenWrt 2.8.5), and `900-twt-ap-update.patch`. `scripts/src_hash.sh` on that tree gives `9b8ffb8ca4e4`, the build the AP reports. `901-sta-probe.patch` applies to it cleanly.
- **Compiles:** the patched `mac.c` and `debug.c` compile against Linux 6.8 headers with the driver's own flags, with no diagnostics in the probe code. The probe glue also builds as a standalone module under `-Wall -Werror`. The AP itself runs OpenWrt's 5.15-based kernel with backports, so the OpenWrt build below is the definitive compile.
- **Arithmetic:** `sta_probe.h` is compiled into the harness and compared with `frame_probe.py`:
  - airtime for every S1G preamble, bandwidth, MCS and guard interval;
  - A-MPDU and S-MPDU lengths, and errored frames;
  - sequence numbers, queue size, and beacons, NDP and PV1 frames;
  - what happens when the table is full.

## Build (needs an x86-64 Linux machine)

With 901 added, the driver's source hash, and therefore its build ID, becomes **`f4c2883315aa`**.

**Full image.** On the hardware repo's `publish` branch, `scripts/build_ekh01_image.sh` copies only `900-twt-ap-update.patch` into the driver's patch folder. Add 901 beside it after step 3, then let the script run. Its step 5 prints `driver source hash: f4c2883315aa` instead of the expected `9b8ffb8ca4e4`.

```sh
cp 901-sta-probe.patch <build-dir>/feeds/morse/kernel/morse_driver/patches/
```

**Driver only,** in an existing 2.8.5 build tree:

```sh
cp 901-sta-probe.patch feeds/morse/kernel/morse_driver/patches/
make package/feeds/morse/morse_driver/{clean,compile}
find build_dir -path "*morse_driver*" -name morse.ko -path "*/.pkgdir/*"
```

## Deploy (Ahmed's call: it reloads the AP's driver)

Find the module the build made, on the build machine:

```sh
find ~/morse-openwrt-2.8.5-probe/openwrt/build_dir -path "*morse_driver*" -name morse.ko -path "*/.pkgdir/*"
```

Copy it to the bench host as `~/probe/morse.ko`, then run `deploy.sh` there:

```sh
~/probe/deploy.sh install ~/probe/morse.ko
```

It changes nothing on the AP until every check has passed:
- the file carries build id `f4c2883315aa`;
- it was built for the AP's kernel, with the same `vermagic` and dependencies as the AP's own driver;
- the AP runs `9b8ffb8ca4e4`, so nobody else changed it;
- there is room on the AP.

Then it:
1. saves the AP's own driver twice: as `/root/morse.ko.9b8ffb8ca4e4` on the AP, and in `~/probe/ap-driver-backup/` on the host;
2. sends the new one and checks its checksum on the AP before putting it in place;
3. reboots the AP and waits for it to go down and come back;
4. checks the AP reports `f4c2883315aa`.

Only `morse.ko` changes: the patch touches nothing in `dot11ah.ko`.

The probe starts switched off, and a reboot switches it off again. If the AP ever stops answering after `ap_probe.py --enable`, power-cycle it: it comes back with the probe off, and `deploy.sh rollback` puts the old driver back.

`deploy.sh rollback` puts the AP's own driver back the same way, and `deploy.sh status` says what the AP runs and where the saved copies are.

The reboot drops every station until it rejoins, and rejoining stations get whatever TWT slot is free. So the bench's own rules apply afterwards, from the hardware repo:

```sh
./scripts/demo.sh config 1
EXPECT_DRIVER=f4c2883315aa ./scripts/preflight.sh
```

## Use

On the bench host, from the hardware repo:

```sh
python3 ~/probe/ap_probe.py --roster config/stations.conf --enable --epochs 1
```

`--enable` switches the probe on, which also clears its table; without it the reader only reads. The raw file is at `/sys/kernel/debug/ieee80211/phy*/morse/sta_probe`. It holds one line per transmitter, cumulative since the probe was switched on. Reading it never resets anything.

The agent's inputs come from this file alone; the sniffer is not needed.
To check the AP's numbers once against the air, run `live_probe.py` on the sniffer at the same time:
- **Airtime** should agree closely, since both time PPDUs from the same rate codes.
- **Frame counts** should agree to within what the sniffer misses.
