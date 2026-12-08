# bench: the agent's inputs on the HaLow bench, and the agent itself

These tools run on the bench host (cnc-rpi), with the Python standard library alone. The one exception is `export_agent.py`, which runs where the agent was trained.

| File | What it does |
|---|---|
| `ap-probe/` | The AP driver patch (`901-sta-probe.patch`) that counts the agent's inputs inside the AP, and `deploy.sh`, which installs it and can roll it back. See its README. |
| `ap_probe.py` | Reads the AP's probe once per epoch and prints the agent's inputs 1–5 for each station. It reads the probe, mac80211's station dump and the TWT agreements in one ssh command, so all three describe the same moment. |
| `export_agent.py` | On the training machine: packs a trained agent (LSTM-PPO-HW or MLP-PPO-HW) into one `agent.json`. That file holds its layers, its observation scaling, the action tables, the episode timeline and reference steps. |
| `agent_runner.py` | On the bench host: runs the agent. Each epoch it builds the observation from the AP's probe, runs the agent and prints the schedule it picks. By default it is a **dry run** that sends nothing to the AP. `--live` applies the agent's schedules, which needs Ahmed's OK. |
| `score_runs.py` | On the bench host: scores the runner's logs, one episode each. It reports packets delivered, an energy estimate from ns-3's own radio current model, and energy per packet, grouped by what ran (the agent, a fixed schedule, or cfg1). |
| `run_block.sh` | On the bench host: episodes of the agent, the best fixed schedule and cfg1, taking turns, so all of them meet the same bench conditions. It can add the agent on the training average for its queue-size input, for an A/B on that input. Needs Ahmed's OK. |
| `frame_probe.py`, `live_probe.py` | The same inputs decoded from the sniffer's capture. The agent no longer reads them; they remain a way to check the AP's numbers against the air. |

## The agent on the bench (dry run)

1. **On the training machine**, in the training venv, from the repository:
   ```sh
   python3 hw-constrained/bench/export_agent.py --out ~/agent.json
   ```
   Without `--run`, it exports the run `analyze.py` named as the policy for the bench. `--run <dir>` picks another run.
   - Before it writes the file, the exporter checks that its own forward pass gives the same action as SB3's `predict()` at every reference step.
2. **Copy `agent.json` to the bench host**, then check it there:
   ```sh
   python3 ~/probe/agent_runner.py --agent ~/probe/agent.json --check-only
   ```
   The runner replays the reference steps in pure Python. It stops unless every one gives the trained policy's action.
3. **Run it**, from the hardware repo:
   ```sh
   python3 ~/probe/agent_runner.py --agent ~/probe/agent.json --roster config/stations.conf
   ```
   It follows the training episode: 2 warmup epochs, then 20 decisions, 24.99 s apart (about 9 minutes).
   - The probe must be on. `--enable` switches it on.
   - `--epochs N` makes fewer decisions.
   - Every decision goes to a JSON-lines log beside `agent.json`: inputs, scaled inputs, logits, the action and the schedule it maps to.

### What the agent sees

Everything is measured at the AP, in ns-3's units, as `ap_observation.APObservationBuilder` built it in training. A test feeds both builders the same counters and checks that both give the same 13 numbers.

| Input | On the bench |
|---|---|
| 1 queue size | The Queue Size the station last reported in a QoS Data frame: its buffered traffic, in 256-byte units, as ns-3's stations reported it. Only station firmware built with `BSR=1` fills it (see [Queue size from the stations](#queue-size-from-the-stations-input-1)). **Stand-in** for a station that reports none, as on the fleet's v4 image: the training average, so the network gets exactly 0 for it. `--standin-bsr` gives every station the stand-in. |
| 2 air time | The S1G duration of every PPDU the AP received from the station, from each frame's rate code. |
| 3 errors | The chip hands the driver no damaged frames. **Stand-in:** the retries the AP saw, since each one means an earlier attempt failed. |
| 4 frames received | Every frame the AP received from the station. |
| 5 last heard | Time of its last frame, on the episode's clock. The clock starts at the first frame the probe receives after it is switched on (see below). |
| 9, 13 QoS packets | Data and null frames, which is what ns-3 counted. |
| 6–8, 11–12 awake, asleep, duty | From the wake windows the AP actually has installed (its TWT agreements). |
| 10 air time this epoch | The change in input 2 since the last decision. |

Counts start with the run. The run's start stands for ns-3's first observation (9.216 s into the simulation; ns-3 began counting 1.5 s before that), and the first decision comes after the same warmup epochs as in training. Stations take the agent's slots in roster order; stations the AP has not associated are left out.

In a dry run, the AP keeps its own schedule (cfg1 after a reboot), so inputs 6–8 describe cfg1, not the agent's choices. The runner also prints which inputs fall far outside anything training produced. The bench's iperf traffic, about 3 Mbit/s per station, is well above the training mix.

**The run's clock.** The probe's clock is the chip time of the newest frame it has received. Switching the probe on (`--enable`) clears that clock to 0, and it stays 0 until the next frame arrives. Runs before this was fixed (runner `c64625a` and older, which includes the lunch runs of 2026-12-05) could take their start reading in that gap. Their "last heard" then counted from when the chip started (17,349 s at one decision) instead of from the start of the run, and the agent saw that input pinned at the clip value, 10, for every station. The AP's measurements were not affected. The runner now waits for the first frame before it starts the clock. It stops if none arrives within 30 s, and it records the starting clock in the log's header.

To check whether the fault changed what the agent did, replay the logs. This needs no AP:
```sh
python3 ~/probe/agent_runner.py --agent ~/probe/agent.json --replay ~/probe/runs/agent_*.jsonl
```
For each log, the replay first runs the agent on the inputs exactly as logged, which must reproduce every logged pick. Where "last heard" is on the chip's clock, it runs the agent again with that input moved back onto the episode's clock, and reports in how many decisions the pick stays the same. The correction is good to a few seconds. Once a pick differs, the bench would have seen other inputs from then on, so later picks are only indicative.

### How it was checked

`tests/test_agent_runner.py` covers each of these, for both agents:
- **Same policy:** a freshly initialised agent of the trained architecture is exported, and the stdlib runner reproduces SB3's actions on the reference steps and on bench-like inputs, with logits within 2e-7 on the test agents.
- **Damaged file:** a damaged agent file is refused.
- **Same observation:** the bench observation equals the training builder's.
- **Same schedule:** the action (9, 12) maps to the schedule that ran on air (`0/17000 102400 15104`).
- **Stand-in AP:** a whole dry run against a stand-in AP decides every epoch and sends nothing to the AP but the probe switch.

### Live (needs Ahmed's OK)

```sh
python3 ~/probe/agent_runner.py --agent ~/probe/agent.json --roster config/stations.conf --live
```

This runs the episode as training did:
- the warmup schedule (2, 0), one 60 ms window for every station, for the 2 warmup epochs;
- then the agent's schedule, applied every epoch for 20 epochs;
- one more epoch, to see the effect of the last schedule;
- then cfg1 back on the AP.

cfg1 goes back on the AP at the end, and also after an error or Ctrl-C. Before anything changes, the runner asks for a typed `yes`.

Details:
- **Applying schedules:** every schedule goes through `scripts/apply_twt_config.sh` in the hardware repo, the same path as every other schedule change on the bench, so `live/commanded_cfg` (what `twt_health.sh --repair` enforces) names the schedule in force. The applied files are kept beside the log.
- **What the agent is told:** inputs 6–8 and 11–12 come from the schedule the runner wrote, as ns-3's came from the schedule it was told.
- **Checks:** every epoch, the runner checks the AP's agreements against that schedule and reports how many stations hold it. If the driver refuses a schedule twice, the run stops and cfg1 goes back.
- **Nobody else changes the schedule meanwhile.** That means no dashboard buttons and no `demo.sh config`.

### Baselines and scores

`--fixed S,A` runs the same live episode with one schedule every epoch instead of the agent's; `--fixed best` uses the best fixed legal schedule `best_fixed.py` found in ns-3. `export_agent.py` puts that schedule in `agent.json`. Each run asks for a typed `yes`, needs Ahmed's OK, and puts cfg1 back at the end. The agent still runs alongside, and its picks are logged.

```sh
python3 ~/probe/agent_runner.py --agent ~/probe/agent.json --roster config/stations.conf --fixed best
python3 ~/probe/score_runs.py ~/probe/runs/*.jsonl
```

`score_runs.py` scores each log from its first decision, where ns-3's episode totals also start, to its last record:
- **delivered:** distinct data packets the AP received;
- **energy:** an estimate from ns-3's own radio current model (`twt-constants.h`), applied to the station's transmit time (the air time the AP measured), its commanded wake windows (idle current) and the rest of the episode (sleep current);
- **mJ/packet:** energy divided by delivered packets.

The energy estimate leaves out what a power meter would add: the processor, waking up, and listening outside the windows. So use it to compare episodes with each other, not as a measured value.

The table also shows **lost**, the sequence numbers a station used that never reached the AP, and **mostly**, the schedule applied most often. Two kinds of episode are kept apart from the rest:
- **partial** episodes, which stopped before their last decision (or a live one before its final epoch), are listed but left out of the means;
- agent episodes with the clock fault described above are grouped as **agent, bad clock**. Pool them with the others only if `--replay` shows the agent's picks unchanged.

Agent episodes that gave the agent queue sizes the stations reported are grouped as **agent, real queue size**. Plain **agent** episodes had the training average for that input.

### A block of runs: agent, best fixed and cfg1 taking turns (needs Ahmed's OK)

```sh
setsid nohup ~/probe/run_block.sh 4 > ~/probe/runs/block.log 2>&1 < /dev/null &
```
Each round runs three episodes, about 30 minutes in all: the agent live, the best fixed schedule live, and a dry run on cfg1. The order turns by one each round, so no kind always runs first. The logs go in `~/probe/runs/block_<date>_<time>/`.
- **One runner at a time:** it will not start while another runner, the lunch loop or another block is still running.
- **Failures:** it stops after three failed episodes in a row.
- **Stopping early:** `kill $(cat ~/probe/runs/block.pid)` stops the running episode too, and that episode puts cfg1 back.

When the stations report their queue size, `KINDS` adds a fourth kind of episode, `agent-avg`: the agent live with `--standin-bsr`, so it gets the training average for that input, as before the stations reported it. Both agent kinds then run on the same firmware, which makes this the A/B for that input:
```sh
KINDS="agent agent-avg fixed cfg1" setsid nohup ~/probe/run_block.sh 4 > ~/probe/runs/block.log 2>&1 < /dev/null &
```
Each round is then four episodes, about 40 minutes.

To score the block:
```sh
python3 ~/probe/score_runs.py ~/probe/runs/block_*/*.jsonl
```

### The training traffic on the bench

The agent trained on 4 sensors and 1 stream (the last station):
- each sensor sent 256 kbit/s for 20 ms of every 100 ms, in 200-byte packets, which averages 51 kbit/s;
- the stream sent 1500-byte packets at up to `HW_STREAM_RATE_KBPS`.

Every rate was redrawn each episode, within ±50%. `export_agent.py` prints the averages, and the iperf rates that match them.

The stations' iperf sets only the rate (`iperf.bandwidth`). It always sends 1460-byte packets, so a sensor matched in bit rate sends fewer, larger packets than in training.

To set a rate, the station's USB console must be on the bench host. Then, from the hardware repo:
```sh
./scripts/make_standalone.sh --no-flash sta1 firmware-backup/cli_standalone_v4.bin 192.168.1.1 30 <kbit/s>
```
This re-provisions the station without flashing it, resets it, and checks that it associates and sends. After the last station, push the schedule with `./scripts/demo.sh config 1`, as after any reset.

### Queue size from the stations (input 1)

In ns-3 every station put its queue size in the QoS Control field of each data frame it sent (`QosFrameExchangeManager::SetQueueSize`), and the AP read it. The stations' stock firmware leaves that field empty. The station firmware patch `agent/firmware/0004-STA-report-queue-size.patch`, in the lab's hardware repository, fills it when the firmware is built with `make BSR=1`:
- **What it counts:** the frame being sent and the frames still in the station's TX queue, which go after it, each as the MPDU it is on air. ns-3 fills the field as the frame goes on air, once the frames ahead of it have been sent, and counts that frame and every frame still queued behind it. The station fills it earlier, as it hands the frame to its radio, so it leaves out the frames the radio already holds: those go first.
- **Units:** as in ns-3, ceil(min(bytes, 64,769) / 256), so 254 means more than 64,768 bytes. One 1,460-byte iperf packet is a 1,526-byte MPDU: 6 units. A training sensor's 200-byte packet was 2 units, so the same backlog in packets reads about three times higher on the bench.
- **When it is measured:** as the station builds each frame, which is when the frame leaves the station's host processor for the radio. Frames that arrive between then and the frame going on air are missed; ns-3 counts them. When the chip pauses the host's traffic for a TWT sleep, iperf waits in the network stack, so its backlog reaches the queue when the next window opens. In ns-3 the application kept queueing during the sleep.
- **The first version** also counted the frames the radio already held. On 2026-12-07 sta5, sending in bursts, then reported 24–54 units against a training average of about 9, because every frame of a burst counted the whole burst. That image, `cli_standalone_v4_bsr.bin` (sha256 `997f4816…`), ran only the first episode of `block_20261207_175322`.
- **Without `BSR=1`** the patched source builds the same image as before, apart from its build time.

The AP's probe already reads the field. `ap_probe.py` shows it in its `1 BSR_BE` column, in bytes. The runner gives it to the agent in 256-byte units wherever a station reports one, and its table shows it in the `queue` column, with a `+` where the agent got the training average instead. Each decision's log keeps what every station reported, also with `--standin-bsr`.

**What the agent expects.** This prints the training mean and spread of input 1 for the first five slots (stations take the slots in roster order), in 256-byte units:
```sh
python3 - <<'EOF'
import json, math, os
d = json.load(open(os.path.expanduser("~/probe/agent.json")))
fz, vn, per = d["fixed_zscore"], d["vecnormalize"], d["observation"]["per_sta"]
den = fz["std"][0] + fz["eps"]
for i in range(5):
    j = i * per
    print(f"slot {i + 1}: mean {fz['mean'][0] + den * vn['mean'][j]:.1f}, sd {den * math.sqrt(vn['var'][j]):.1f}")
EOF
```
In a run, the runner prints `far outside training` for any input more than 5 sd from its training mean.

**On the bench.** The image in these steps, `cli_standalone_v4_bsr2_profiles.bin`, also holds the traffic profiles (below). Until a station's user button is pressed it sends exactly what the queue-size-only image `cli_standalone_v4_bsr2.bin` sends, so it serves both. Flashing needs Ahmed's OK, as do live runs, and the station's Micro-USB (ST-LINK) port plugged into the bench host: one board at a time, only while it is flashed. Nothing else here needs USB. From the hardware repo (`~/HaLow-TWT-hardware-implementation`):
1. Get the image and the updated tools from the branch, with no run going:
   ```sh
   git fetch origin ee7331-agent
   git show FETCH_HEAD:agent/firmware/cli_standalone_v4_bsr2_profiles.bin > ~/probe/cli_standalone_v4_bsr2_profiles.bin
   sha256sum ~/probe/cli_standalone_v4_bsr2_profiles.bin
   for f in agent_runner.py score_runs.py run_block.sh; do git show FETCH_HEAD:agent/bench/$f > ~/probe/$f; done
   chmod +x ~/probe/run_block.sh
   ```
   `FETCH_HEAD` is the branch just fetched, however the clone tracks branches. The checksum must be `c69bd63cc775a17f4e248d93ef6650ddd3a3b099df32b8543c0311cb36ce6f45`.
2. Flash one station first, the stream, at its training-average rate, with only its USB plugged in:
   ```sh
   ./scripts/make_standalone.sh sta5 ~/probe/cli_standalone_v4_bsr2_profiles.bin 192.168.1.1 30 750
   ```
   When it prints `READY: unplug USB and apply supply power`, move the board back to its power bank. That restarts it, so once it has rejoined (`ssh mmap iw dev wlan0 station dump | grep -c '^Station'` counts 5 again, with sta6 off), push the schedule:
   ```sh
   ./scripts/demo.sh config 1
   ```
3. Check that the AP sees its queue size:
   ```sh
   python3 ~/probe/ap_probe.py --roster config/stations.conf --enable --epoch 10 --epochs 3
   ```
   sta5's `1 BSR_BE` should show multiples of 256 (1536 is one packet), and the other stations `unknown`. If sta5 shows `unknown` too, check first that its `4 RX MPDUs` grow, so that it is associated and sending, before blaming the firmware.
4. A dry run shows what the agent would get and pick:
   ```sh
   python3 ~/probe/agent_runner.py --agent ~/probe/agent.json --roster config/stations.conf --enable --epochs 3
   ```
5. Then the sensors at 51 kbit/s, the same way: plug one in, run its line, and at `READY` move it back to its power bank before plugging in the next.
   ```sh
   ./scripts/make_standalone.sh sta1 ~/probe/cli_standalone_v4_bsr2_profiles.bin 192.168.1.1 30 51
   ./scripts/make_standalone.sh sta2 ~/probe/cli_standalone_v4_bsr2_profiles.bin 192.168.1.1 30 51
   ./scripts/make_standalone.sh sta3 ~/probe/cli_standalone_v4_bsr2_profiles.bin 192.168.1.1 30 51
   ./scripts/make_standalone.sh sta4 ~/probe/cli_standalone_v4_bsr2_profiles.bin 192.168.1.1 30 51
   ```
   With all five back on their power banks and the station count at 5, push the schedule once:
   ```sh
   ./scripts/demo.sh config 1
   ```
6. The A/B block (above), 4 rounds of four episodes, about 2 hours 40 minutes:
   ```sh
   KINDS="agent agent-avg fixed cfg1" setsid nohup ~/probe/run_block.sh 4 > ~/probe/runs/block.log 2>&1 < /dev/null &
   ```
   When `~/probe/runs/block.log` ends with `=== done`, score it, and see what the reports changed in the agent's picks:
   ```sh
   B=$(ls -d ~/probe/runs/block_*/ | tail -1)     # the newest block
   python3 ~/probe/score_runs.py "$B"*.jsonl
   python3 ~/probe/agent_runner.py --agent ~/probe/agent.json --replay "$B"agent_*.jsonl --standin-bsr
   ```
   The replay runs each agent episode again with the training average in place of the reports, and says in how many decisions the agent would have picked the same.

To go back to the fleet's image, flash it the same way, one board on USB at a time: `./scripts/make_standalone.sh sta5 firmware-backup/cli_standalone_v4.bin 192.168.1.1 30 750` (the sensors with `51`), each back on its power bank at `READY`, then `./scripts/demo.sh config 1`.

### Traffic profiles (the user button)

The same image lets each station cycle through four offered loads, all inside what the agent saw in training, so a run can test the agent on changing traffic:

| | profile 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| each sensor | 26 | 43 | 60 | 77 kbit/s |
| the stream, sta5 | 500 | 667 | 833 | 1000 kbit/s |

- **Start:** press each station's user button: the one in the box marked BUTTON, not STM RESET. Profile 1 starts at once, and every 150 s the next one: 1, 2, 3, 4, 1, … The three status LEDs flash together N times when profile N starts.
- **Stop:** press again. The station goes back to 51 or 750 kbit/s, and the status LEDs light together once, for a second.
- **Timing:** each station counts from its own press, so press the five within a few seconds of each other. A cycle is 10 minutes, about one episode, so each episode of a block sees all four profiles for about the same time.
- **A reset or power cycle ends a station's cycle;** press its button again.

For a block on changing traffic, press the five buttons, then start the block as in step 6. The firmware's details are in `agent/firmware/README.md`.
