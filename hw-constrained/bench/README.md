# bench: the agent's inputs on the HaLow bench, and the agent itself

These tools run on the bench host (cnc-rpi), with the Python standard library alone. The one exception is `export_agent.py`, which runs where the agent was trained.

| File | What it does |
|---|---|
| `ap-probe/` | The AP driver patch (`901-sta-probe.patch`) that counts the agent's inputs inside the AP, and `deploy.sh`, which installs it and can roll it back. See its README. |
| `ap_probe.py` | Reads the AP's probe once per epoch and prints the agent's inputs 1–5 for each station. It reads the probe, mac80211's station dump and the TWT agreements in one ssh command, so all three describe the same moment. |
| `export_agent.py` | On the training machine: packs a trained agent (LSTM-PPO-HW or MLP-PPO-HW) into one `agent.json`. That file holds its layers, its observation scaling, the action tables, the episode timeline and reference steps. |
| `agent_runner.py` | On the bench host: runs the agent. Each epoch it builds the observation from the AP's probe, runs the agent and prints the schedule it picks. By default it is a **dry run** that sends nothing to the AP. `--live` applies the agent's schedules, which needs Ahmed's OK. |
| `score_runs.py` | On the bench host: scores the runner's logs, one episode each. It reports packets delivered, an energy estimate from ns-3's own radio current model, and energy per packet, grouped by what ran (the agent, a fixed schedule, or cfg1). |
| `run_block.sh` | On the bench host: episodes of the agent, the best fixed schedule and cfg1, taking turns, so all three meet the same bench conditions. Needs Ahmed's OK. |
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
| 1 queue size | No station fills the Queue Size field. **Stand-in:** the training average, so the network gets exactly 0 for it. |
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

### A block of runs: agent, best fixed and cfg1 taking turns (needs Ahmed's OK)

```sh
setsid nohup ~/probe/run_block.sh 4 > ~/probe/runs/block.log 2>&1 < /dev/null &
```
Each round runs three episodes, about 30 minutes in all: the agent live, the best fixed schedule live, and a dry run on cfg1. The order turns by one each round, so no kind always runs first. The logs go in `~/probe/runs/block_<date>_<time>/`.
- **One runner at a time:** it will not start while another runner, the lunch loop or another block is still running.
- **Failures:** it stops after three failed episodes in a row.
- **Stopping early:** `kill $(cat ~/probe/runs/block.pid)` stops the running episode too, and that episode puts cfg1 back.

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
