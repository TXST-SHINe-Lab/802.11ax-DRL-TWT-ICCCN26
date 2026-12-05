# bench: the agent's inputs on the HaLow bench, and the agent itself

These tools run on the bench host (cnc-rpi), with the Python standard library alone. The one exception is `export_agent.py`, which runs where the agent was trained.

| File | What it does |
|---|---|
| `ap-probe/` | The AP driver patch (`901-sta-probe.patch`) that counts the agent's inputs inside the AP, and `deploy.sh`, which installs it and can roll it back. See its README. |
| `ap_probe.py` | Reads the AP's probe once per epoch and prints the agent's inputs 1–5 for each station. It reads the probe, mac80211's station dump and the TWT agreements in one ssh command, so all three describe the same moment. |
| `export_agent.py` | On the training machine: packs a trained agent (LSTM-PPO-HW or MLP-PPO-HW) into one `agent.json`. That file holds its layers, its observation scaling, the action tables, the episode timeline and reference steps. |
| `agent_runner.py` | On the bench host: the agent as a **dry run**. Each epoch it builds the observation from the AP's probe, runs the agent and prints the schedule it would pick. It never changes anything on the AP. |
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
| 5 last heard | Time of its last frame, on the episode's clock. |
| 9, 13 QoS packets | Data and null frames, which is what ns-3 counted. |
| 6–8, 11–12 awake, asleep, duty | From the wake windows the AP actually has installed (its TWT agreements). |
| 10 air time this epoch | The change in input 2 since the last decision. |

Counts start with the run. The run's start stands for ns-3's first observation (9.216 s into the simulation; ns-3 began counting 1.5 s before that), and the first decision comes after the same warmup epochs as in training. Stations take the agent's slots in roster order; stations the AP has not associated are left out.

In a dry run, the AP keeps its own schedule (cfg1 after a reboot), so inputs 6–8 describe cfg1, not the agent's choices. The runner also prints which inputs fall far outside anything training produced. The bench's iperf traffic, about 3 Mbit/s per station, is well above the training mix.

### How it was checked

`tests/test_agent_runner.py` covers each of these, for both agents:
- **Same policy:** a freshly initialised agent of the trained architecture is exported, and the stdlib runner reproduces SB3's actions on the reference steps and on bench-like inputs, with logits within 2e-7 on the test agents.
- **Damaged file:** a damaged agent file is refused.
- **Same observation:** the bench observation equals the training builder's.
- **Same schedule:** the action (9, 12) maps to the schedule that ran on air (`0/17000 102400 15104`).
- **Stand-in AP:** a whole dry run against a stand-in AP decides every epoch and sends nothing to the AP but the probe switch.

### Not done yet

Running the agent live, that is, applying its schedules, needs Ahmed's OK. It would apply the training warmup schedule (2, 0), then the agent's action at every epoch through the AP's `twt_ap_update`, and push cfg1 back at the end.
