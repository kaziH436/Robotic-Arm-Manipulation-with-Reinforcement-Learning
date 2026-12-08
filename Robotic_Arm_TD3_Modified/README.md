# Robotic Arm Manipulation with Reinforcement Learning — Research Extension

Based on the supplied tutorial project (Panda / RoboSuite Door / TD3). This
version retains the original actor, twin critics, replay buffer, and target
networks, fixes training issues, and adds controlled delay and reward studies.

## Setup and first run

Use your existing Python environment with robosuite==1.4.0 and gym==0.23.0
(requirements.txt). Do not upgrade to RoboSuite 1.5 without adapting its
controller configuration API. Use a compatible PyTorch installation.
Run all commands from this directory, e.g. the PyCharm Terminal.

```
python smoke_test.py
python main.py --episodes 2 --run-dir runs/quick_check
python test.py --run-dir runs/quick_check --render
```

Two episodes are only a simulator/checkpoint check, not enough to learn the
task. The training code starts from scratch. Existing run directories are
protected from accidental overwrites. No pretrained weights are included.

## Experiments

Each command below starts a new run from scratch with a 300-step horizon,
20 Hz control, Panda and JOINT_VELOCITY. Default seed is 0 and 500 episodes.
Increase episodes if learning has not converged, keeping budgets equal.

```
python main.py --experiment baseline --episodes 500
python main.py --experiment sensor_delay --episodes 500
python main.py --experiment sensor_history --episodes 500
python main.py --experiment action_delay --episodes 500
python main.py --experiment sparse --episodes 500
python main.py --experiment smooth --episodes 500
```

| Preset | Sensor delay | Action delay | Command history | Training reward |
|---|---:|---:|---:|---|
| baseline | 0 | 0 | 0 | Dense |
| sensor_delay | 3 | 0 | 0 | Dense |
| sensor_history | 3 | 0 | 3 | Dense |
| action_delay | 0 | 3 | 0 | Dense |
| sparse | 0 | 0 | 0 | Binary success |
| smooth | 0 | 0 | 0 | Dense minus action-change penalty |

Delay units are control steps: at 20 Hz, 3 steps = 150 ms. Observation
delay uses the reset observation until enough observations exist.
Action delay uses zero normalized commands initially (not necessarily
physically motionless). History consists of previously issued commands,
oldest to newest, not observations. The replay buffer stores the issued
action, as that is what the agent controls. Delays can make a memoryless
policy partially observable. History is a simple mitigation, not a guarantee.

Override presets using --sensor-delay, --action-delay, --history, --penalty,
--seed, --horizon, --buffer-size and --run-dir. Example:

```
python main.py --experiment sensor_delay --sensor-delay 1 --run-dir runs/delay1_seed0
python main.py --experiment baseline --seed 1
```

Reward definitions: dense = RoboSuite's shaped reward; sparse = 1 on every
successful step and 0 otherwise; smooth = dense - 0.1 * mean squared change
in executed arm action (excluding the last, gripper component), with zero
penalty on the first step. This is a command smoothness proxy, not torque,
energy consumption or measured physical jerk.

## Evaluate and compare

```
python test.py --run-dir runs/baseline_seed0 --episodes 20
python test.py --run-dir runs/sensor_delay_seed0 --episodes 20
python test.py --run-dir runs/sensor_history_seed0 --episodes 20
python test.py --run-dir runs/action_delay_seed0 --episodes 20
python test.py --run-dir runs/sparse_seed0 --episodes 20
python test.py --run-dir runs/smooth_seed0 --episodes 20
python test.py --run-dir runs/smooth_seed0 --render
python plot_results.py runs/baseline_seed0 runs/sensor_delay_seed0 runs/sensor_history_seed0 runs/action_delay_seed0 runs/sparse_seed0 runs/smooth_seed0
tensorboard --logdir runs
```

Each run stores config.json, training.csv, checkpoints and TensorBoard logs.
Evaluation uses the saved actor without exploration noise and a separate
seed (100 by default). It writes evaluation_seed100.csv. Use the same
evaluation seed and number of episodes across experiments. Success means
the door meets RoboSuite's success criterion at least once during an episode;
final_success means it is successful on the last step. The default task runs
for the full fixed horizon; done is treated as terminal for this experiment.
Compare success rate, common dense return (logged even for alternative
reward modes), and average squared change in arm action. Different training
rewards are not directly comparable. Plotting produces rolling averages
from training data; use evaluation CSVs for final performance.
For a stronger study, repeat all conditions using seeds 0, 1, 2 (or more)
and report mean and variability. A fixed seed does not guarantee exact
reproducibility across hardware/simulator versions.

## Files and implementation changes

- main.py: imports Agent, starts fresh, trains, logs, saves every 10 episodes
  and at the end, isolates experiments.
- experiment_env.py: delay queues, action history and reward variants.
- td3_torch.py: normalized action bounds, independent exploration and target
  noise, deterministic evaluation, detached target values, soft updates.
- networks.py: converts observation shape to integer layer size and loads
  checkpoints across CPU/GPU.
- buffer.py: uses float32 to reduce memory usage.
- test.py: evaluates and optionally renders the chosen experiment.
- plot_results.py: common-metric learning curves.
- smoke_test.py: checks delays, reward calculations and TD3 updates using a
  mock environment; not a real simulator integration test.

## Research basis

- Tutorial: https://www.youtube.com/watch?v=z1Lnlw2m8dg&list=PLOkmXPXHDP22VQmr37DFuJr6k30setQ2w&index=1
- Fujimoto et al. (2018), TD3: https://proceedings.mlr.press/v80/fujimoto18a.html
- Zhu et al. (2020), RoboSuite: https://arxiv.org/abs/2009.12293

No actual training results are claimed. Run the simulation and collect
results before writing conclusions or reporting success rates.
