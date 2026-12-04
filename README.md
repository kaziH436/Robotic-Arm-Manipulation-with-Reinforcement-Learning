# Robotic Arm Manipulation with Reinforcement Learning

The project exploring continuous-control reinforcement learning for robotic manipulation. The repository contains a PyTorch implementation of the Twin Delayed Deep Deterministic Policy Gradient (TD3) agent.

The project follows and extens on the [Robotic Arm Manipulation with Reinforcement Learning video series](https://www.youtube.com/watch?v=z1Lnlw2m8dg&list=PLOkmXPXHDP22VQmr37DFuJr6k30setQ2w&index=1).

> **TO-DO:** Parts 1–4 and approximately half of part 5 are complete. The environment and agent components are present, but the training/evaluation loop and the research extensions described below are not yet wired into an end-to-end experiment. 

## Project goals

- Train a robot arm to manipulate objects using continuous actions.
- Study TD3 in a simulated RoboSuite task.
- Extend the baseline with sensor/action delays and reward-function comparisons.
- Present the research, implementation, results, and lessons learned in project slides.

## Research basis

The implementation and proposed experiments are informed by:

1. **TD3:** Fujimoto, van Hoof, and Meger, “[Addressing Function Approximation Error in Actor-Critic Methods](https://proceedings.mlr.press/v80/fujimoto18a.html),” ICML 2018. This work introduces clipped double-Q learning, delayed policy updates, and target-policy smoothing.
2. **RoboSuite:** Zhu et al., “[robosuite: A Modular Simulation Framework and Benchmark for Robot Learning](https://arxiv.org/abs/2009.12293),” 2020. RoboSuite provides the simulated robot manipulation environments used as the intended experimental platform.


## Repository architecture

```mermaid
flowchart LR
    Env["RoboSuite Door<br/>Panda + joint velocity control"] --> Wrapper["GymWrapper"]
    Wrapper -->|"observation, reward, done"| Agent["TD3 Agent<br/>td3_torch.py"]
    Agent -->|"continuous action"| Wrapper
    Agent --> Actor["Actor network"]
    Agent --> Critics["Twin critic networks"]
    Agent --> Buffer["Replay buffer"]
    Buffer -->|"sampled transitions"| Critics
    Critics -->|"delayed policy updates"| Actor
    Actor -. "target network updates" .-> Target["Target actor and critics"]
    Target -. "bootstrapped targets" .-> Critics
```

The environment is configured in [main.py](main.py). The learning components are separated into [td3_torch.py](td3_torch.py), [networks.py](networks.py), and [buffer.py](buffer.py). At present, `main.py` creates and wraps the environment but does not yet run a training loop.

## Setup

### Requirements

- Python with support for the pinned packages in [requirements.txt](requirements.txt)
- RoboSuite's simulator prerequisites (see the [RoboSuite installation guide](https://robosuite.ai/docs/installation.html))
- A supported PyTorch installation; CUDA is optional

Create and activate a virtual environment, then install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

The requirements file includes a PyTorch CUDA 11.8 package index. If that does not match your machine, install the appropriate CPU or CUDA build of PyTorch using the [official selector](https://pytorch.org/get-started/locally/) and then install the remaining project dependencies.

## Running the project

The current scripts are setup scaffolding rather than a complete training or evaluation workflow:

```bash
python main.py
```

This initializes the RoboSuite `Door` environment with a Panda robot and joint-velocity controller, then wraps it with `GymWrapper`. It does **not** currently instantiate the TD3 agent, step through episodes, train, or save results. [test.py](test.py) contains a similar environment setup with rendering enabled; it is not yet an automated test suite.

Before training can run end-to-end, connect the agent to an episode loop, record transitions, call `learn()`, and add evaluation/checkpoint handling. Configure the agent's observation and action dimensions from the wrapped environment spaces; in particular, its `n_actions` default is 2 and should not be assumed to match the Panda controller's action dimension.

## Technologies

| Technology | Use |
| --- | --- |
| Python | Project implementation |
| PyTorch | Actor/critic networks, optimization, and tensor operations |
| NumPy | Replay storage, sampling, and action noise |
| RoboSuite | Robot manipulation simulation |
| Gym / `GymWrapper` | Environment interface |
| TensorBoard | Included dependency for planned experiment logging |
| Matplotlib | Included dependency for planned result visualization |
| PyBullet, h5py, termcolor | Additional declared dependencies |

## Key design decisions

- **TD3 for continuous control:** The actor outputs continuous actions; twin critics and target networks are used to stabilize value estimation.
- **Replay buffer:** Transitions are stored in a fixed-size circular buffer and sampled randomly for off-policy learning.
- **Delayed actor updates and target smoothing:** These TD3 mechanisms are implemented in the agent to reduce overestimation and training instability.
- **RoboSuite with Panda / Door:** Provides a manipulation task and robot model for the planned baseline experiments. The current configuration uses joint-velocity control, dense reward shaping, a 300-step horizon, and a 20 Hz control frequency.
- **Separate environment and learning code:** Keeping environment setup, agent logic, networks, and replay storage in separate modules makes it easier to compare experimental variants.

## TO-DO extensions

### Extension 1 — Sensor latency and action delays

Modify the environment interaction so the policy receives observations delayed by 1–3 timesteps. Compare:

- Baseline TD3 with the current observation.
- TD3 with delayed observations and no history.
- TD3 with delayed observations plus a short history of past actions (and, if needed, observations).

### Extension 2 — Reward-function comparison

Compare the RoboSuite dense reward against one or more alternatives:

- A sparse success-based reward.
- Dense reward with an energy/torque or action-smoothness penalty.

Use the same training setup and report convergence speed, final task success/return, and motion smoothness. Define the smoothness and penalty metrics before running the comparison, and record the reward coefficients so results are reproducible.

## Demo and deliverables

1. **Slides:** Present the motivation, research papers, method, experimental setup, results, and conclusions.
2. **Extension study:** Demonstrate the sensor/action-delay and reward-function experiments, once implemented and evaluated.

## AI-assisted development: breakages and lessons

Record concrete, verifiable examples of what broke during development, where an AI-generated suggestion was incorrect, how the issue was detected, and what was learned. No project-specific AI failure or debugging incident is documented in the repository yet; fill in this log from actual development rather than inventing examples.

| Date / component | What broke or what AI got wrong | How it was caught | Fix and lesson |
| --- | --- | --- | --- |
| _Add an observed example_ | _Describe the incorrect behavior or suggestion_ | _Test, output, or code inspection that exposed it_ | _Correction and takeaway_ |

When using AI assistance, verify generated code against the environment API, tensor/action shapes, and measured experiment outputs. Keep the failing case or relevant evidence so the conclusion can be reproduced.
