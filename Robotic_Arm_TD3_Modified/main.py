"""Train the original TD3 agent with selectable experiments."""
import argparse
import csv
import json
from pathlib import Path
import random
import numpy as np
import torch
from experiment_env import PRESETS, make_env
from td3_torch import Agent

FIELDS = ["episode", "return", "dense_return", "success", "final_success",
          "mean_action_change", "steps"]

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def make_agent(env, config, run_dir, evaluation=False):
    return Agent(actor_learning_rate=0.001, critic_learning_rate=0.001,
                 tau=0.005, input_dims=env.observation_shape, env=env,
                 n_actions=env.n_actions, layer1_size=256, layer2_size=128,
                 batch_size=128, max_size=1 if evaluation else config["buffer_size"],
                 checkpoint_dir=str(run_dir / "checkpoints"))

def run_episode(env, agent, episode, training=True, render=False):
    import time
    observation = env.reset()
    done = False
    score = dense = change = 0.0
    success = final_success = False
    steps = 0
    while not done:
        action = agent.choose_action(observation, validation=not training)
        next_obs, reward, done, info = env.step(action)
        if training:
            agent.remember(observation, action, reward, next_obs, done)
            agent.learn()
        observation = next_obs
        score += reward
        dense += info["dense_reward"]
        change += info["action_change"]
        final_success = info["success"]
        success = success or final_success
        steps += 1
        if render:
            env.render()
            time.sleep(0.03)
    return dict(zip(FIELDS, [episode, score, dense, int(success),
                            int(final_success), change / max(steps - 1, 1), steps]))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=PRESETS, default="baseline")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--buffer-size", type=int, default=200000)
    parser.add_argument("--sensor-delay", type=int)
    parser.add_argument("--action-delay", type=int)
    parser.add_argument("--history", type=int)
    parser.add_argument("--penalty", type=float, default=0.1)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if args.episodes < 1 or args.horizon < 1 or args.buffer_size < 128:
        parser.error("Use positive episodes/horizon and a buffer of at least 128.")
    config = dict(PRESETS[args.experiment])
    for key in ("sensor_delay", "action_delay", "history"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    config.update(experiment=args.experiment, episodes=args.episodes,
                  seed=args.seed, horizon=args.horizon, penalty=args.penalty,
                  buffer_size=args.buffer_size)
    run_dir = args.run_dir or Path("runs") / f"{args.experiment}_seed{args.seed}"
    if run_dir.exists():
        parser.error(f"{run_dir} already exists; choose a new --run-dir.")
    seed_everything(args.seed)
    env = make_env(config)
    writer = None
    try:
        agent = make_agent(env, config, run_dir)
        run_dir.mkdir(parents=True)
        (run_dir / "config.json").write_text(json.dumps(config, indent=2))
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(run_dir / "tensorboard"))
        print("Observation shape:", env.observation_shape, "Actions:", env.n_actions)
        with (run_dir / "training.csv").open("w", newline="") as file:
            csv_writer = csv.DictWriter(file, fieldnames=FIELDS)
            csv_writer.writeheader()
            for i in range(1, args.episodes + 1):
                row = run_episode(env, agent, i)
                csv_writer.writerow(row)
                file.flush()
                for key in FIELDS[1:]:
                    writer.add_scalar(key, row[key], i)
                if i % 10 == 0 or i == args.episodes:
                    agent.save_models()
                print(f"Episode {i}: return={row['return']:.3f}, "
                      f"success={row['success']}, change={row['mean_action_change']:.4f}")
    finally:
        if writer is not None:
            writer.close()
        env.close()

if __name__ == "__main__":
    main()
