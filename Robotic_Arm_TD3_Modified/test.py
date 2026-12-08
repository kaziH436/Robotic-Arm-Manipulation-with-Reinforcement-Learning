"""Evaluate the saved actor with no exploration noise."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from experiment_env import make_env
from main import FIELDS, make_agent, run_episode, seed_everything

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("runs/baseline_seed0"))
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("Use at least one evaluation episode.")
    config = json.loads((args.run_dir / "config.json").read_text())
    seed_everything(args.seed)
    env = make_env(config, render=args.render)
    rows = []
    try:
        agent = make_agent(env, config, args.run_dir, evaluation=True)
        agent.actor.load_checkpoint()
        agent.actor.eval()
        for i in range(1, args.episodes + 1):
            row = run_episode(env, agent, i, training=False, render=args.render)
            rows.append(row)
            print(row)
        output = args.run_dir / f"evaluation_seed{args.seed}.csv"
        with output.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Success rate: {np.mean([r['success'] for r in rows]):.1%}")
        print(f"Final success rate: {np.mean([r['final_success'] for r in rows]):.1%}")
        print(f"Mean dense return: {np.mean([r['dense_return'] for r in rows]):.3f}")
    finally:
        env.close()

if __name__ == "__main__":
    main()
