"""Run without RoboSuite: checks delay queues, rewards, and TD3 learning."""
from types import SimpleNamespace
import tempfile
import numpy as np
import torch
from experiment_env import ExperimentEnv
from td3_torch import Agent

class FakeEnv:
    action_space = SimpleNamespace(shape=(3,), low=-np.ones(3), high=np.ones(3))
    observation_space = SimpleNamespace(shape=(2,))
    def reset(self):
        self.t = 0
        return np.zeros(2)
    def step(self, action):
        self.t += 1
        return np.full(2, self.t), 0.5, self.t == 4, {}

def main():
    raw = FakeEnv()
    env = ExperimentEnv(raw, lambda: raw.t >= 3, sensor_delay=2,
                        action_delay=1, history=2, reward_mode="smooth", penalty=0.1)
    assert env.reset().shape == (8,)
    obs, r, _, info = env.step(np.ones(3))
    assert np.all(obs[:2] == 0) and np.all(info["executed_action"] == 0)
    obs, r, _, info = env.step(-np.ones(3))
    assert np.all(obs[:2] == 0) and np.all(info["executed_action"] == 1)
    assert np.isclose(r, 0.4)
    obs, r, _, info = env.step(np.zeros(3))
    assert np.all(obs[:2] == 1) and info["success"]
    assert np.allclose(obs[2:5], -1) and np.allclose(obs[5:], 0)
    assert np.isclose(r, 0.1)
    assert np.all(env.reset() == 0)
    raw2 = FakeEnv()
    sparse = ExperimentEnv(raw2, lambda: raw2.t >= 3, reward_mode="sparse")
    sparse.reset()
    assert sparse.step(np.zeros(3))[1] == 0
    sparse.step(np.zeros(3))
    assert sparse.step(np.zeros(3))[1] == 1
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as directory:
        agent = Agent(0.001, 0.001, (8,), 0.005, env, n_actions=3,
                      batch_size=2, max_size=32, warmup=0, layer1_size=8,
                      layer2_size=8, checkpoint_dir=directory)
        obs = np.zeros(8, dtype=np.float32)
        a = agent.choose_action(obs, validation=True)
        assert np.array_equal(a, agent.choose_action(obs, validation=True))
        for i in range(22):
            agent.remember(obs, a, 0.5, obs, False)
            agent.learn()
        assert agent.learn_step_counter == 3
        assert all(torch.isfinite(p).all() for p in agent.actor.parameters())
        agent.save_models()
        agent.load_models()
        assert np.array_equal(a.shape, agent.choose_action(obs, validation=True).shape)
    print("PASS: delay queues, history, rewards, TD3 updates, evaluation, checkpoints.")

if __name__ == "__main__":
    main()
