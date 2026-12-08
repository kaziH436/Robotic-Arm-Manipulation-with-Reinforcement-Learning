"""Delay and reward experiments around the original RoboSuite environment."""
from collections import deque
import numpy as np

PRESETS = {
    "baseline": dict(sensor_delay=0, action_delay=0, history=0, reward_mode="dense"),
    "sensor_delay": dict(sensor_delay=3, action_delay=0, history=0, reward_mode="dense"),
    "sensor_history": dict(sensor_delay=3, action_delay=0, history=3, reward_mode="dense"),
    "action_delay": dict(sensor_delay=0, action_delay=3, history=0, reward_mode="dense"),
    "sparse": dict(sensor_delay=0, action_delay=0, history=0, reward_mode="sparse"),
    "smooth": dict(sensor_delay=0, action_delay=0, history=0, reward_mode="smooth"),
}

class ExperimentEnv:
    def __init__(self, env, success_fn, sensor_delay=0, action_delay=0,
                 history=0, reward_mode="dense", penalty=0.1):
        if min(sensor_delay, action_delay, history) < 0 or penalty < 0:
            raise ValueError("Delays, history and penalty must be nonnegative.")
        if reward_mode not in ("dense", "sparse", "smooth"):
            raise ValueError("Unknown reward mode.")
        self.env = env
        self.success_fn = success_fn
        self.sensor_delay = sensor_delay
        self.action_delay = action_delay
        self.history = history
        self.reward_mode = reward_mode
        self.penalty = penalty
        self.action_space = env.action_space
        self.n_actions = self.action_space.shape[0]
        self.observation_shape = (
            int(np.prod(env.observation_space.shape)) + history * self.n_actions,
        )
        self.observations = deque(maxlen=sensor_delay + 1)
        self.pending = deque()
        self.commands = deque(maxlen=history)

    def _observation(self):
        obs = self.observations[0]
        if self.history:
            obs = np.concatenate([obs, *self.commands])
        return obs.copy().astype(np.float32)

    def reset(self):
        obs = self.env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        zero = np.zeros(self.n_actions, dtype=np.float32)
        self.observations.clear()
        self.pending.clear()
        self.commands.clear()
        for _ in range(self.sensor_delay + 1):
            self.observations.append(obs.copy())
        for _ in range(self.action_delay):
            self.pending.append(zero.copy())
        for _ in range(self.history):
            self.commands.append(zero.copy())
        self.previous_action = zero.copy()
        self.has_previous = False
        return self._observation()

    def step(self, action):
        command = np.clip(action, self.action_space.low,
                          self.action_space.high).astype(np.float32)
        self.pending.append(command.copy())
        executed = self.pending.popleft()
        result = self.env.step(executed)
        if len(result) == 5:
            obs, dense, terminated, truncated, info = result
            done = terminated or truncated
        else:
            obs, dense, done, info = result
        success = bool(self.success_fn())
        # Mean squared change in normalized arm joint commands; exclude gripper.
        delta = executed[:-1] - self.previous_action[:-1]
        smoothness = float(np.mean(delta ** 2)) if self.has_previous else 0.0
        reward = float(dense)
        if self.reward_mode == "sparse":
            reward = float(success)
        elif self.reward_mode == "smooth":
            reward -= self.penalty * smoothness
        self.previous_action = executed.copy()
        self.has_previous = True
        self.observations.append(np.asarray(obs, dtype=np.float32).reshape(-1).copy())
        self.commands.append(command.copy())
        info = dict(info)
        info.update(success=success, dense_reward=float(dense),
                    action_change=smoothness, executed_action=executed.copy())
        return self._observation(), reward, bool(done), info

    def render(self):
        return self.env.render()

    def close(self):
        return self.env.close()

def make_env(config, render=False):
    # Imports here let the delay logic be tested without the simulator.
    import robosuite as suite
    from robosuite.wrappers import GymWrapper
    raw = suite.make(
        env_name="Door",
        robots="Panda",
        controller_configs=suite.load_controller_config(default_controller="JOINT_VELOCITY"),
        has_renderer=render,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        horizon=config["horizon"],
        reward_shaping=True,
        control_freq=20,
        render_camera="frontview",
    )
    return ExperimentEnv(
        GymWrapper(raw), raw._check_success,
        sensor_delay=config["sensor_delay"], action_delay=config["action_delay"],
        history=config["history"], reward_mode=config["reward_mode"],
        penalty=config["penalty"],
    )
