import os
import time
import gym
import numpy as np
import robosuite as suite
from robosuite.wrappers import GymWrapper
from torch.utils.tensorboard import SummaryWriter


if __name__ == "__main__":
    if not os.path.exists("temp/td3"):
        os.makedirs("temp/td3")

    env_name = "Door"

    # Initialize RoboSuite environment
    env = suite.make(
        env_name=env_name,
        robots="Panda",
        controller_configs=suite.load_controller_config(
            default_controller="JOINT_VELOCITY"
        ),
        has_renderer=False,
        use_camera_obs=False,
        horizon=300, # after 500 iterations, the learning concluded
        reward_shaping=True, # small rewards
        control_freq=20,
    )

    # Wrap environment to Gym standard
    env = GymWrapper(env)