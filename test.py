import os
import time
import gym
import numpy as np
import robosuite as suite
from robosuite.wrappers import GymWrapper
from torch.utils.tensorboard import SummaryWriter
from td3_torch import Agent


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
        has_renderer=True,
        use_camera_obs=False, # robots cameera view not required
        horizon=300, # after 500 iterations, the learning concluded
        render_camera="frontview", 
        has_offscreen_renderer=True,
        reward_shaping=True, # small rewards
        control_freq=20,
    )

    # Wrap environment to Gym standard
    env = GymWrapper(env)
    actor_learning_rate = 0.001
    critic_learning_rate = 0.001
    batch_size = 128
    layer1_size = 256
    layer2_size = 128
    
    agent = Agent(actor_learning_rate=actor_learning_rate, critic_learning_rate=critic_learning_rate, tau=0.005, 
                  input_dims=env.observation_space.shape, env=env, n_actions=env.action_space.shape[0],
                  layer1_size=layer1_size, layer2_size=layer2_size, batch_size=batch_size)

    
    n_games = 3 # Does three steps
    best_score = 0
    episode_identifier = f"0 - actor_learning_rate={actor_learning_rate} critic_learning_rate={critic_learning_rate} layer1_size={layer1_size} layer2_size={layer2_size}"
    
    agent.load_models()

    for i in range(n_games):
        observation = env.reset()
        done = False
        score = 0

        while not done:
            action = agent.choose_action(observation, validation=True)
            next_observation, reward, done, info = env.step(action)
            env.render()
            score += reward
            observation = next_observation
            time.sleep(0.03)

        print(f"Episode: {i} Score: {score}")
