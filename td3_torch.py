import numpy as np
import torch as T
import torch.nn.functional as F

from buffer import ReplayBuffer
from networks import ActorNetwork, CriticNetwork

# td3 is focused on continous action spaces not discete so taking random actions is not beneficial
class Agent:
    def __init__(self, actor_learning_rate, critic_learning_rate, input_dims,
        tau, env, gamma=0.99, update_actor_interval=2, warmup=1000, n_actions=2,
        max_size=1000000, layer1_size=256, layer2_size=128, batch_size=100, noise=0.1,
    ):
        self.gamma = gamma
        self.tau = tau
        self.max_action = env.action_space.high
        self.min_action = env.action_space.low
        self.memory = ReplayBuffer(max_size, input_dims, n_actions)
        self.batch_size = batch_size
        self.learn_step_counter = 0
        self.time_step = 0
        self.warmup = warmup
        self.n_actions = n_actions
        self.update_actor_iter = update_actor_interval

        # Create networks according to the td3, there are 1 actor and 2 critics 
        self.actor = ActorNetwork(
            input_dims=input_dims,
            fc1_dims=layer1_size,
            fc2_dims=layer2_size,
            n_actions=n_actions,
            name="actor",
            learning_rate=actor_learning_rate,
        )
        self.critic_1 = CriticNetwork(
            input_dims=input_dims,
            n_actions=n_actions,
            fc1_dims=layer1_size,
            fc2_dims=layer2_size,
            name="critic_1",
            learning_rate=critic_learning_rate,
        )
        self.critic_2 = CriticNetwork(
            input_dims=input_dims,
            n_actions=n_actions,
            fc1_dims=layer1_size,
            fc2_dims=layer2_size,
            name="critic_2",
            learning_rate=critic_learning_rate,
        )

        # Create target networks, there are 1 target actor and 2 target critics
        self.target_actor = ActorNetwork(
            input_dims=input_dims,
            fc1_dims=layer1_size,
            fc2_dims=layer2_size,
            n_actions=n_actions,
            name="target_actor",
            learning_rate=actor_learning_rate,
        )
        self.target_critic_1 = CriticNetwork(
            input_dims=input_dims,
            n_actions=n_actions,
            fc1_dims=layer1_size,
            fc2_dims=layer2_size,
            name="target_critic_1",
            learning_rate=critic_learning_rate,
        )
        self.target_critic_2 = CriticNetwork(
            input_dims=input_dims,
            n_actions=n_actions,
            fc1_dims=layer1_size,
            fc2_dims=layer2_size,
            name="target_critic_2",
            learning_rate=critic_learning_rate,
        )

        self.noise = noise
        self.update_network_parameters(tau=1)

    def choose_action(self, observation, validation=False):
        if self.time_step < self.warmup and not validation: # if in training phase and time is less than warmup
            mu = T.tensor( # this helps get the tensor some experience before it starts making decisions
                np.random.normal(scale=self.noise, size=(self.n_actions,)),
                dtype=T.float,
            ).to(self.actor.device)
        else:
            state = T.tensor(observation, dtype=T.float).to(self.actor.device)
            mu = self.actor.forward(state).to(self.actor.device)

        # Create some degree of noise to the action from the actor and clamp it (ensures its within the action space)
        mu_prime = mu + T.tensor(
            np.random.normal(scale=self.noise), dtype=T.float
        ).to(self.actor.device)
        mu_prime = T.clamp(mu_prime, self.min_action, self.max_action)
        self.time_step += 1
        return mu_prime.cpu().detach().numpy()

    def remember(self, state, action, reward, new_state, done):
        self.memory.store_transition(
            state, action, reward, new_state, done
        )

    def learn(self):
        if self.memory.mem_cntr < self.batch_size * 10: # if there is not enough transitions in the memory, return
            return

        state, action, reward, new_state, done = (
            self.memory.sample_buffer(self.batch_size)
        )
        reward = T.tensor(reward, dtype=T.float).to(self.critic_1.device)
        done = T.tensor(done, dtype=T.bool).to(self.critic_1.device)
        new_state = T.tensor(new_state, dtype=T.float).to(
            self.critic_1.device
        )
        state = T.tensor(state, dtype=T.float).to(self.critic_1.device)
        action = T.tensor(action, dtype=T.float).to(self.critic_1.device)

        # using target action in training helps the network explore what it may have not explored
        target_actions = self.target_actor.forward(new_state)
        target_actions = target_actions + T.clamp(
            T.tensor(
                np.random.normal(scale=0.2),
                dtype=T.float,
            ).to(self.critic_1.device),
            -0.5,
            0.5,
        )
        target_actions = T.clamp(
            target_actions, self.min_action, self.max_action
        )

        q1_ = self.target_critic_1.forward(
            new_state, target_actions
        )
        q2_ = self.target_critic_2.forward(
            new_state, target_actions
        )
        q1 = self.critic_1.forward(state, action)
        q2 = self.critic_2.forward(state, action)

        q1_[done] = 0.0
        q2_[done] = 0.0
        q1_ = q1_.view(-1)
        q2_ = q2_.view(-1)

        # takes the min of the target state helps prevents overestimation bias
        critic_value = T.min(q1_, q2_)
        target = reward + self.gamma * critic_value # the self.gamma is the discount factor, this helps the agent to consider future rewards even if its low
        target = target.view(self.batch_size, 1)

        self.critic_1.optimizer.zero_grad()
        self.critic_2.optimizer.zero_grad()
        q1_loss = F.mse_loss(target, q1)
        q2_loss = F.mse_loss(target, q2)
        critic_loss = q1_loss + q2_loss
        critic_loss.backward() # back propgation 
        self.critic_1.optimizer.step()
        self.critic_2.optimizer.step()

        self.learn_step_counter += 1

        # Update the actor network every few iterations, this helps the actor to learn from the critic and improve its policy?
        if self.learn_step_counter % self.update_actor_iter != 0:
            return

        self.actor.optimizer.zero_grad()
        actor_q1_loss = self.critic_1.forward(
            state, self.actor.forward(state) # critics vs the action from actor 
        )
        actor_loss = -T.mean(actor_q1_loss) # find the max through gradient descent 
        actor_loss.backward()
        self.actor.optimizer.step()
        self.update_network_parameters()

    def update_network_parameters(self, tau=None):
        if tau is None:
            tau = self.tau

        actor_params = self.actor.named_parameters()
        critic_1_params = self.critic_1.named_parameters()
        critic_2_params = self.critic_2.named_parameters()
        target_actor_params = self.target_actor.named_parameters()
        target_critic_1_params = self.target_critic_1.named_parameters()
        target_critic_2_params = self.target_critic_2.named_parameters()

        critic_1_state_dict = dict(critic_1_params)
        critic_2_state_dict = dict(critic_2_params)
        actor_state_dict = dict(actor_params)
        target_actor_state_dict = dict(target_actor_params)
        target_critic_1_state_dict = dict(target_critic_1_params)
        target_critic_2_state_dict = dict(target_critic_2_params)

        # Soft updates (Polyak averaging) for target network weights.
        for name in critic_1_state_dict:
            critic_1_state_dict[name] = (
                tau * critic_1_state_dict[name].clone()
                + (1 - tau)
                * target_critic_1_state_dict[name].clone()
            )

        for name in critic_2_state_dict:
            critic_2_state_dict[name] = (
                tau * critic_2_state_dict[name].clone()
                + (1 - tau)
                * target_critic_2_state_dict[name].clone()
            )

        for name in actor_state_dict:
            actor_state_dict[name] = (
                tau * actor_state_dict[name].clone()
                + (1 - tau)
                * target_actor_state_dict[name].clone()
            )

        self.target_critic_1.load_state_dict(critic_1_state_dict)
        self.target_critic_2.load_state_dict(critic_2_state_dict)
        self.target_actor.load_state_dict(actor_state_dict)

    def save_models(self):
        self.actor.save_checkpoint()
        self.critic_1.save_checkpoint()
        self.critic_2.save_checkpoint()
        self.target_actor.save_checkpoint()
        self.target_critic_1.save_checkpoint()
        self.target_critic_2.save_checkpoint()

    def load_models(self):
        self.actor.load_checkpoint()
        self.critic_1.load_checkpoint()
        self.critic_2.load_checkpoint()
        self.target_actor.load_checkpoint()
        self.target_critic_1.load_checkpoint()
        self.target_critic_2.load_checkpoint()