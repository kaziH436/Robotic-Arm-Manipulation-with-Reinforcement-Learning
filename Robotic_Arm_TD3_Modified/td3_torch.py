import numpy as np
import torch as T
import torch.nn.functional as F

from buffer import ReplayBuffer
from networks import ActorNetwork, CriticNetwork

# td3 is focused on continous action spaces not discete so taking random actions is not beneficial
class Agent:
    def __init__(self, actor_learning_rate, critic_learning_rate, input_dims,
        tau, env, gamma=0.99, update_actor_interval=2, warmup=1000, n_actions=2,
        max_size=1000000, layer1_size=256, layer2_size=128, batch_size=100, noise=0.1, checkpoint_dir="temp/td3",
    ):
        self.gamma = gamma
        self.tau = tau
        self.max_action = np.asarray(env.action_space.high, dtype=np.float32)
        self.min_action = np.asarray(env.action_space.low, dtype=np.float32)
        if not (np.allclose(self.max_action, 1) and np.allclose(self.min_action, -1)):
            raise ValueError("This TD3 actor expects normalized [-1, 1] action bounds.")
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
            checkpoint_dir=checkpoint_dir,
            fc1_dims=layer1_size,
            fc2_dims=layer2_size,
            n_actions=n_actions,
            name="actor",
            learning_rate=actor_learning_rate,
        )
        self.critic_1 = CriticNetwork(
            input_dims=input_dims,
            checkpoint_dir=checkpoint_dir,
            n_actions=n_actions,
            fc1_dims=layer1_size,
            fc2_dims=layer2_size,
            name="critic_1",
            learning_rate=critic_learning_rate,
        )
        self.critic_2 = CriticNetwork(
            input_dims=input_dims,
            checkpoint_dir=checkpoint_dir,
            n_actions=n_actions,
            fc1_dims=layer1_size,
            fc2_dims=layer2_size,
            name="critic_2",
            learning_rate=critic_learning_rate,
        )

        # Create target networks, there are 1 target actor and 2 target critics
        self.target_actor = ActorNetwork(
            input_dims=input_dims,
            checkpoint_dir=checkpoint_dir,
            fc1_dims=layer1_size,
            fc2_dims=layer2_size,
            n_actions=n_actions,
            name="target_actor",
            learning_rate=actor_learning_rate,
        )
        self.target_critic_1 = CriticNetwork(
            input_dims=input_dims,
            checkpoint_dir=checkpoint_dir,
            n_actions=n_actions,
            fc1_dims=layer1_size,
            fc2_dims=layer2_size,
            name="target_critic_1",
            learning_rate=critic_learning_rate,
        )
        self.target_critic_2 = CriticNetwork(
            input_dims=input_dims,
            checkpoint_dir=checkpoint_dir,
            n_actions=n_actions,
            fc1_dims=layer1_size,
            fc2_dims=layer2_size,
            name="target_critic_2",
            learning_rate=critic_learning_rate,
        )

        self.noise = noise
        self.update_network_parameters(tau=1)

    def choose_action(self, observation, validation=False):
        if not validation and self.time_step < self.warmup:
            action = np.random.uniform(self.min_action, self.max_action)
        else:
            with T.no_grad():
                state = T.as_tensor(observation, dtype=T.float32,
                                    device=self.actor.device)
                action = self.actor(state).cpu().numpy()
            if not validation:
                action += np.random.normal(0, self.noise, size=self.n_actions)
        if not validation:
            self.time_step += 1
        return np.clip(action, self.min_action, self.max_action).astype(np.float32)

    def remember(self, state, action, reward, new_state, done):
        self.memory.store_transition(
            state, action, reward, new_state, done
        )

    def learn(self):
        if self.memory.mem_cntr < min(self.batch_size * 10, self.memory.mem_size): # if there is not enough transitions in the memory, return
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

        # Independent target-policy noise for each sample and action.
        with T.no_grad():
            target_actions = self.target_actor(new_state)
            smoothing = (T.randn_like(target_actions) * 0.2).clamp(-0.5, 0.5)
            target_actions = (target_actions + smoothing).clamp(-1.0, 1.0)
            q1_ = self.target_critic_1(new_state, target_actions).view(-1)
            q2_ = self.target_critic_2(new_state, target_actions).view(-1)
            target = reward + self.gamma * T.minimum(q1_, q2_) * (~done).float()
            target = target.view(-1, 1)

        q1 = self.critic_1(state, action)
        q2 = self.critic_2(state, action)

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

        for parameter in self.critic_1.parameters():
            parameter.requires_grad_(False)
        self.actor.optimizer.zero_grad()
        actor_q1_loss = self.critic_1.forward(
            state, self.actor.forward(state) # critics vs the action from actor 
        )
        actor_loss = -T.mean(actor_q1_loss) # find the max through gradient descent 
        actor_loss.backward()
        self.actor.optimizer.step()
        for parameter in self.critic_1.parameters():
            parameter.requires_grad_(True)
        self.update_network_parameters()

    @T.no_grad()
    def update_network_parameters(self, tau=None):
        tau = self.tau if tau is None else tau
        for online, target in (
            (self.actor, self.target_actor),
            (self.critic_1, self.target_critic_1),
            (self.critic_2, self.target_critic_2),
        ):
            for p, target_p in zip(online.parameters(), target.parameters()):
                target_p.mul_(1 - tau).add_(p, alpha=tau)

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