import os
import math

import torch as T
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# takes in an action and state, judges how well it is
class CriticNetwork(nn.Module):
    def __init__(
        self,
        input_dims,
        n_actions,
        fc1_dims=256,
        fc2_dims=128,
        name="critic",
        checkpoint_dir="temp/td3",
        learning_rate=1e-3,
    ):
        super(CriticNetwork, self).__init__()
        self.input_dims = int(input_dims) if isinstance(input_dims, int) else int(math.prod(input_dims))
        self.fc1_dims = fc1_dims
        self.fc2_dims = fc2_dims
        self.n_actions = n_actions
        self.name = name
        self.checkpoint_dir = checkpoint_dir # checkpoint is the specific point in the training process where the model's parameters are saved. This allows for resuming training or evaluating the model at that specific state.
        self.checkpoint_file = os.path.join(
            self.checkpoint_dir, self.name + "_td3"
        )

       
        self.fc1 = nn.Linear(self.input_dims + n_actions, self.fc1_dims)
        self.fc2 = nn.Linear(self.fc1_dims, self.fc2_dims)  # output is the dimensions 
        self.q1 = nn.Linear(self.fc2_dims, 1)

        # AdamW combining adaptive per-parameter learning rates with decoupled weight decay to train neural networks faster 
        self.optimizer = optim.AdamW(
            self.parameters(), lr=learning_rate, weight_decay=0.05
        )
        self.device = T.device(
            "cuda:0" if T.cuda.is_available() else "cpu"
        )
        print(f"Created Critic Network on device: {self.device}")
        self.to(self.device)

    def forward(self, state, action):
        # Concatenate state and action along the batch dimension.
        action_value = self.fc1(T.cat([state, action], dim=1)) # first layer
        action_value = F.relu(action_value) # activation function 
        action_value = self.fc2(action_value) # second layer 
        action_value = F.relu(action_value)
        q1 = self.q1(action_value)
        return q1

    def save_checkpoint(self):
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        T.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        self.load_state_dict(T.load(self.checkpoint_file, map_location=self.device))

# takes in the state and inputs, outputs an action
class ActorNetwork(nn.Module):
    def __init__(
        self,
        input_dims,
        fc1_dims=256,
        fc2_dims=128,
        learning_rate=1e-3,
        n_actions=2,
        name="actor",
        checkpoint_dir="temp/td3",
    ):
        super(ActorNetwork, self).__init__()
        self.input_dims = int(input_dims) if isinstance(input_dims, int) else int(math.prod(input_dims))
        self.fc1_dims = fc1_dims
        self.fc2_dims = fc2_dims
        self.n_actions = n_actions
        self.name = name
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_file = os.path.join(
            self.checkpoint_dir, self.name + "_td3"
        )

        # Actor takes a state and outputs actions
        self.fc1 = nn.Linear(self.input_dims, self.fc1_dims)
        self.fc2 = nn.Linear(self.fc1_dims, self.fc2_dims)
        self.output = nn.Linear(self.fc2_dims, self.n_actions)


        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        self.device = T.device(
            "cuda:0" if T.cuda.is_available() else "cpu"
        )
        print(f"Created Actor Network on device: {self.device}")
        self.to(self.device)

    def forward(self, state):
        x = self.fc1(state) # layer 1 
        x = F.relu(x)  
        x = self.fc2(x) # layer 2 
        x = F.relu(x)
        x = T.tanh(self.output(x)) # activation function outs -1 to 1
        return x

    def save_checkpoint(self):
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        T.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        self.load_state_dict(T.load(self.checkpoint_file, map_location=self.device))