import os
import gym
import random
import numpy as np
import torch as T
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from agent.components.network import ValueNetwork
from torch.utils.tensorboard import SummaryWriter
from replay_buffer import ReplayMemory
import matplotlib.pyplot as plt


class Agent(object):
    def __init__(self, alpha=0.0005, gamma=0.99, eps=1.0, eps_decay=0.995, eps_min=0.01, tau=0.001, max_size=100000,
                 batch_size=64, update_rate=4, n_states=0, n_actions=0, checkpoint_dir="../weigths", **config):
        self.config = config
        self.gamma = gamma
        self.eps = eps
        self.state_shape = self.config["state_shape"]
        self.eps_decay = eps_decay
        self.eps_min = eps_min
        self.tau = tau
        self.batch_size = batch_size
        self.update_rate = update_rate
        self.n_actions = n_actions

        self.device = "cuda" if T.cuda.is_available() else "cpu"

        # Replay memory
        self.memory = ReplayMemory(max_size=max_size, n_states=n_states)

        # V-Network
        self.vnetwork_local = ValueNetwork(state_shape=self.state_shape, n_actions=self.n_actions).to(self.device)
        self.vnetwork_target = ValueNetwork(state_shape=self.state_shape, n_actions=self.n_actions).to(self.device)

        self.counter = 0

    def epsilon_greedy(self, state):
        if np.random.random() > self.eps:
            state = T.tensor([state], dtype=T.float).to(self.vnetwork_local.device)
            actions = self.vnetwork_local.forward(state)
            action = T.argmax(actions).item()
        else:
            action = np.random.choice(self.n_actions)
        return action

    def store_transition(self, state, action, reward, next_state, done):
        self.memory.store_transition(state, action, reward, next_state, done)

    def sample_memory(self):
        states, actions, rewards, next_states, dones = self.memory.sample_memory(self.batch_size)
        t_states = T.tensor(states).to(self.vnetwork_local.device)
        t_actions = T.tensor(actions).to(self.vnetwork_local.device)
        t_rewards = T.tensor(rewards).to(self.vnetwork_local.device)
        t_next_states = T.tensor(next_states).to(self.vnetwork_local.device)
        t_dones = T.tensor(dones).to(self.vnetwork_local.device)
        return t_states, t_actions, t_rewards, t_next_states, t_dones

    def save_models(self):
        print("...saving...")
        self.vnetwork_local.save_checkpoint()
        self.vnetwork_target.save_checkpoint()

    def load_models(self):
        print("...loading...")
        self.vnetwork_local.load_checkpoint()
        self.vnetwork_target.load_checkpoint()

    def learn(self, state, action, reward, next_state, done):
        # Save experience to memory
        self.store_transition(state, action, reward, next_state, done)

        # If not enough memory then skip learning
        if self.memory.memory_counter < self.batch_size:
            return

        # Update target network parameter every update rate
        if self.counter % self.update_rate == 0:
            self.soft_update(self.tau)

        # Take random sampling from memory
        states, actions, rewards, next_states, dones = self.sample_memory()

        # Update action value
        indices = np.arange(self.batch_size)
        q_pred = self.vnetwork_local.forward(states)[indices, actions]
        q_next = self.vnetwork_target.forward(next_states).max(dim=1)[0]
        q_next[dones] = 0.0
        q_target = rewards + self.gamma * q_next
        self.vnetwork_local.optimizer.zero_grad()
        loss = self.vnetwork_local.loss(q_target, q_pred).to(self.vnetwork_local.device)
        loss.backward()
        self.vnetwork_local.optimizer.step()
        self.counter += 1

    def soft_update(self, tau):
        for target_param, local_param in zip(self.vnetwork_target.parameters(), self.vnetwork_local.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)

    def regular_update(self):
        for target_param, local_param in zip(self.vnetwork_target.parameters(), self.vnetwork_local.parameters()):
            target_param.data.copy_(local_param.data + target_param.data)