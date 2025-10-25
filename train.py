import os
import errno
import time
from typing import Dict, List, Tuple
import hydra
import numpy as np
import torch
import gym
from mtrl.agent import utils as agent_utils
from mtrl.env import builder as env_builder
from mtrl.env.types import EnvType
from env.vec_env import VecEnv, env  # type: ignore
from environment.experiment import experiment
from utils.types import ConfigType, EnvMetaDataType, EnvsDictType, ListConfigType
from logger import CRL_Metrics
from utils import utils

def run(self):
    """
    Run the experiment under crl setting.
    """
    exp_config = self.config.experiment
    assert exp_config.training_mode in ['crl_queue', 'crl_expand'], \
        'incorrect training_mode for crl training.'
    # env = env instance
    env = self.envs["train"]
    ########################
    ### start train loop ###
    ########################
    global_step = 0
    episode_num = 0
    global_episode = 0
    best_reward = {}
    t0 = time.time()

    env = gym.make('ImitationLearning-v1')

    # set up each subtask
    crl_obs = env.reset()
    # change action space if needed
    action_space = env.action_space
    
    success = 0.0
    max_episode_reward = float('-inf')
    total_reward = 0
    episode_step = 0
    episode_reward = 0
    done = False
    info = {}
    episode = 0
    episode_timesteps = 0
    best_reward = float('-inf')

    self.logger.log_text('train/subtask_name', env.current_env_name)
    print('is replay buffer reset: ', self.replay_buffer.is_empty())
    print(f'buffer content: {self.replay_buffer.idx}')
    start_time = time.time()

    # start subtask training
    ########################
    for step in range(exp_config.num_train_steps):
        # Perform logging & Evaluation after every episode
        if step % 1000 == 0:
            if step > 0:
                # log avg total success rate
                self.logger.log("train/success", success, global_step)
                # log individual success rate & reward & index
                self.logger.log(
                    f"train/success",
                    success,
                    global_step,
                )
                self.logger.log(
                    f"train/episode_reward",
                    episode_reward,
                    global_step,
                )
                self.logger.log(
                    f"train/max_episode_reward",
                    max_episode_reward,
                    global_step,
                )
                # log time cost
                self.logger.log(
                    "train/duration",
                    time.time() - start_time,
                    global_step,
                    tb_log=False)

                start_time = time.time()
                self.logger.dump(global_step)  # dump to file & console
            episode += 1
            global_episode += 1

            self.logger.log("train/episode", global_episode, global_step, tb_log=False)
            # reset log metrics
            episode_reward = 0
            success = 0
            max_episode_reward = max_episode_reward

        # interactive with the envs
        if step < exp_config.init_steps:
            # warmup steps
            action = np.asarray(
                [action_space.sample() for _ in range(env.current_env_num)]
            )  # (num_envs, action_dim)

        else:
            with agent_utils.eval_mode(self.agent):
                train_mode = env.set_train_mode()
                # multitask_obs = {"env_obs": obs, "task_obs": env_indices}
                action = self.agent.sample_action(
                    multitask_obs=crl_obs,
                    modes=[train_mode, ],
                )  # (num_envs, action_dim)

        # run training update (by default each step update 1 time)
        if step >= exp_config.init_steps:
            num_updates = (
                exp_config.init_steps if step == exp_config.init_steps else 1
            )
            for _ in range(num_updates):
                self.agent.update(self.replay_buffer,
                                  self.logger,
                                  global_step,  # step,
                                  global_step=global_step,
                                  local_step=step,
                                  task_name_to_idx=self.task_name_to_idx,
                                  )  # used for evaluation

        # Interaction with envs
        next_obs, reward, done, info = env.step(action)
        total_reward += reward
        print('----------------------------------------------------------------------------------------------')
        print(f"Global step: {global_step} Episode: {episode_num} Step: {episode_timesteps} "
              f" Reward: {reward:.5f}  --  Wallclk T: {int(time.time() - t0)} sec")
        print('----------------------------------------------------------------------------------------------')

        if self.should_reset_env_manually:
            # if (episode_step[0] + 1) % self.max_episode_steps == 0:
            if done:
                next_obs = env.reset()
                episode_timesteps = 0
                episode_num += 1
                success += np.asarray([x['log'] for x in info])  # accumulative value

                print('----------------------------------------------------------------------------------------------------')
                print(f"Episode: {episode_num} Total reward: {total_reward:.5f}  --  Wallclk T: {int(time.time() - t0)} sec")
                print('----------------------------------------------------------------------------------------------------')

                max_episode_reward = max(total_reward, max_episode_reward)  # max nparray
        episode_reward += reward

        # allow infinite bootstrap
        done_bool = (
            0 if done
            else float(done)
        )
        # add each separate env data into buffer
        self.replay_buffer.add(
            crl_obs,
            action,
            reward,
            next_obs,
            done_bool
        )
        crl_obs = next_obs  # reassign observation
        episode_timesteps += 1
        episode_step += 1
        global_step += 1

        avg_reward = total_reward / episode_timesteps
        if best_reward <= avg_reward:
            best_reward = avg_reward
            self.agent.save(
                self.model_dir,
                # retain_last_n=exp_config.save.model.retain_last_n,
                retain_last_n=-1,
            )
    #######################################################
    ############## end of subtask training ################
    #######################################################

    if exp_config.save.buffer.should_save:
        self.replay_buffer.save(
            self.buffer_dir,
            size_per_chunk=exp_config.save.buffer.size_per_chunk,
            num_samples_to_save=exp_config.save.buffer.num_samples_to_save,
        )
    self.replay_buffer.delete_from_filesystem(self.buffer_dir)
    # self.close_envs()
    self.logger.tb_writer.close()
    self.crl_metrics.to_csv()
    print('====== Training finished ======')


def collect_trajectory(self, vec_env: VecEnv, num_steps: int) -> None:
    multitask_obs = vec_env.reset()
    env_indices = multitask_obs["task_obs"]
    episode_reward, episode_step, done = [
        np.full(shape=vec_env.num_envs, fill_value=fill_value)
        for fill_value in [0.0, 0, True]
    ]  # (num_envs, 1)

    for _ in range(num_steps):
        with agent_utils.eval_mode(self.agent):
            action = self.agent.sample_action(
                multitask_obs=multitask_obs, mode="train"
            )  # (num_envs, action_dim)
        next_multitask_obs, reward, done, info = vec_env.step(action)
        if self.should_reset_env_manually:
            if (episode_step[0] + 1) % self.max_episode_steps == 0:
                # we do a +2 because we started the counting from 0 and episode_step is incremented after updating the buffer
                next_multitask_obs = vec_env.reset()
        episode_reward += reward

        # allow infinite bootstrap
        for index, env_index in enumerate(env_indices):
            done_bool = (
                0
                if episode_step[index] + 1 == self.max_episode_steps
                else float(done[index])
            )
            self.replay_buffer.add(
                multitask_obs["env_obs"][index],
                action[index],
                reward[index],
                next_multitask_obs["env_obs"][index],
                done_bool,
                env_index=env_index,
            )

        multitask_obs = next_multitask_obs
        episode_step += 1