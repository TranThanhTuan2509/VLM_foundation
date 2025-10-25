# Implementation based on Denis Yarats' implementation of [SAC](https://github.com/denisyarats/pytorch_sac).
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple
import hydra
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agent import utils as agent_utils
from agent.abstract import Agent as AbstractAgent
from agent.ds.mt_obs import MTObs
from agent.ds.task_info import TaskInfo
from agent.components import encoder, moe_layer
from agent.components.encoder import Alpha_net
from logger import Logger
from mtrl.replay_buffer import ReplayBuffer, ReplayBufferSample
from utils.types import ConfigType, ModelType, ParameterType, TensorType
from agent.components.bnp_model import BNPModel


class Agent(AbstractAgent):
    """LEGION algorithm.
    Interactive with Experiment(environment) through act() & update() API
    sample_action(): get observation of env, sample action (pi) using current policy (train mode)
    select_action(): get observation of env, select best action (mu) using current policy (eval mode)
    update(): get batch from replay buffer, update critic, actor, alpha, encoder parameters etc.
    """

    def __init__(
            self,
            env_obs_shape: List[int],
            action_shape: List[int],
            action_range: Tuple[int, int],
            device: torch.device,

            encoder_cfg: ConfigType,
            # decoder_cfg:ConfigType,

            actor_cfg: ConfigType,  # conti.._actor.yaml
            critic_cfg: ConfigType,  # conti.._critic.yaml

            encoder_optimizer_cfg: ConfigType,

            alpha_optimizer_cfg: ConfigType,
            actor_optimizer_cfg: ConfigType,
            critic_optimizer_cfg: ConfigType,
            multitask_cfg: ConfigType,  # conti.._multitask.yaml
            discount: float,
            init_temperature: float,
            actor_update_freq: int,
            critic_tau: float,
            critic_target_update_freq: int,
            encoder_tau: float,  # 0.05
            loss_reduction: str = "mean",
            cfg_to_load_model: Optional[ConfigType] = None,
            should_complete_init: bool = True,
    ):
        key = "type_to_select"
        if key in encoder_cfg:
            encoder_type_to_select = encoder_cfg[key]
            self.encoder_cfg = encoder_cfg[encoder_type_to_select]
        super().__init__(
            env_obs_shape=env_obs_shape,
            action_shape=action_shape,
            action_range=action_range,
            multitask_cfg=multitask_cfg,
            device=device,
        )

        self.critic_cfg = critic_cfg
        self.env_obs_shape = env_obs_shape
        self.action_shape = action_shape
        self.encoder_optimizer_cfg = encoder_optimizer_cfg
        self.actor_optimizer_cfg = actor_optimizer_cfg
        self.critic_optimizer_cfg = critic_optimizer_cfg
        self.alpha_optimizer_cfg = alpha_optimizer_cfg

        # use context metadata
        self.should_use_task_encoder = multitask_cfg.should_use_task_encoder
        self.should_use_dpmm = multitask_cfg.should_use_dpmm
        self.kl_div_update_freq = multitask_cfg.dpmm_cfg.kl_div_update_freq
        self.discount = discount
        self.critic_tau = critic_tau
        self.actor_update_freq = actor_update_freq  # 1
        self.critic_target_update_freq = critic_target_update_freq  # 1

        # VAE Encoder
        if self.encoder_cfg.type == 'vae':
            self.encoder = hydra.utils.instantiate(
                self.encoder_cfg, env_obs_shape=env_obs_shape
            ).to(self.device)
        else:
            # CARE
            self.encoder = self._make_encoder(
                env_obs_shape=env_obs_shape,
                encoder_cfg=self.encoder_cfg,
                multitask_cfg=multitask_cfg,
            ).to(self.device)

        self.encoder.apply(agent_utils.weight_init)
        ####################################################

        # SAC Policy
        self.actor = hydra.utils.instantiate(
            actor_cfg, env_obs_shape=env_obs_shape, action_shape=action_shape
        ).to(self.device)
        # SAC Critic
        self.critic = hydra.utils.instantiate(
            critic_cfg, env_obs_shape=env_obs_shape, action_shape=action_shape
        ).to(self.device)
        # SAC Target Critic
        self.critic_target = hydra.utils.instantiate(
            critic_cfg, env_obs_shape=env_obs_shape, action_shape=action_shape
        ).to(self.device)
        # TODO: change to shared alpha net or single alpha
        if self.multitask_cfg.should_use_disentangled_alpha:
            self.log_alpha = torch.nn.Parameter(
                torch.tensor(
                    [
                        np.log(init_temperature, dtype=np.float32)
                        for _ in range(self.num_envs)
                    ]
                ).to(self.device)
            )
        else:
            #################################################################################
            self.log_alpha = Alpha_net(input_dim=self.encoder_cfg.latent_dim).to(self.device)
            self.log_alpha.apply(agent_utils.weight_init)
            #################################################################################

        self.target_entropy = -np.prod(action_shape)

        self._components = {
            "encoder": self.encoder,
            "actor": self.actor,
            "critic": self.critic,
            "critic_target": self.critic_target,
            "log_alpha": self.log_alpha,  # type: ignore[dict-item]
        }

        # optimizers
        if self.encoder_cfg.type == 'vae':
            self.encoder_optimizer = hydra.utils.instantiate(
                encoder_optimizer_cfg, params=self.get_parameters(name="encoder")
            )
        self.actor_optimizer = hydra.utils.instantiate(
            actor_optimizer_cfg, params=self.get_parameters(name="actor")
        )
        self.critic_optimizer = hydra.utils.instantiate(
            critic_optimizer_cfg, params=self.get_parameters(name="critic")
        )
        self.log_alpha_optimizer = hydra.utils.instantiate(
            alpha_optimizer_cfg, params=self.get_parameters(name="log_alpha")
        )

        if loss_reduction not in ["mean", "none"]:
            raise ValueError(
                f"{loss_reduction} is not a supported value for `loss_reduction`."
            )
        self.loss_reduction = loss_reduction  # mean

        ##########################################################################
        self.reconstruction_loss_context = nn.MSELoss(reduction='sum').to(self.device)
        ##########################################################################

        if self.encoder_cfg.type == 'vae':
            self._optimizers = {
                "encoder": self.encoder_optimizer,
                "actor": self.actor_optimizer,
                "critic": self.critic_optimizer,
                "log_alpha": self.log_alpha_optimizer,
            }
        else:
            self._optimizers = {
                "actor": self.actor_optimizer,
                "critic": self.critic_optimizer,
                "log_alpha": self.log_alpha_optimizer,
            }

        ################################################
        ########### Metadata Context Encoder ###########
        ################################################
        if self.should_use_task_encoder:
            self.task_encoder = hydra.utils.instantiate(
                self.multitask_cfg.task_encoder_cfg.model_cfg,
            ).to(self.device)  # components.task_encoder.TaskEncoder
            name = "task_encoder"
            self._components[name] = self.task_encoder

        if should_complete_init:
            self.complete_init(cfg_to_load_model=cfg_to_load_model)

    #############################################################################

    def complete_init(self, cfg_to_load_model: Optional[ConfigType]):
        if cfg_to_load_model:
            self.load(**cfg_to_load_model)

        self.critic_target.load_state_dict(self.critic.state_dict())

        # tie encoders between actor and critic
        # self.actor.encoder.copy_conv_weights_from(self.critic.encoder)
        self.train()

    def train(self, training: bool = True) -> None:
        self.training = training
        for name, component in self._components.items():
            if name != "log_alpha":
                component.train(training)

    def _make_encoder(
            self,
            env_obs_shape: List[int],
            encoder_cfg: ConfigType,
            multitask_cfg: ConfigType,
    ) -> encoder.Encoder:
        """Make the encoder.

        Args:
            env_obs_shape (List[int]):
            encoder_cfg (ConfigType):
            multitask_cfg (ConfigType):

        Returns:
            encoder.Encoder: encoder
        """
        return encoder.make_encoder(
            env_obs_shape=env_obs_shape,
            encoder_cfg=encoder_cfg,
            multitask_cfg=multitask_cfg,
        )

    def encode(self, mtobs, batch: ReplayBufferSample = None,
               should_reconst: bool = False, detach_encoder: bool = False) -> TensorType:
        '''
        encoding from VAE to get latent encoding z, check whether to combine with context encoding
        '''
        # env obs encoding
        if self.encoder_cfg.type == 'vae':
            # latent_encoding, latent_mu, latent_log_var = self.encoder(mtobs=mtobs, detach=detach_encoder)
            # return torch.cat((latent_encoding, context_encoding), dim=1), latent_mu, latent_log_var
            # mode 2: use context encoding as part of input of vae encoder
            latent_encoding, latent_mu, latent_log_var, reconstruction = self.encoder(
                mtobs=mtobs, batch=batch, should_reconst=should_reconst, detach=detach_encoder)
            return latent_encoding, latent_mu, latent_log_var, reconstruction
        else:
            # CARE
            task_info = mtobs.task_info
            context_encoding = task_info.encoding
            latent_encoding = self.encoder(mtobs=mtobs, detach=detach_encoder)
            return torch.cat((latent_encoding, context_encoding), dim=1), [], [], []

    def get_alpha(self, env_index: TensorType, latent_obs: TensorType = None) -> TensorType:
        """Get the alpha value for the given environments.

        Args:
            env_index (TensorType): environment index.

        Returns:
            TensorType: alpha values.
        """
        if self.multitask_cfg.should_use_disentangled_alpha:
            return self.log_alpha[env_index].exp()
        else:
            # return self.log_alpha[0].exp()
            #######################################
            return self.log_alpha(latent_obs).exp()
            #######################################

    def get_task_encoding(
            self, env_index: TensorType, modes: List[str], disable_grad: bool
    ) -> TensorType:
        """Get the Metadata context task encoding for the different environments.

        Args:hydra.utils.instantiate(
            env_index (TensorType): environment index.
            modes (List[str]):
            disable_grad (bool): should disable tracking gradient.

        Returns:
            TensorType: task encodings.
        """
        if disable_grad:
            with torch.no_grad():
                return self.task_encoder(env_index.to(self.device))
        return self.task_encoder(
            env_index.to(self.device))  # Calls task encoder to produce 768-dimensional task embedding.

    def act(
            self,
            multitask_obs,
            # obs, env_index: TensorType,
            modes: List[str],
            sample: bool,
    ) -> np.ndarray:
        """Select/sample the action to perform.

        Args:
            multitask_obs (ObsType): Observation from the multitask environment.
            mode (List[str]): mode in which to select the action.
            sample (bool): sample (if `True`) or select (if `False`) an action.

        Returns:
            np.ndarray: selected/sample action.

        """
        env_obs = multitask_obs["env_obs"]
        env_index = multitask_obs["task_obs"]
        env_index = env_index.to(self.device, non_blocking=True)

        with torch.no_grad():
            if self.should_use_task_encoder:
                task_encoding = self.get_task_encoding(
                    env_index=env_index, modes=modes, disable_grad=True
                )  # 768-dimensional vector
            else:
                task_encoding = None  # type: ignore[assignment]
            task_info = self.get_task_info(
                task_encoding=task_encoding, component_name="", env_index=env_index
            )
            obs = env_obs.float().to(self.device)  # state from env

            if len(obs.shape) == 1 or len(obs.shape) == 3:
                obs = obs.unsqueeze(0)  # Make a batch
            mtobs = MTObs(env_obs=obs, task_obs=env_index, task_info=task_info)  # groups together three things
            ##################################################
            # TODO modify to add vae encoder
            encoding, _, _, _ = self.encode(mtobs=mtobs, detach_encoder=True)
            mu, pi, _, _ = self.actor(mtobs=mtobs, latent_obs=encoding)
            ##################################################
            if sample:
                action = pi
            else:
                action = mu
            action = action.clamp(*self.action_range)
            # assert action.ndim == 2 and action.shape[0] == 1
            return action.detach().cpu().numpy()

    def select_action(self, multitask_obs, modes: List[str]) -> np.ndarray:
        '''
        used in eval mode
        '''
        return self.act(multitask_obs=multitask_obs, modes=modes, sample=False)

    def sample_action(self, multitask_obs, modes: List[str]) -> np.ndarray:
        '''
        used in training mode
        '''
        return self.act(multitask_obs=multitask_obs, modes=modes, sample=True)

    def _compute_gradient(
            self,
            loss: TensorType,
            parameters: List[ParameterType],
            step: int,
            component_names: List[str],
            retain_graph: bool = False,
    ):
        """Method to override the gradient computation.

            Useful for algorithms like PCGrad and GradNorm.

        Args:
            loss (TensorType):
            parameters (List[ParameterType]):
            step (int): step for tracking the training of the agent.
            component_names (List[str]):
            retain_graph (bool, optional): if it should retain graph. Defaults to False.
        """
        loss.backward(retain_graph=retain_graph)

    def _get_target_V(
            self, batch: ReplayBufferSample, task_info: TaskInfo
    ) -> TensorType:
        """Compute the target values.

        Args:
            batch (ReplayBufferSample): batch from the replay buffer.
            task_info (TaskInfo): task_info object.

        Returns:
            TensorType: target values.
        """
        mtobs = MTObs(env_obs=batch.next_env_obs, task_obs=None, task_info=task_info)
        encoding, _, _, _ = self.encode(mtobs=mtobs, detach_encoder=True)
        _, policy_action, log_pi, _ = self.actor(mtobs=mtobs, latent_obs=encoding)
        target_Q1, target_Q2 = self.critic_target(mtobs=mtobs, latent_obs=encoding, action=policy_action)
        return (
                torch.min(target_Q1, target_Q2)
                - self.get_alpha(env_index=batch.task_obs, latent_obs=encoding).detach() * log_pi
        )

    def get_critic_loss(self, batch: ReplayBufferSample, task_info: TaskInfo):

        with torch.no_grad():
            target_V = self._get_target_V(batch=batch, task_info=task_info)
            target_Q = batch.reward + (batch.not_done * self.discount * target_V)

        # get current Q estimates
        mtobs = MTObs(env_obs=batch.env_obs, task_obs=None, task_info=task_info)
        encoding, _, _, _ = self.encode(mtobs=mtobs, detach_encoder=True)
        current_Q1, current_Q2 = self.critic(
            mtobs=mtobs,
            latent_obs=encoding,
            action=batch.action,
            detach_encoder=False,
        )
        # mean loss
        critic_loss = F.mse_loss(
            current_Q1, target_Q, reduction=self.loss_reduction
        ) + F.mse_loss(current_Q2, target_Q, reduction=self.loss_reduction)

        return critic_loss

    def get_policy_alpha_loss(self, batch: ReplayBufferSample, task_info: TaskInfo):

        mtobs = MTObs(
            env_obs=batch.env_obs,
            task_obs=None,
            task_info=task_info,
        )
        encoding, _, _, _ = self.encode(mtobs=mtobs, detach_encoder=True)  # encoding.detach()
        _, pi, log_pi, log_std = self.actor(mtobs=mtobs, latent_obs=encoding)
        actor_Q1, actor_Q2 = self.critic(mtobs=mtobs, latent_obs=encoding, action=pi)

        actor_Q = torch.min(actor_Q1, actor_Q2)

        if self.loss_reduction == "mean":

            policy_loss = (
                    self.get_alpha(batch.task_obs, encoding).detach() * log_pi - actor_Q
            ).mean()
            alpha_loss = (
                    self.get_alpha(batch.task_obs, encoding)
                    * (-log_pi - self.target_entropy).detach()
            ).mean()

        elif self.loss_reduction == "none":

            policy_loss = self.get_alpha(batch.task_obs, encoding).detach() * log_pi - actor_Q
            alpha_loss = (self.get_alpha(batch.task_obs, encoding) * (-log_pi - self.target_entropy).detach())

        else:
            raise NotImplementedError(
                'unable to compute policy loss, unsupported loss_reduction type: {}'.format(self.loss_reduction))

        return policy_loss, alpha_loss

    def kl_divergence(self, latent_obs, mu_q, log_var_q):
        '''
        return the KL divergence D_kl(q||p), if bnp_model not exists, then calculate D_kl(q||N(0,I))
        Input:
            latent_obs: latent encoding from encoder, concat with context encoding
            mu_q: mean vector of latent encoding
            log_var_q: log variance vector of latent encoding

        Output:
            KL divergence value between 2 gaussian distributions KL(q(z|s)||p(z))
        '''
        assert not torch.isnan(mu_q).any(), mu_q
        assert not torch.isnan(log_var_q).any(), log_var_q
        assert not torch.isnan(latent_obs).any(), latent_obs

        kld_loss = torch.mean(-0.5 * torch.sum(1 + log_var_q - mu_q ** 2 - log_var_q.exp(),
                                                   dim=1), dim=0).to(self.device)

        return kld_loss

    def update_critic(
            self,
            # critic_loss,
            batch: ReplayBufferSample,
            task_info: TaskInfo,
            logger: Logger,
            step: int,
            kwargs_to_compute_gradient: Dict[str, Any],
            **kwargs
    ) -> None:
        """Update the critic component.

        Args:
            batch (ReplayBufferSample): batch from the replay buffer.
            task_info (TaskInfo): task_info object.
            logger ([Logger]): logger object.
            step (int): step for tracking the training of the agent.
            kwargs_to_compute_gradient (Dict[str, Any]):

        """

        critic_loss = self.get_critic_loss(batch=batch, task_info=task_info)

        loss_to_log = critic_loss
        if self.loss_reduction == "none":
            loss_to_log = loss_to_log.mean()

        logger.log("train/critic_loss", loss_to_log, step, tb_log=kwargs['tb_log'])

        # if loss_to_log > 1e9:
        #     warnings.warn("critic_loss = {} is too high. Stopping training.".format(loss_to_log))

        component_names = ["critic"]
        parameters: List[ParameterType] = []
        for name in component_names:
            self._optimizers[name].zero_grad()
            parameters += self.get_parameters(name)
        if task_info.compute_grad:
            component_names.append("task_encoder")
            kwargs_to_compute_gradient["retain_graph"] = True
            parameters += self.get_parameters("task_encoder")

        # critic loss backward
        self._compute_gradient(
            loss=critic_loss,
            parameters=parameters,  # critic + task encoder
            step=step,
            component_names=component_names,
            **kwargs_to_compute_gradient,
        )
        # Optimize the critic
        self.critic_optimizer.step()

    def update_actor_and_alpha(
            self,
            batch: ReplayBufferSample,
            task_info: TaskInfo,
            logger: Logger,
            step: int,
            kwargs_to_compute_gradient: Dict[str, Any],
            **kwargs
    ) -> None:
        """Update the actor and alpha component.

        Args:
            batch (ReplayBufferSample): batch from the replay buffer.
            task_info (TaskInfo): task_info object.
            logger ([Logger]): logger object.
            step (int): step for tracking the training of the agent.
            kwargs_to_compute_gradient (Dict[str, Any]):

        """

        # detached context encoder, so we don't update it with the actor loss
        mtobs = MTObs(
            env_obs=batch.env_obs,
            task_obs=None,
            task_info=task_info,  # encoding.detach()
        )
        # policy loss
        ###################################################################################
        encoding, _, _, _ = self.encode(mtobs=mtobs, detach_encoder=True)
        _, pi, log_pi, log_std = self.actor(mtobs=mtobs, latent_obs=encoding)
        actor_Q1, actor_Q2 = self.critic(mtobs=mtobs, latent_obs=encoding, action=pi)
        ###################################################################################

        actor_Q = torch.min(actor_Q1, actor_Q2)

        if self.loss_reduction == "mean":
            actor_loss = (
                    self.get_alpha(batch.task_obs, encoding).detach() * log_pi - actor_Q
            ).mean()
            logger.log("train/actor_loss", actor_loss, step, tb_log=kwargs['tb_log'])

        elif self.loss_reduction == "none":
            actor_loss = self.get_alpha(batch.task_obs, encoding).detach() * log_pi - actor_Q
            logger.log("train/actor_loss", actor_loss.mean(), step, tb_log=kwargs['tb_log'])

        component_names = ["actor"]
        parameters: List[ParameterType] = []
        for name in component_names:
            self._optimizers[name].zero_grad()
            parameters += self.get_parameters(name)
        if task_info.compute_grad:  # False
            component_names.append("task_encoder")
            kwargs_to_compute_gradient["retain_graph"] = True
            parameters += self.get_parameters("task_encoder")
        # actor loss backward
        self._compute_gradient(
            loss=actor_loss,
            parameters=parameters,
            step=step,
            component_names=component_names,
            **kwargs_to_compute_gradient,
        )
        self.actor_optimizer.step()

        # alpha loss
        self.log_alpha_optimizer.zero_grad()

        if self.loss_reduction == "mean":
            alpha_loss = (
                    self.get_alpha(batch.task_obs, encoding)
                    * (-log_pi - self.target_entropy).detach()
            ).mean()
            logger.log("train/alpha_loss", alpha_loss, step, tb_log=kwargs['tb_log'])
        elif self.loss_reduction == "none":
            alpha_loss = (
                    self.get_alpha(batch.task_obs, encoding)
                    * (-log_pi - self.target_entropy).detach()
            )
            logger.log("train/alpha_loss", alpha_loss.mean(), step, tb_log=kwargs["tb_log"])
        # breakpoint()
        # logger.log("train/alpha_value", self.get_alpha(batch.task_obs, encoding), step)
        ########################################################
        if not self.multitask_cfg.should_use_disentangled_alpha:
            kwargs_to_compute_gradient["retain_graph"] = True
        ########################################################
        self._compute_gradient(
            loss=alpha_loss,
            parameters=self.get_parameters(name="log_alpha"),
            step=step,
            component_names=["log_alpha"],
            **kwargs_to_compute_gradient,
        )
        self.log_alpha_optimizer.step()

    def get_task_info(
            self, task_encoding: TensorType, component_name: str) -> TaskInfo:
        """Encode task encoding into task info.

        Args:
            task_encoding (TensorType): encoding of the task.
            component_name (str): name of the component.

        Returns:
            TaskInfo: TaskInfo object.
        """
        if self.should_use_task_encoder:
            # critic, task_encoder, encoder
            if component_name in self.multitask_cfg.task_encoder_cfg.losses_to_train:
                task_info = TaskInfo(
                    encoding=task_encoding, compute_grad=True
                )
            else:  # actor
                task_info = TaskInfo(
                    encoding=task_encoding.detach(),
                    compute_grad=False
                )
        else:
            task_info = TaskInfo(
                encoding=task_encoding, compute_grad=False
            )
        return task_info

    def update_vae(self,
                   batch: ReplayBufferSample,
                   task_info: TaskInfo,
                   logger: Logger,
                   step: int,
                   kwargs_to_compute_gradient: Optional[Dict[str, Any]] = None,
                   *args,
                   **kwargs, ):

        # update VAE using information bottleneck via DPMixture Model
        mtobs = MTObs(env_obs=batch.env_obs, task_obs=batch.task_obs, task_info=task_info)
        latent_variable, latent_mu, latent_log_var, reconst = self.encode(
            mtobs=mtobs, batch=batch, should_reconst=True)

        # update the VAE according to the frequence
        if (step + 1) % self.kl_div_update_freq == 0:
            # 1. KL Divergence
            kld_loss = self.kl_divergence(latent_obs=latent_variable, mu_q=latent_mu, log_var_q=latent_log_var)

            # 2. reconstruction loss
            # reconstruction_loss = self.reconstruction_loss(reconstruction, task_info.encoding)
            state_loss = torch.mean((batch.next_env_obs - reconst['next_obs']) ** 2, dim=[-2, -1])
            # reward_loss = torch.mean((batch.reward - reconst['reward']) ** 2, dim=[-2, -1])
            context_loss = self.reconstruction_loss_context(reconst['context'], mtobs.task_info.encoding)

            # 3. total VAE loss E[ logP(x|z) - beta * KL[q(z)|p(z)] ]
            # vae_loss = reconstruction_loss + self.beta_kl_z * kld_loss
            # vae_loss = state_loss + reward_loss + context_loss + self.beta_kl_z * kld_loss
            # vae_loss = state_loss + context_loss + self.beta_kl_z * kld_loss

            vae_loss = 0.5 * state_loss + context_loss + self.beta_kl_z * kld_loss

            # 4. backpropargation
            self.encoder_optimizer.zero_grad()
            vae_loss.backward()
            self.encoder_optimizer.step()
            # ELBO objective (only for logging)
            vae_loss_to_log = vae_loss
            logger.log("train/vae_loss", vae_loss_to_log, step, tb_log=kwargs['tb_log'])

        return latent_variable

    def update(
            self,
            replay_buffer: ReplayBuffer,
            logger: Logger,
            step: int,  # global step
            kwargs_to_compute_gradient: Optional[Dict[str, Any]] = None,
            buffer_index_to_sample: Optional[np.ndarray] = None,
            *args,
            **kwargs,
    ) -> np.ndarray:
        """Update the agent.

        Args:
            replay_buffer (ReplayBuffer): replay buffer to sample the data.
            logger (Logger): logger for logging.
            step (int): step for tracking the training progress.
            kwargs_to_compute_gradient (Optional[Dict[str, Any]], optional): Defaults
                to None.
            buffer_index_to_sample (Optional[np.ndarray], optional): if this parameter
                is specified, use these indices instead of sampling from the replay
                buffer. If this is set to `None`, sample from the replay buffer.
                buffer_index_to_sample Defaults to None.

        Returns:
            np.ndarray: index sampled (from the replay buffer) to train the model. If
                buffer_index_to_sample is not set to None, return buffer_index_to_sample.

        """
        # get global step & local step
        try:
            global_step = kwargs['global_step']
            local_step = kwargs['local_step']
        except:
            global_step = local_step = step

        if kwargs_to_compute_gradient is None:
            kwargs_to_compute_gradient = {}

        if buffer_index_to_sample is None:
            batch = replay_buffer.sample()
        else:
            batch = replay_buffer.sample(buffer_index_to_sample)

        # self.encoder_optimizer.zero_grad()

        if self.should_use_task_encoder:
            # self.task_encoder_optimizer.zero_grad()
            task_encoding = self.get_task_encoding(
                env_index=batch.task_obs.squeeze(1),
                disable_grad=False,
                modes=["train"],
            )
        else:
            task_encoding = None  # type: ignore[assignment]

        task_info = self.get_task_info(
            task_encoding=task_encoding,
            component_name="critic"
        )

        if self.encoder_cfg.type in ['vae']:
            _ = self.update_vae(
                batch, task_info,
                logger,
                step=global_step,
                kwargs_to_compute_gradient=kwargs_to_compute_gradient,
                tb_log=True if local_step != 1500 else False
            )

        # update critic
        self.update_critic(
            batch=batch,
            task_info=task_info,
            logger=logger,
            step=global_step,
            kwargs_to_compute_gradient=deepcopy(kwargs_to_compute_gradient),
            tb_log=True if local_step != 1500 else False
        )

        # update actor & alpha
        if step % self.actor_update_freq == 0:
            task_info = self.get_task_info(
                task_encoding=task_encoding,
                component_name="actor"  # compute_grad=False, task_encoding.detach()
            )
            self.update_actor_and_alpha(
                batch=batch,
                task_info=task_info,
                logger=logger,
                step=global_step,
                kwargs_to_compute_gradient=deepcopy(kwargs_to_compute_gradient),
                tb_log=True if local_step != 1500 else False
            )
        # update target critic (soft update)
        if local_step % self.critic_target_update_freq == 0:
            agent_utils.soft_update_params(
                self.critic.Q1, self.critic_target.Q1, self.critic_tau
            )
            agent_utils.soft_update_params(
                self.critic.Q2, self.critic_target.Q2, self.critic_tau
            )

        ############################################################################
        return batch.buffer_index

    def get_parameters(self, name: str) -> List[torch.nn.parameter.Parameter]:
        """Get parameters corresponding to a given component.

        Args:
            name (str): name of the component.

        Returns:
            List[torch.nn.parameter.Parameter]: list of parameters.
        """
        if name == "actor":
            return list(self.actor.model.parameters())


        elif name in ["log_alpha", "alpha"]:
            if self.multitask_cfg.should_use_disentangled_alpha:
                return [self.log_alpha]
            else:
                return list(self._components[name].parameters())

        else:
            return list(self._components[name].parameters())

