# Twin-critic (TD3-style) variant of reach_avoid_game_DDPGPolicy, for learning the
# time-discounted reach-avoid value function with less overestimation.
# The original DDPG policy (ddpg_reach_avoid_game_new.py) is unchanged; this class only
# changes how the critic target is computed and how often the actors are updated.
from copy import deepcopy
from typing import Any, Dict, Optional

import numpy as np
import torch

from LCRL.data import Batch, ReplayBuffer
from LCRL.policy.modelfree.ddpg_reach_avoid_game_new import reach_avoid_game_DDPGPolicy


class reach_avoid_game_TwinDDPGPolicy(reach_avoid_game_DDPGPolicy):
    """reach_avoid_game_DDPGPolicy with the three TD3 changes (arXiv:1802.09477):

    1. Two critics trained on the same targets; the target uses min(Q1_old, Q2_old), which
       removes the upward bias the actor otherwise exploits. In the reach-avoid setting this
       errs toward calling states unsafe, the conservative direction.
    2. Target policy smoothing: clipped Gaussian noise on the target action, so the critic
       cannot form narrow peaks that the actor chases.
    3. Delayed actor updates: actors and target networks are updated every
       ``update_actor_freq`` critic updates.

    Both actors (control maximizes, disturbance minimizes) use critic 1, as in TD3.
    The learned value used for evaluation and verification should be min(Q1, Q2).

    :param torch.nn.Module critic2: the second critic network. (s, a -> Q(s, a))
    :param torch.optim.Optimizer critic2_optim: the optimizer for the second critic.
    :param float policy_noise: std of the target action noise. 0 disables smoothing.
    :param float noise_clip: clip of the target action noise.
    :param int update_actor_freq: critic updates per actor/target update.
    """

    def __init__(
        self,
        critic: Optional[torch.nn.Module],
        critic_optim: Optional[torch.optim.Optimizer],
        critic2: Optional[torch.nn.Module],
        critic2_optim: Optional[torch.optim.Optimizer],
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        update_actor_freq: int = 2,
        **kwargs: Any,
    ) -> None:
        super().__init__(critic, critic_optim, **kwargs)
        self.critic2: torch.nn.Module = critic2
        self.critic2_old = deepcopy(critic2)
        self.critic2_old.eval()
        self.critic2_optim: torch.optim.Optimizer = critic2_optim
        self._policy_noise = policy_noise
        self._noise_clip = noise_clip
        self._freq = update_actor_freq
        self._cnt = 0
        self._last_actor_loss = (0.0, 0.0)

    def train(self, mode: bool = True) -> "reach_avoid_game_TwinDDPGPolicy":
        super().train(mode)
        self.critic2.train(mode)
        return self

    def sync_weight(self) -> None:
        super().sync_weight()
        self.soft_update(self.critic2_old, self.critic2, self.tau)

    def _target_q(self, buffer: ReplayBuffer, indices: np.ndarray) -> torch.Tensor:
        batch = buffer[indices]  # batch.obs_next: s_{t+n}
        act_ = self(batch, model='actor_old', input='obs_next').act
        if self._policy_noise > 0:
            noise = (torch.randn_like(act_) * self._policy_noise).clamp(-self._noise_clip, self._noise_clip)
            low = torch.as_tensor(self.action_space.low, device=act_.device, dtype=act_.dtype)
            high = torch.as_tensor(self.action_space.high, device=act_.device, dtype=act_.dtype)
            act_ = torch.max(torch.min(act_ + noise, high), low)
        return torch.min(self.critic_old(batch.obs_next, act_), self.critic2_old(batch.obs_next, act_))

    @torch.no_grad()
    def value(self, obs: torch.Tensor, model: str = "old") -> torch.Tensor:
        """Learned reach-avoid value min(Q1, Q2) at the actors' actions."""
        act = self(Batch(obs=obs, info=Batch()), model="actor_old" if model == "old" else "actor").act
        c1, c2 = (self.critic_old, self.critic2_old) if model == "old" else (self.critic, self.critic2)
        return torch.min(c1(obs, act), c2(obs, act))

    def learn(self, batch: Batch, **kwargs: Any) -> Dict[str, float]:
        td1, critic1_loss = self._mse_optimizer(batch, self.critic, self.critic_optim)
        td2, critic2_loss = self._mse_optimizer(batch, self.critic2, self.critic2_optim)
        batch.weight = (td1 + td2) / 2.0  # prio-buffer
        if self._cnt % self._freq == 0:
            for _ in range(self.actor_gradient_steps):
                actor1_loss = -self.critic(batch.obs, self(batch, model="actor").act).mean()
                self.actor1_optim.zero_grad()
                actor1_loss.backward()
                self.actor1_optim.step()
            for _ in range(self.actor_gradient_steps):
                actor2_loss = self.critic(batch.obs, self(batch, model="actor").act).mean()
                self.actor2_optim.zero_grad()
                actor2_loss.backward()
                self.actor2_optim.step()
            self._last_actor_loss = (actor1_loss.item(), actor2_loss.item())
            self.sync_weight()
        self._cnt += 1
        return {
            "loss/actor1": self._last_actor_loss[0],
            "loss/actor2": self._last_actor_loss[1],
            "loss/critic1": critic1_loss.item(),
            "loss/critic2": critic2_loss.item(),
        }
