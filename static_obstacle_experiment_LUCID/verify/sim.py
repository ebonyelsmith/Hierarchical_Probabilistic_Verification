import gymnasium as gym
import numpy as np
import torch

import columns_env as ce

from . import config


def ego_actor(policy):
    @torch.no_grad()
    def act(obs):
        return policy.actor1_old(obs)[0]
    return act


class Sim:
    def __init__(self, act, device, P=ce.PARAMS, max_batch=config.MAX_BATCH, box_in_constraint=config.BOX_IN_CONSTRAINT):
        self.act, self.device, self.P, self.max_batch = act, device, P, max_batch
        self.box_in_constraint = box_in_constraint
        env = gym.make(ce.ENV_ID).unwrapped
        self.pos_low = torch.as_tensor(env.low[[0, 2, 4]], device=device)
        self.pos_high = torch.as_tensor(env.high[[0, 2, 4]], device=device)

    def run(self, S0, horizon, ego_actions=None):
        # closed loop, or the given (N, H, 3) ego actions replayed (open loop)
        outs = []
        for i in range(0, len(S0), self.max_batch):
            j = min(i + self.max_batch, len(S0))
            outs.append(self._batch(S0[i:j], horizon, None if ego_actions is None else ego_actions[i:j]))
        return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}

    @torch.no_grad()
    def _batch(self, S0, horizon, ego_actions=None):
        # trajs (N, H+1, 17), acts (N, H, 3), rew and con (N, H): r and c of the state at time t
        dev = self.device
        s = torch.as_tensor(np.asarray(S0, dtype=np.float32), device=dev)
        n = s.shape[0]
        trajs = torch.empty((n, horizon + 1, s.shape[1]), device=dev)
        trajs[:, 0] = s
        acts = torch.empty((n, horizon, 3), device=dev)
        rew, con = torch.empty((n, horizon), device=dev), torch.empty((n, horizon), device=dev)
        zeros = torch.zeros((n, 3), device=dev)
        if ego_actions is not None:
            ego_actions = torch.as_tensor(np.asarray(ego_actions, dtype=np.float32), device=dev)
        for t in range(horizon):
            a_e = ego_actions[:, t] if ego_actions is not None else self.act(s)
            acts[:, t] = a_e
            next_s, rew[:, t], c = ce.columns_step(s, torch.cat([a_e, zeros], 1), self.P, xp=torch)
            con[:, t] = self.box_constraint(s, c)
            s = next_s
            trajs[:, t + 1] = s
        return {k: v.cpu().numpy() for k, v in dict(trajs=trajs, acts=acts, rew=rew, con=con).items()}

    def box_constraint(self, s, c):
        if not self.box_in_constraint:
            return c
        pos = s[:, [0, 2, 4]]
        margin = torch.minimum((pos - self.pos_low).min(1).values, (self.pos_high - pos).min(1).values)
        return torch.minimum(c, self.P["func_scale"] * margin)
