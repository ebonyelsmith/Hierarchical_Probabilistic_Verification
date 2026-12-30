import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

import columns_env as ce
import eval_utils as eu
from verify import config
from verify.margins import L_C, L_R, deviation_bound, lipschitz_check, ra_value
from verify.verifier import load

device = "cuda" if torch.cuda.is_available() else "cpu"
policy, sim, ver = load(device)
ev = eu.Evaluator(policy, device, config.GAMMA)
H = config.HORIZON

S = np.concatenate([eu.start_line_states(3000, seed=3), eu.random_box_states(3000, seed=3)])
out = sim.run(S, H)
ref = ev.rollout(S, H - 1, keep_states=True)
valid = np.arange(H)[None] <= np.where(ref["exited"], ref["last"], H)[:, None]
assert np.allclose(out["trajs"][:, :H][valid], ref["states"][valid], atol=1e-5)
assert np.allclose(out["rew"][valid], ref["rew"][valid], atol=1e-4)
box = 10 * np.minimum((out["trajs"][:, :H, [0, 2, 4]] - sim.pos_low.cpu().numpy()).min(-1),
                      (sim.pos_high.cpu().numpy() - out["trajs"][:, :H, [0, 2, 4]]).min(-1))
assert np.allclose(out["con"][valid], np.minimum(ref["con"], box)[valid], atol=1e-4)
print(f"rollouts match eval_utils up to the exit step ({len(S)} rollouts, {ref['exited'].sum()} leave the box)")

ok_ra = ra_value(out["rew"], out["con"], config.GAMMA) > 0
agree = ok_ra == ref["success"]
print(f"ra_value > 0 agrees with eval success over {H} states: {agree.mean():.4%}")
assert agree.all(), np.flatnonzero(~agree)[:10]

rep = sim.run(S[:500], H, ego_actions=out["acts"][:500])
assert np.allclose(rep["trajs"], out["trajs"][:500], atol=1e-5)
scene = eu.scene([[0.0, -2.0, 0.3]], [0.1, 0.0])
r0, _ = deviation_bound(sim, scene, 158, np.random.default_rng(0), epsilon_x=0.0)
assert np.allclose(r0, 0, atol=1e-5)
print("open-loop replay reproduces the closed loop; zero perturbation gives Δ_t = 0")

r1, _ = deviation_bound(sim, scene, 158, np.random.default_rng(0))
assert r1[0] <= config.EPSILON_X + 1e-6
print(f"Δ_0 = {r1[0]:.4f} ≤ ε_x = {config.EPSILON_X}")

lr, lc = lipschitz_check(sim)
print(f"L_r = {L_R:.2f} (largest observed ratio {lr:.2f}), L_c = {L_C:.2f} (largest observed ratio {lc:.2f})")
assert lr <= L_R + 1e-2 and lc <= L_C + 1e-2

res = ver.global_slices([scene])
res = dict(V_glob=res[0])
Sg = ver.grid_states(scene)
og = sim.run(Sg, H)
raw = ra_value(og["rew"], og["con"], config.GAMMA).reshape(ver.X.shape)
assert np.all(res["V_glob"] <= raw + 1e-5)
cert = res["V_glob"] > 0
print(f"global set: {cert.sum()} cells, all of them succeed at the cell center: {bool(np.all(raw[cert] > 0))}")
k_in = np.flatnonzero(cert.ravel())[len(np.flatnonzero(cert.ravel())) // 2]
x_in = scene.copy(); x_in[0], x_in[2] = ver.X.ravel()[k_in], ver.Y.ravel()[k_in]
r_in = ver.certify([x_in], np.random.default_rng(0))[0]
assert r_in["in_global"] and r_in["seed"] is None and r_in["rounds"] == 0 and r_in["cert"]
print("ego in the global set: certified without a local step")
x_out = scene.copy(); x_out[:6] = [0.25, 0.0, -2.5, 0.8, 0.0, 0.0]
r_out = ver.certify([x_out], np.random.default_rng(0))[0]
assert not r_out["in_global"] and np.allclose(r_out["seed"], ver.boundary_seed(x_out, r_out["V_glob"]))
print(f"ego outside the global set: disc anchored at the global boundary {np.round(r_out['seed'], 3)}, radius "
      f"{r_out['rad']:.3f}, rounds {r_out['rounds']}, ego in disc {r_out['in_disc']}, certified {r_out['cert']}")
