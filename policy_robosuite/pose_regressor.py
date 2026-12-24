"""Pose-error regressor (RQ4) with a pose-correction head (extension beyond the proposal).

Input: one RGB frame rendered from the TRUE camera, plus the Plücker ray map built from the SUPPLIED (noisy)
pose: the same pair the policies see. One network, two heads:

  magnitude head (proposal, RQ4): e_t_hat (cm), e_r_hat (deg) = how wrong the supplied pose is (softplus >= 0).
      Converted to B4 inputs by sigma_hat_j = a_j * e_hat_j, with a_j fitted on held-out data (B4's noise rule).
  offset head (extension):        delta_hat (cm, robot-base axes), omega_hat (deg, camera axes) = the offset
      itself, so the pose can be corrected before the policy builds its ray map:
          R_hat = R_supplied @ exp(-[omega_hat]x),   t_hat = t_supplied - R_wb @ delta_hat
      (exact inverse of pose_noise.perturb_c2w).

Loss = SmoothL1(magnitudes) + SmoothL1(offsets) + w_px * SmoothL1(reprojection residual after correction, px).
The reprojection term scores what matters for the policy (does the corrected pose put the workspace where the
image shows it?) and tolerates the rotation / sideways-translation ambiguity that the raw offset loss cannot.

Data: frames from the demos (0-199 train, 200-209 validation) rendered ONCE into a cache from camera poses drawn
from the same distribution as train_cameras.json (fresh poses, so the image->pose mapping cannot be memorised
from 1000 views). A fresh pose error is drawn for every sample at every step and only the ray map is recomputed
(cheap, on the GPU), so the network sees new (image, wrong pose) pairs throughout training.
Validation uses demos 200-209 and another set of fresh camera poses (never the test cameras used in rollouts),
3 frames per (demo, camera) with one shared error, like an episode.

usage (from the repo root):
  python policy_robosuite/pose_regressor.py train  --dataset_path liftrand_eef_delta.hdf5 --out_dir OUT [options]
  python policy_robosuite/pose_regressor.py report --ckpt OUT/pose_regressor.pt --dataset_path ... --out_dir OUT
  python policy_robosuite/pose_regressor.py diagnose --ckpt OUT/pose_regressor.pt --dataset_path ... --out_dir OUT/diagnose
      (are the rendered frames real images, and does the model use them? see "diagnostics" below)
In rollouts: PoseCorrector(OUT/pose_regressor.pt).estimate([rgb frames], supplied_c2w) -> corrected pose, sigma_hat.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from pose_noise import PoseNoiseConfig, draw_episode_view_noise, perturb_c2w, pose_error  # noqa: E402

IMG = 256
TRAIN_DEMOS = range(0, 200)
VAL_DEMOS = range(200, 210)
# Camera-pose distribution of train_cameras.json / test_cameras.json (their "config" block).
CAM_CFG = dict(workspace_center=(0.0, 0.0, 0.8), cube_size=0.3, min_distance=0.7, max_distance=1.2,
               min_elevation=30.0, max_elevation=60.0, azimuth_range=180.0)
# Workspace points (m, world) for the reprojection loss/metric: table top around the object, two heights.
_g = np.linspace(-0.2, 0.2, 5)
SCENE_POINTS = np.array([(x, y, z) for x in _g for y in _g for z in (0.80, 0.95)], dtype=np.float32)
VAL_NOISE_SEED = 4321
FRAMES_VERSION = 2       # 2 = rendering fixed (GL context re-attached per frame); older checkpoints saw garbage frames
CAM_SEED_TRAIN, CAM_SEED_VAL = 11, 777
STATS_KEYS = ("rot_before", "rot_after", "rot_after_avg", "trans_before", "trans_after", "trans_after_avg")


# ============================================================================ camera poses
def sample_camera_pose(rng, cfg=CAM_CFG):
    """One cam->world pose from the train/test camera distribution (same maths as cam_utils.generate_camera_poses)."""
    c = np.asarray(cfg["workspace_center"], dtype=np.float64)
    half = math.radians(cfg["azimuth_range"] / 2)
    az = rng.uniform(-half, half)
    el = rng.uniform(math.radians(cfg["min_elevation"]), math.radians(cfg["max_elevation"]))
    d = rng.uniform(cfg["min_distance"], cfg["max_distance"])
    pos = c + d * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    target = c + rng.uniform(-cfg["cube_size"] / 2, cfg["cube_size"] / 2, 3)
    fwd = (target - pos) / np.linalg.norm(target - pos)
    right = np.cross(fwd, [0.0, 0.0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd); up /= np.linalg.norm(up)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, up, -fwd, pos
    return T


# ============================================================================ noise
def draw_noise(rng, cfg: PoseNoiseConfig):
    """(delta_cm[3] base axes, omega_deg[3] camera axes, sigma_t_cm, sigma_r_deg) from the pose_noise rule."""
    n = draw_episode_view_noise(cfg, rng)
    return n["delta_m"] * 100.0, np.degrees(n["omega_rad"]), n["sigma_t_cm"], n["sigma_r_deg"]


def fixed_noise(rng, kind, size):
    """Eval-style condition: per-axis sigma = size for one error type only (as in the team noise test)."""
    z_t, z_r = rng.standard_normal(3), rng.standard_normal(3)
    if kind == "rot":
        return np.zeros(3), z_r * size, 0.0, float(size)
    if kind == "trans":
        return z_t * size, np.zeros(3), float(size), 0.0
    return np.zeros(3), np.zeros(3), 0.0, 0.0


def noisy_pose(c2w, delta_cm, omega_deg, R_wb):
    return perturb_c2w(c2w, np.asarray(delta_cm) / 100.0, np.radians(omega_deg), R_wb)


def correct_pose_np(c2w_supplied, delta_cm, omega_deg, R_wb):
    """Undo an offset: exact inverse of noisy_pose()."""
    from scipy.spatial.transform import Rotation
    out = np.array(c2w_supplied, dtype=np.float64, copy=True)
    out[:3, :3] = out[:3, :3] @ Rotation.from_rotvec(-np.radians(omega_deg)).as_matrix()
    out[:3, 3] = out[:3, 3] - np.asarray(R_wb, dtype=np.float64) @ (np.asarray(delta_cm) / 100.0)
    return out


# ============================================================================ torch geometry
def _torch():
    import torch
    return torch


def skew(w):
    torch = _torch()
    z = torch.zeros_like(w[..., 0])
    return torch.stack([torch.stack([z, -w[..., 2], w[..., 1]], -1),
                        torch.stack([w[..., 2], z, -w[..., 0]], -1),
                        torch.stack([-w[..., 1], w[..., 0], z], -1)], -2)


def so3_exp(w):
    """Rodrigues: rotation vector(s) [..., 3] (rad) -> rotation matrices [..., 3, 3]. Stable near 0."""
    torch = _torch()
    th2 = (w * w).sum(-1)[..., None, None]
    th = th2.clamp_min(1e-12).sqrt()
    small = th2 < 1e-8
    A = torch.where(small, 1 - th2 / 6, torch.sin(th) / th)
    B = torch.where(small, 0.5 - th2 / 24, (1 - torch.cos(th)) / th2.clamp_min(1e-12))
    K = skew(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand(K.shape)
    return eye + A * K + B * (K @ K)


def rot_angle_deg(Ra, Rb):
    """Angle of Ra^T Rb in degrees (atan2 form: accurate for small angles)."""
    torch = _torch()
    M = Ra.transpose(-1, -2) @ Rb
    v = torch.stack([M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0], M[..., 1, 0] - M[..., 0, 1]], -1)
    s = 0.5 * v.norm(dim=-1)
    c = 0.5 * (M[..., 0, 0] + M[..., 1, 1] + M[..., 2, 2] - 1)
    return torch.rad2deg(torch.atan2(s, c))


def correct_pose_torch(c2w, delta_cm, omega_deg, R_wb):
    """Batched, differentiable correct_pose_np. c2w [B,4,4]; returns (R [B,3,3], t [B,3])."""
    torch = _torch()
    R = c2w[:, :3, :3] @ so3_exp(-torch.deg2rad(omega_deg))
    t = c2w[:, :3, 3] - (delta_cm / 100.0) @ R_wb.T
    return R, t


def project(points, R, t, f, c=IMG / 2):
    """Pixels of world points [P,3] seen from cam->world (R [B,3,3], t [B,3]); MuJoCo camera looks down -z."""
    torch = _torch()
    Xc = (points[None] - t[:, None]) @ R              # = R^T (X - t), row form -> [B, P, 3]
    depth = (-Xc[..., 2]).clamp_min(1e-3)
    return torch.stack([c + f * Xc[..., 0] / depth, c - f * Xc[..., 1] / depth], -1)


def reproj_px(points, R_a, t_a, R_b, t_b, f):
    """Mean pixel distance of the workspace points between two poses, per sample [B]."""
    return (project(points, R_a, t_a, f) - project(points, R_b, t_b, f)).norm(dim=-1).mean(-1)


# ============================================================================ model
def build_model(fusion="late", pretrained=True):
    """Two-head regressor. late (proposal): ResNet-18 on RGB + small ray-map CNN, fused at 8x8 (spatial layout kept).
    early: one ResNet-18 on the 9-channel RGB+ray stack (the B2 policy's input layout)."""
    import torch
    import torch.nn as nn
    import torchvision

    def resnet(in_ch):
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        if in_ch != 3:
            old = m.conv1
            m.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
            with torch.no_grad():
                m.conv1.weight.zero_()
                m.conv1.weight[:, :3] = old.weight
        return nn.Sequential(*list(m.children())[:-2])          # [B, 512, 8, 8] for 256x256 input

    def block(i, o, k, s):
        return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2), nn.GroupNorm(8, o), nn.ReLU(inplace=True))

    class PoseErrorRegressor(nn.Module):
        def __init__(self):
            super().__init__()
            self.fusion = fusion
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
            if fusion == "late":
                self.rgb = resnet(3)
                self.ray = nn.Sequential(block(6, 32, 5, 2), block(32, 64, 3, 2), block(64, 64, 3, 2),
                                         block(64, 128, 3, 2), block(128, 128, 3, 2))   # -> [B, 128, 8, 8]
                fused = 512 + 128
            elif fusion == "early":
                self.rgb = resnet(9)
                fused = 512
            else:
                raise ValueError(f"fusion must be late or early, got {fusion!r}")
            self.mix = nn.Sequential(block(fused, 256, 1, 1), block(256, 64, 3, 1))    # keeps the 8x8 layout
            self.trunk = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8 * 8, 512), nn.ReLU(inplace=True),
                                       nn.Linear(512, 256), nn.ReLU(inplace=True))
            self.mag = nn.Linear(256, 2)       # e_t (cm), e_r (deg) after softplus
            self.off = nn.Linear(256, 6)       # delta (cm, base axes), omega (deg, camera axes)
            for head in (self.mag, self.off):
                nn.init.normal_(head.weight, std=1e-3)
                nn.init.zeros_(head.bias)

        def forward(self, rgb, ray):
            x = (rgb - self.mean) / self.std
            if self.fusion == "late":
                feat = torch.cat([self.rgb(x), self.ray(ray)], 1)
            else:
                feat = self.rgb(torch.cat([x, ray], 1))
            h = self.trunk(self.mix(feat))
            return {"mag": nn.functional.softplus(self.mag(h)), "off": self.off(h)}

    return PoseErrorRegressor()


class RayMaps:
    """Plücker ray maps [B, 6, H, W] for a batch of cam->world poses (same embedder as the policies)."""

    def __init__(self, K, device):
        import torch
        from cam_embedding import PluckerEmbedder
        self.torch = torch
        self.emb = PluckerEmbedder(img_size=IMG, device=device).to(device)
        self.K = torch.as_tensor(np.asarray(K, dtype=np.float32), device=device)
        self.device = device

    def __call__(self, c2w):
        torch = self.torch
        c2w = torch.as_tensor(np.asarray(c2w, dtype=np.float32), device=self.device)
        with torch.no_grad():
            p = self.emb(self.K.expand(len(c2w), 3, 3), c2w)["plucker"]
        return p.permute(0, 3, 1, 2).contiguous()


# ============================================================================ rendering cache
def make_env(dataset_path):
    import h5py
    import robosuite as suite
    with h5py.File(dataset_path, "r") as f:
        env_cfg = json.loads(f["data"].attrs["env_args"])
    kw = env_cfg["env_kwargs"]
    kw.update(has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False,
              camera_heights=IMG, camera_widths=IMG)
    env = suite.make(env_name=env_cfg["env_name"], camera_names=["agentview"], **kw)
    env.reset()
    import OpenGL.GL  # noqa: F401  (after suite.make, as in train.py)
    import gc
    gc.collect()          # free the contexts of simulators replaced by reset() now, not in the middle of rendering
    check_renderer(env)
    return env


def gl_make_current(env):
    """Re-attach this env's GL context to the thread and bind MuJoCo's offscreen buffer before rendering.

    robosuite never does this after creating the context, and freeing an old context (a simulator replaced by
    env.reset(), collected later by the garbage collector) calls eglReleaseThread(), which detaches the CURRENT
    context too. Rendering then silently returns uninitialised memory (same garbage every frame, ~0.5 ms/frame).
    """
    ctx = getattr(env.sim, "_render_context_offscreen", None)
    if ctx is not None and hasattr(ctx, "gl_ctx"):
        ctx.gl_ctx.make_current()
        if hasattr(ctx, "con"):
            import mujoco
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, ctx.con)


def disable_msaa(env):
    """Rebuild MuJoCo's offscreen buffer without multisampling.

    On software OpenGL (Mesa llvmpipe, OSMesa: e.g. Kaggle without NVIDIA EGL) the multisampled buffer's resolve
    step fails silently and every frame comes back blank. Same fix as the team's OSMesa hotfix (offsamples = 0).
    Only edges lose anti-aliasing; geometry and colours are unchanged.
    """
    ctx = env.sim._render_context_offscreen
    ctx.gl_ctx.make_current()
    env.sim.model._model.vis.quality.offsamples = 0
    ctx.con.free()
    ctx._set_mujoco_context_and_buffers()


def renderer_name():
    try:
        from OpenGL import GL
        return f"{(GL.glGetString(GL.GL_VENDOR) or b'?').decode()} / {(GL.glGetString(GL.GL_RENDERER) or b'?').decode()}"
    except Exception as e:                                      # noqa: BLE001 (diagnostic only)
        return f"unknown ({e.__class__.__name__})"


def check_renderer(env):
    """Render the reset scene from two camera positions 15 cm apart. A working renderer gives two non-blank,
    different images. Blank or identical (leftover memory) -> retry without MSAA -> stop if still broken."""
    cam_id = env.sim.model.camera_name2id("agentview")

    def frames():
        out = []
        pos = np.array(env.sim.model.cam_pos[cam_id], copy=True)
        for shift in (0.0, 0.15):
            env.sim.model.cam_pos[cam_id] = pos + np.array([0.0, shift, 0.0])
            env.sim.forward()
            gl_make_current(env)
            out.append(np.array(env.sim.render(camera_name="agentview", height=IMG, width=IMG, depth=False)))
        env.sim.model.cam_pos[cam_id] = pos
        env.sim.forward()
        return out

    def problem(a, b):
        if min(a.std(), b.std()) < BLANK_STD:
            return f"blank frames (pixel std {min(a.std(), b.std()):.2f})"
        diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()
        if diff < 1.0:
            return f"a camera 15 cm away gives the same image (mean abs diff {diff:.3f}): leftover memory, not a render"
        return None

    msaa = True
    err = problem(*frames())
    if err:
        print(f"[render] {err} with MSAA -> retrying with MSAA off", flush=True)
        disable_msaa(env)
        msaa = False
        a, b = frames()
        err = problem(a, b)
    who = renderer_name()
    if err:
        raise RuntimeError(f"[render] {who}: {err}, also without MSAA. Rendering does not work in this "
                           "environment; nothing was trained.")
    a, b = frames()
    print(f"[render] {who} | MSAA {'on' if msaa else 'off'} | test frames mean {a.mean():.1f}, std {a.std():.1f}, "
          f"differ by {np.abs(a.astype(np.int16) - b.astype(np.int16)).mean():.1f} between cameras", flush=True)
    return {"renderer": who, "msaa": msaa}


def intrinsics(env):
    cam_id = env.sim.model.camera_name2id("agentview")
    f = IMG / (2 * math.tan(math.radians(env.sim.model.cam_fovy[cam_id]) / 2))
    return np.array([[f, 0, IMG / 2], [0, f, IMG / 2], [0, 0, 1]], dtype=np.float32)


def render(env, state, c2w):
    """RGB uint8 [H, W, 3] exactly as the policies' dataset/eval render it (agentview moved to c2w, flipped)."""
    from scipy.spatial.transform import Rotation
    env.sim.set_state_from_flattened(state)
    cam_id = env.sim.model.camera_name2id("agentview")
    env.sim.model.cam_pos[cam_id] = c2w[:3, 3]
    q = Rotation.from_matrix(c2w[:3, :3]).as_quat()
    env.sim.model.cam_quat[cam_id] = [q[3], q[0], q[1], q[2]]
    env.sim.forward()
    gl_make_current(env)
    return np.flipud(env.sim.render(camera_name="agentview", height=IMG, width=IMG, depth=False)).copy()


def assert_real_frames(imgs, groups, what):
    """Stop instead of training on garbage: frames must be distinct, non-blank, and differ between cameras."""
    stats = image_stats(imgs, groups)
    verdict = render_verdict(stats)
    if verdict.startswith("PROBLEM"):
        raise RuntimeError(f"[cache] {what}: rendering is broken ({verdict}; stats {stats}). Nothing was trained. "
                           "Check MUJOCO_GL=egl / PYOPENGL_PLATFORM=egl and the render check cell.")
    return stats


def build_cache(env, dataset_path, path, demos, n_groups, frames_per_group, cam_seed, what):
    """Render n_groups x frames_per_group frames: each group = one demo, one fresh camera, several timesteps."""
    import h5py
    if os.path.exists(path + ".npz"):
        z = np.load(path + ".npz")
        if len(z["c2w"]) == n_groups * frames_per_group:
            print(f"[cache] {what}: reusing {path}.npz ({len(z['c2w'])} frames)", flush=True)
            imgs = np.load(path + "_imgs.npy")
            k = min(len(imgs), 60 * frames_per_group)
            assert_real_frames(imgs[:k], z["group"][:k], what + " (cached)")
            return {"imgs": imgs, "c2w": z["c2w"], "group": z["group"]}
    rng = np.random.default_rng(cam_seed)
    demos = list(demos)
    with h5py.File(dataset_path, "r") as f:
        states = {d: f[f"data/demo_{d}/states"][()] for d in demos}
    n = n_groups * frames_per_group
    imgs = np.empty((n, IMG, IMG, 3), dtype=np.uint8)
    c2w = np.empty((n, 4, 4), dtype=np.float64)
    group = np.repeat(np.arange(n_groups), frames_per_group)
    t0, i = time.time(), 0
    for g in range(n_groups):
        d = demos[g % len(demos)]
        pose = sample_camera_pose(rng)
        for ts in rng.choice(len(states[d]), size=frames_per_group, replace=False):
            imgs[i], c2w[i] = render(env, states[d][ts], pose), pose
            i += 1
        if g + 1 == min(n_groups, 20):     # fail fast, before spending time on the rest
            st = assert_real_frames(imgs[:i], group[:i], what)
            print(f"[cache] {what}: first {i} frames look real: {st}", flush=True)
        if (g + 1) % max(1, n_groups // 10) == 0:
            el = time.time() - t0
            print(f"[cache] {what}: {i}/{n} frames, {1000 * el / i:.1f} ms/frame, ~{el / i * (n - i) / 60:.1f} min left",
                  flush=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.save(path + "_imgs.npy", imgs)
    np.savez(path + ".npz", c2w=c2w, group=group)
    return {"imgs": imgs, "c2w": c2w, "group": group}


# ============================================================================ evaluation
def val_conditions(train_cfg, b4_cfg):
    conds = [("clean", ("fixed", "clean", 0.0))]
    conds += [(f"rot_{s:g}deg", ("fixed", "rot", s)) for s in (0.5, 1, 2, 5, 10)]
    conds += [(f"trans_{s:g}cm", ("fixed", "trans", s)) for s in (0.5, 1, 2, 5, 10)]
    conds += [("train_dist", ("dist", train_cfg)), ("b4_dist", ("dist", b4_cfg))]
    return conds


def _autocast(device, amp):
    """fp16 autocast on CUDA; on CPU (tests) a bf16 context, which older torch accepts even when disabled."""
    import torch
    return torch.autocast(device, dtype=torch.float16 if device == "cuda" else torch.bfloat16, enabled=bool(amp))


def _supplied_poses(val, name, spec, R_wb):
    """One error per validation group for condition `name` (seeded by its name, so every evaluation of the same
    condition uses the same errors). Returns per-frame delta_cm, omega_deg, supplied poses, and per-group sigmas."""
    groups = val["group"]
    n_groups = groups.max() + 1
    rng = np.random.default_rng([VAL_NOISE_SEED, zlib.crc32(name.encode())])
    gnoise = [draw_noise(rng, spec[1]) if spec[0] == "dist" else fixed_noise(rng, spec[1], spec[2])
              for _ in range(n_groups)]
    delta = np.stack([gnoise[g][0] for g in groups]); omega = np.stack([gnoise[g][1] for g in groups])
    sig = np.array([[gnoise[g][2], gnoise[g][3]] for g in range(n_groups)])
    sup = np.stack([noisy_pose(c, d, o, R_wb) for c, d, o in zip(val["c2w"], delta, omega)])
    return delta, omega, sup, sig


def _predict(model, raymaps, imgs, c2w_supplied, batch, device, amp):
    import torch
    mags, offs = [], []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(imgs), batch):
            rgb = torch.from_numpy(imgs[s:s + batch]).to(device).permute(0, 3, 1, 2).float() / 255
            with _autocast(device, amp):
                out = model(rgb, raymaps(c2w_supplied[s:s + batch]))
            mags.append(out["mag"].float().cpu().numpy())
            offs.append(out["off"].float().cpu().numpy())
    return np.concatenate(mags), np.concatenate(offs)


def _corr(a, b):
    from scipy.stats import pearsonr, spearmanr
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None, None
    return float(pearsonr(a, b)[0]), float(spearmanr(a, b)[0])


def evaluate(model, val, conds, raymaps, R_wb, K, baseline_median, batch=64, device="cuda", amp=False):
    """Per condition: pose error before / after correction (single frame and averaged over the group's frames),
    reprojection px, magnitude-head MAE vs a training-median predictor, correlations. Returns (rows, raw)."""
    import torch
    pts = torch.as_tensor(SCENE_POINTS, device="cpu", dtype=torch.float64)
    Rwb = torch.as_tensor(R_wb, dtype=torch.float64)
    f = float(K[0][0])
    groups = val["group"]
    n_groups = groups.max() + 1
    rows, raw = [], {}
    for name, spec in conds:
        _, _, sup, sig = _supplied_poses(val, name, spec, R_wb)     # same errors in quick/full eval
        mag, off = _predict(model, raymaps, val["imgs"], sup, batch, device, amp)
        # group-averaged predictions (camera and error are fixed within a group, like within an episode)
        cnt = np.bincount(groups)[:, None]
        off_avg = (np.stack([np.bincount(groups, off[:, j]) for j in range(6)], 1) / cnt)[groups]
        mag_avg_g = np.stack([np.bincount(groups, mag[:, j]) for j in range(2)], 1) / cnt
        true = torch.as_tensor(val["c2w"]); S = torch.as_tensor(sup)
        Rt, tt = true[:, :3, :3], true[:, :3, 3]
        e_true = np.array([pose_error(a[:3, :3], a[:3, 3], b[:3, :3], b[:3, 3]) for a, b in zip(val["c2w"], sup)])
        res = {"rot_before": e_true[:, 1], "trans_before": e_true[:, 0],
               "px_before": reproj_px(pts, Rt, tt, S[:, :3, :3], S[:, :3, 3], f).numpy()}
        for tag, o in (("", off), ("_avg", off_avg)):
            Rc, tc = correct_pose_torch(S, torch.as_tensor(o[:, :3], dtype=torch.float64),
                                        torch.as_tensor(o[:, 3:], dtype=torch.float64), Rwb)
            res["rot_after" + tag] = rot_angle_deg(Rt, Rc).numpy()
            res["trans_after" + tag] = ((tc - tt).norm(dim=-1) * 100).numpy()
            res["px_after" + tag] = reproj_px(pts, Rt, tt, Rc, tc, f).numpy()
        row = {"condition": name, "frames": len(groups), "groups": int(n_groups)}
        for k in STATS_KEYS + ("px_before", "px_after", "px_after_avg"):
            row[k + "_mean"] = round(float(res[k].mean()), 3)
            row[k + "_median"] = round(float(np.median(res[k])), 3)
        row["mag_mae_t_cm"] = round(float(np.abs(mag[:, 0] - e_true[:, 0]).mean()), 3)
        row["mag_mae_r_deg"] = round(float(np.abs(mag[:, 1] - e_true[:, 1]).mean()), 3)
        row["median_pred_mae_t_cm"] = round(float(np.abs(baseline_median[0] - e_true[:, 0]).mean()), 3)
        row["median_pred_mae_r_deg"] = round(float(np.abs(baseline_median[1] - e_true[:, 1]).mean()), 3)
        for j, ax in enumerate("tr"):
            p, s = _corr(mag[:, j], e_true[:, j])
            row[f"pearson_{ax}"], row[f"spearman_{ax}"] = p, s
        rows.append(row)
        first = np.searchsorted(groups, np.arange(n_groups))
        raw[name] = {"e_hat_group": mag_avg_g, "sigma_group": sig, "e_true_group": e_true[first]}
    return rows, raw


def fit_scale(e_hat, sigma, k=5, seed=0):
    """sigma_hat = a * e_hat, a >= 0 by least squares without intercept; out-of-fold RMSE vs the 1/1.6 rule."""
    e_hat, sigma = np.asarray(e_hat, float), np.asarray(sigma, float)
    fit = lambda e, s: max(0.0, float((e * s).sum() / max((e * e).sum(), 1e-12)))
    idx = np.random.default_rng(seed).permutation(len(e_hat))
    oof = np.empty(len(e_hat))
    for fold in np.array_split(idx, k):
        tr = np.setdiff1d(idx, fold)
        oof[fold] = fit(e_hat[tr], sigma[tr]) * e_hat[fold]
    return {"a": fit(e_hat, sigma), "oof_rmse_fit": float(np.sqrt(((oof - sigma) ** 2).mean())),
            "oof_rmse_ref_1.6": float(np.sqrt(((e_hat / 1.6 - sigma) ** 2).mean()))}


def print_report(rows, scales=None):
    print("\nPose error before -> after correction (median; 'avg' = predictions averaged over 3 frames of the episode)")
    print(f"{'condition':12} {'rot before':>10} {'after':>7} {'avg':>7} | {'trans before':>12} {'after':>7} {'avg':>7}"
          f" | {'px before':>9} {'avg':>7} | {'|e_r-ê_r|':>9} {'median-pred':>11}")
    for r in rows:
        print(f"{r['condition']:12} {r['rot_before_median']:9.2f}° {r['rot_after_median']:6.2f}° "
              f"{r['rot_after_avg_median']:6.2f}° | {r['trans_before_median']:9.2f} cm {r['trans_after_median']:5.2f}cm "
              f"{r['trans_after_avg_median']:5.2f}cm | {r['px_before_median']:9.1f} {r['px_after_avg_median']:7.1f} | "
              f"{r['mag_mae_r_deg']:8.2f}° {r['median_pred_mae_r_deg']:10.2f}°")
    if scales:
        print("\nsigma_hat = a * e_hat (fitted on b4_dist validation groups; out-of-fold RMSE vs the e/1.6 rule):")
        for ax, s in scales.items():
            print(f"  {ax}: a = {s['a']:.3f} | OOF RMSE fit {s['oof_rmse_fit']:.3f} vs e/1.6 {s['oof_rmse_ref_1.6']:.3f}")


# ============================================================================ training
def noise_cfg(dist, t_max, r_max, p_clean, log_min):
    return PoseNoiseConfig(enabled=True, p_clean=p_clean, sigma_t_max_cm=t_max, sigma_r_max_deg=r_max,
                           sigma_dist=dist, sigma_log_min=log_min)


def training_median(cfg, n=200_000, seed=0):
    """Median true error (e_t cm, e_r deg) under the training noise: the 'training-median predictor' baseline."""
    rng = np.random.default_rng(seed)
    e = np.empty((n, 2))
    for i in range(n):
        d, o, _, _ = draw_noise(rng, cfg)
        e[i] = np.linalg.norm(d), np.linalg.norm(o)       # = pose_error of the perturbation (isotropic)
    return np.median(e, 0)


def _save(path, obj):
    import torch
    torch.save(obj, path + ".part")
    os.replace(path + ".part", path)


def train(a):
    import torch
    import torch.nn.functional as F
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a.amp = int(bool(a.amp) and device == "cuda")
    torch.manual_seed(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    train_cfg = noise_cfg(a.noise_dist, a.noise_t_max, a.noise_r_max, a.noise_p_clean, a.noise_log_min)
    b4_cfg = noise_cfg(a.b4_dist, a.b4_t_max, a.b4_r_max, a.b4_p_clean, a.noise_log_min)
    config = vars(a).copy()
    json.dump(config, open(os.path.join(a.out_dir, "config.json"), "w"), indent=2)

    env = make_env(a.dataset_path)
    from utils import _get_robot_base_rotation
    R_wb, K = _get_robot_base_rotation(env), intrinsics(env)
    tr = build_cache(env, a.dataset_path, os.path.join(a.cache_dir, f"train_{a.n_train}"), TRAIN_DEMOS,
                     a.n_train // a.train_frames_per_cam, a.train_frames_per_cam, CAM_SEED_TRAIN, "train")
    val = build_cache(env, a.dataset_path, os.path.join(a.cache_dir, f"val_{a.val_groups}x3"), VAL_DEMOS,
                      a.val_groups, 3, CAM_SEED_VAL, "val")
    env.close()

    model = build_model(a.fusion, pretrained=a.pretrained).to(device)
    raymaps = RayMaps(K, device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    warm = max(1, min(500, a.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, a.steps - warm))))
    scaler = (torch.amp.GradScaler(device, enabled=bool(a.amp)) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=bool(a.amp)))          # torch < 2.3
    pts = torch.as_tensor(SCENE_POINTS, device=device)
    Rwb = torch.as_tensor(R_wb, dtype=torch.float32, device=device)
    f = float(K[0, 0])
    base_med = training_median(train_cfg)
    quick = [c for c in val_conditions(train_cfg, b4_cfg) if c[0] in ("train_dist", "rot_2deg", "rot_5deg", "trans_2cm")]

    step, best = 0, float("inf")
    last = os.path.join(a.out_dir, "last.pt")
    ck = torch.load(last, map_location="cpu", weights_only=False) if os.path.exists(last) else None
    if ck is not None and ck.get("frames_version") != FRAMES_VERSION:
        # saved before the rendering fix: trained on garbage frames, never resume from it
        print(f"IGNORING {last}: saved before the rendering fix (frames_version {ck.get('frames_version')}); "
              "starting a new run", flush=True)
        for fn in ("last.pt", "best_model.pt", "history.csv"):
            if os.path.exists(os.path.join(a.out_dir, fn)):
                os.replace(os.path.join(a.out_dir, fn), os.path.join(a.out_dir, fn + ".before_render_fix"))
        ck = None
    if ck is not None:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); step, best = ck["step"], ck["best"]
        print(f"resumed from {last} at step {step}", flush=True)
    rng = np.random.default_rng([a.seed, step])          # fresh stream after a resume
    hist_path = os.path.join(a.out_dir, "history.csv")
    N, t0, acc = len(tr["c2w"]), time.time(), []
    print(f"training {a.fusion} fusion | {N} cached frames | {a.steps} steps x batch {a.batch} | noise {train_cfg}",
          flush=True)
    while step < a.steps:
        model.train()
        idx = np.sort(rng.choice(N, a.batch, replace=False))
        nz = [draw_noise(rng, train_cfg) for _ in idx]
        delta = np.stack([z[0] for z in nz]); omega = np.stack([z[1] for z in nz])
        sup = np.stack([noisy_pose(tr["c2w"][i], d, o, R_wb) for i, d, o in zip(idx, delta, omega)])
        e_true = np.stack([np.linalg.norm(delta, axis=1), np.linalg.norm(omega, axis=1)], 1)

        rgb = torch.from_numpy(tr["imgs"][idx]).to(device).permute(0, 3, 1, 2).float() / 255
        # photometric jitter only (geometry must stay exact): brightness and contrast per sample
        b = torch.empty(len(idx), 1, 1, 1, device=device).uniform_(0.8, 1.2)
        c = torch.empty(len(idx), 1, 1, 1, device=device).uniform_(0.8, 1.2)
        m = rgb.mean((1, 2, 3), keepdim=True)
        rgb = ((rgb - m) * c + m * b).clamp(0, 1)
        ray = raymaps(sup)
        tgt_mag = torch.as_tensor(e_true, dtype=torch.float32, device=device)
        tgt_off = torch.as_tensor(np.concatenate([delta, omega], 1), dtype=torch.float32, device=device)

        with _autocast(device, a.amp):
            out = model(rgb, ray)
        mag, off = out["mag"].float(), out["off"].float()
        l_mag = F.smooth_l1_loss(mag, tgt_mag, beta=0.5)
        l_off = F.smooth_l1_loss(off, tgt_off, beta=0.5)
        S = torch.as_tensor(sup, dtype=torch.float32, device=device)
        T = torch.as_tensor(tr["c2w"][idx], dtype=torch.float32, device=device)
        Rc, tc = correct_pose_torch(S, off[:, :3], off[:, 3:], Rwb)
        px = reproj_px(pts, T[:, :3, :3], T[:, :3, 3], Rc, tc, f)
        l_px = F.smooth_l1_loss(px, torch.zeros_like(px), beta=1.0)
        loss = l_mag + l_off + a.w_px * l_px

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt); scaler.update(); sched.step()
        step += 1
        acc.append([loss.item(), l_mag.item(), l_off.item(), px.mean().item()])

        if step % 100 == 0:
            L = np.mean(acc, 0); acc = []
            el = time.time() - t0
            print(f"step {step:6d} | loss {L[0]:.3f} mag {L[1]:.3f} off {L[2]:.3f} px-after {L[3]:6.1f} | "
                  f"lr {sched.get_last_lr()[0]:.2e} | {el / 60:.1f} min", flush=True)
            new = not os.path.exists(hist_path)
            with open(hist_path, "a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(["step", "loss", "l_mag", "l_off", "px_after_train"])
                w.writerow([step, *np.round(L, 4)])
        if step % a.eval_every == 0 or step == a.steps:
            rows, _ = evaluate(model, val, quick, raymaps, R_wb, K, base_med, a.batch, device, bool(a.amp))
            score = next(r for r in rows if r["condition"] == "train_dist")["px_after_avg_mean"]
            print(" | ".join(f"{r['condition']}: rot {r['rot_before_median']:.2f}->{r['rot_after_avg_median']:.2f}° "
                             f"trans {r['trans_before_median']:.2f}->{r['trans_after_avg_median']:.2f}cm" for r in rows)
                  + f" | val px {score:.1f}{' (best)' if score < best else ''}", flush=True)
            if score < best:
                best = score
                _save(os.path.join(a.out_dir, "best_model.pt"), {"model": model.state_dict(), "step": step})
        if step % 1000 == 0 or step == a.steps:
            _save(last, {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "scaler": scaler.state_dict(), "step": step, "best": best, "frames_version": FRAMES_VERSION})

    best_ck = torch.load(os.path.join(a.out_dir, "best_model.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["model"])
    print(f"\nbest checkpoint: step {best_ck['step']} (val px {best:.1f}); full validation:", flush=True)
    final = {"model": model.state_dict(), "fusion": a.fusion, "step": best_ck["step"], "R_wb": np.asarray(R_wb),
             "K": np.asarray(K), "train_noise": train_cfg.to_dict(), "b4_noise": b4_cfg.to_dict(),
             "training_median": base_med.tolist(), "config": config}
    report(model, final, val, raymaps, a.out_dir, a.batch, bool(a.amp), device)


def report(model, meta, val, raymaps, out_dir, batch=64, amp=False, device="cuda"):
    """Full validation, sigma-scale fit, and the final pose_regressor.pt (weights + everything PoseCorrector needs)."""
    train_cfg, b4_cfg = PoseNoiseConfig(**meta["train_noise"]), PoseNoiseConfig(**meta["b4_noise"])
    rows, raw = evaluate(model, val, val_conditions(train_cfg, b4_cfg), raymaps, meta["R_wb"], meta["K"],
                         np.asarray(meta["training_median"]), batch, device, amp)
    g = raw["b4_dist"]
    scales = {"t": fit_scale(g["e_hat_group"][:, 0], g["sigma_group"][:, 0]),
              "r": fit_scale(g["e_hat_group"][:, 1], g["sigma_group"][:, 1])}
    meta = dict(meta, sigma_scale={k: v["a"] for k, v in scales.items()}, scale_fit=scales, val_rows=rows)
    _save(os.path.join(out_dir, "pose_regressor.pt"), meta)
    with open(os.path.join(out_dir, "regressor_report.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    json.dump({"rows": rows, "sigma_scale": scales, "step": meta["step"], "fusion": meta["fusion"]},
              open(os.path.join(out_dir, "regressor_report.json"), "w"), indent=2)
    print_report(rows, scales)
    print("\nsaved:", os.path.join(out_dir, "pose_regressor.pt"), "| regressor_report.csv / .json", flush=True)
    return rows, scales


# ============================================================================ diagnostics
# Two questions about a trained model: (1) are the rendered frames real images, and (2) does the model use them?
# (2) is answered by feeding the same supplied poses with the true frames, with frames from ANOTHER camera
# ("shuffled": real images that do not match the pose), and with black frames. A model that compares the image
# with the ray map must change its prediction when the image changes; one that only learned a prior over camera
# poses (from the ray map alone) gives the same answer in all three. The black-frame numbers are also the
# "pose-only" reference to report next to the real result.
ABLATION_CONDS = ("rot_2deg", "rot_5deg", "rot_10deg", "trans_2cm", "trans_5cm", "trans_10cm", "train_dist", "b4_dist")
BLANK_STD = 2.0          # per-image pixel std (0-255) below which a frame counts as blank


def image_stats(imgs, groups):
    """Is the frame cache made of real, distinct images? Pixel values 0-255."""
    import hashlib
    n_groups = groups.max() + 1
    first = np.searchsorted(groups, np.arange(n_groups))
    cnt = np.bincount(groups)
    std = np.array([imgs[i].astype(np.float32).std() for i in range(len(imgs))])
    mean = np.array([imgs[i].astype(np.float32).mean() for i in range(len(imgs))])
    unique = len({hashlib.md5(imgs[i].tobytes()).hexdigest() for i in range(len(imgs))})
    absdiff = lambda i, j: float(np.abs(imgs[i].astype(np.int16) - imgs[j].astype(np.int16)).mean())
    within = [absdiff(first[g], first[g] + 1) for g in range(n_groups) if cnt[g] > 1]          # same camera, other time
    between = [absdiff(first[g], first[(g + 1) % n_groups]) for g in range(n_groups) if n_groups > 1]  # other camera
    return {"frames": int(len(imgs)), "mean_brightness": round(float(mean.mean()), 2),
            "median_pixel_std": round(float(np.median(std)), 2), "frac_blank": round(float((std < BLANK_STD).mean()), 4),
            "frac_unique": round(unique / len(imgs), 4),
            "within_group_absdiff": round(float(np.mean(within)), 3) if within else None,
            "between_group_absdiff": round(float(np.mean(between)), 3) if between else None}


def shuffled_index(groups, shift=None):
    """Frame indices that give every frame an image from another group (another camera), same position in group."""
    n_groups = groups.max() + 1
    shift = max(1, n_groups // 2) if shift is None else shift
    first = np.searchsorted(groups, np.arange(n_groups))
    cnt = np.bincount(groups)
    pos = np.arange(len(groups)) - first[groups]
    g2 = (groups + shift) % n_groups
    return first[g2] + np.minimum(pos, cnt[g2] - 1)


def output_sensitivity(model, raymaps, val, sup, variants, batch, device, amp):
    """How much the outputs move when only the image changes, relative to how much they vary across samples.
    ~0: the image is ignored. Also: spread of the offset output across the frames of one group (real images)."""
    ref_mag, ref_off = _predict(model, raymaps, val["imgs"], sup, batch, device, amp)
    spread_off = max(float(np.abs(ref_off - ref_off.mean(0)).mean()), 1e-9)
    spread_mag = max(float(np.abs(ref_mag - ref_mag.mean(0)).mean()), 1e-9)
    out = {}
    for name, imgs in variants.items():
        m, o = _predict(model, raymaps, imgs, sup, batch, device, amp)
        out[name] = {"off_change_rel": round(float(np.abs(o - ref_off).mean()) / spread_off, 4),
                     "mag_change_rel": round(float(np.abs(m - ref_mag).mean()) / spread_mag, 4)}
    g = val["group"]
    cnt = np.bincount(g)[:, None]
    g_mean = (np.stack([np.bincount(g, ref_off[:, j]) for j in range(ref_off.shape[1])], 1) / cnt)[g]
    within = round(float(np.abs(ref_off - g_mean).mean()) / spread_off, 4)
    return out, within


def render_probe(env, dataset_path, n=30, seed=0):
    """Renderer in use and time per frame, measured in THIS process (the one that builds the cache)."""
    import h5py
    rng = np.random.default_rng(seed)
    with h5py.File(dataset_path, "r") as f:
        states = f["data/demo_0/states"][()]
    render(env, states[0], sample_camera_pose(rng))            # warm-up; makes the GL context current
    try:
        from OpenGL import GL
        who = (f"{(GL.glGetString(GL.GL_VENDOR) or b'?').decode()} / "
               f"{(GL.glGetString(GL.GL_RENDERER) or b'?').decode()}")
    except Exception as e:                                      # noqa: BLE001 (diagnostic only)
        who = f"unknown ({e.__class__.__name__}: {e})"
    t = time.perf_counter()
    imgs = np.stack([render(env, states[rng.integers(len(states))], sample_camera_pose(rng)) for _ in range(n)])
    return {"renderer": who, "ms_per_frame": round(1000 * (time.perf_counter() - t) / n, 2), "frames": n}, imgs


def save_grid(imgs, path, cols=6, scale=2):
    """Save frames as one PNG (every `scale`-th pixel), row by row."""
    from PIL import Image
    small = imgs[:, ::scale, ::scale]
    rows = math.ceil(len(small) / cols)
    h, w = small.shape[1:3]
    grid = np.full((rows * h, cols * w, 3), 255, dtype=np.uint8)
    for i, im in enumerate(small):
        r, c = divmod(i, cols)
        grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = im
    Image.fromarray(grid).save(path)
    return path


def render_verdict(stats):
    issues = []
    if stats["frac_blank"] > 0.2:
        issues.append(f"{stats['frac_blank']:.0%} of frames are blank (pixel std < {BLANK_STD})")
    if stats["frac_unique"] < 0.95:
        issues.append(f"only {stats['frac_unique']:.0%} of frames are distinct")
    if stats["between_group_absdiff"] is not None and stats["between_group_absdiff"] < 1.0:
        issues.append("frames from different cameras are nearly identical")
    return ("PROBLEM: " + "; ".join(issues)) if issues else "OK: frames are distinct, non-blank images"


def image_use_verdict(change_rel):
    if change_rel < 0.05:
        return "IGNORES THE IMAGE: a frame from another camera barely changes the prediction"
    if change_rel < 0.25:
        return "uses the image only weakly"
    return "uses the image"


def diagnose(a):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"    # before the renderer, in the same order as train()
    amp = int(bool(a.amp) and device == "cuda")
    os.makedirs(a.out_dir, exist_ok=True)
    meta = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_model(meta["fusion"], pretrained=False).to(device).eval()
    model.load_state_dict(meta["model"])
    R_wb, K = np.asarray(meta["R_wb"]), np.asarray(meta["K"])

    env = make_env(a.dataset_path)
    probe, probe_imgs = render_probe(env, a.dataset_path)
    val = build_cache(env, a.dataset_path, os.path.join(a.cache_dir, f"val_{a.val_groups}x3"), VAL_DEMOS,
                      a.val_groups, 3, CAM_SEED_VAL, "val")
    env.close()
    stats = image_stats(val["imgs"], val["group"])
    probe_stats = image_stats(probe_imgs, np.arange(len(probe_imgs)))
    grid = save_grid(val["imgs"][:24], os.path.join(a.out_dir, "diagnose_frames.png"))
    train_stats = None
    if a.train_cache and os.path.exists(a.train_cache):      # the frames the model was actually trained on
        tc = np.load(a.train_cache, mmap_mode="r")
        n = min(len(tc), 600) // 2 * 2                         # 2 timesteps per camera in the training cache
        train_stats = image_stats(tc[:n], np.arange(n) // 2)
        save_grid(np.asarray(tc[:24]), os.path.join(a.out_dir, "diagnose_train_frames.png"))

    print(f"\n=== 1. Rendering ===\nrenderer: {probe['renderer']} | {probe['ms_per_frame']} ms per frame "
          f"(this process, {probe['frames']} fresh frames)")
    print(f"validation cache: {stats}")
    print(f"fresh probe frames: {probe_stats}")
    print(f"frames saved: {grid} (rows = 2 episodes x 3 timesteps; open it and check the scene is visible)")
    rv = render_verdict(stats)
    print("verdict:", rv)
    if train_stats is not None:
        print(f"training cache {a.train_cache} (first {train_stats['frames']} frames): {train_stats}")
        rv_train = render_verdict(train_stats)
        print("training-cache verdict:", rv_train)
        rv = rv if rv_train.startswith("OK") else f"{rv} | TRAINING CACHE {rv_train}"
    elif a.train_cache:
        print(f"training cache {a.train_cache} not found (it only exists in the session that trained)")

    # image ablation: identical supplied poses, three image sets
    train_cfg, b4_cfg = PoseNoiseConfig(**meta["train_noise"]), PoseNoiseConfig(**meta["b4_noise"])
    conds = [c for c in val_conditions(train_cfg, b4_cfg) if c[0] in ABLATION_CONDS]
    imgsets = {"real": val["imgs"], "shuffled": val["imgs"][shuffled_index(val["group"])],
               "black": np.zeros_like(val["imgs"])}
    base_med = np.asarray(meta["training_median"])
    raymaps = RayMaps(K, device)
    by_mode = {}
    for mode, imgs in imgsets.items():
        rows, _ = evaluate(model, dict(val, imgs=imgs), conds, raymaps, R_wb, K, base_med, a.batch, device, amp)
        by_mode[mode] = {r["condition"]: r for r in rows}
    spec = dict(conds)["train_dist"]
    _, _, sup, _ = _supplied_poses(val, "train_dist", spec, R_wb)
    sens, within = output_sensitivity(model, raymaps, val, sup,
                                      {"shuffled": imgsets["shuffled"], "black": imgsets["black"]}, a.batch, device, amp)

    print("\n=== 2. Does the model use the image? (same supplied poses; only the image differs) ===")
    print("Pose error after correction (median, 3-frame average). 'before' = no correction.")
    print(f"{'condition':11} | {'rot before':>10} {'real':>6} {'shuffled':>8} {'black':>6} | "
          f"{'trans before':>12} {'real':>6} {'shuffled':>8} {'black':>6}")
    table = []
    for name, _ in conds:
        r = {m: by_mode[m][name] for m in imgsets}
        print(f"{name:11} | {r['real']['rot_before_median']:9.2f}° {r['real']['rot_after_avg_median']:5.2f}° "
              f"{r['shuffled']['rot_after_avg_median']:7.2f}° {r['black']['rot_after_avg_median']:5.2f}° | "
              f"{r['real']['trans_before_median']:9.2f} cm {r['real']['trans_after_avg_median']:6.2f} "
              f"{r['shuffled']['trans_after_avg_median']:8.2f} {r['black']['trans_after_avg_median']:6.2f}")
        for m in imgsets:
            table.append({"condition": name, "images": m, **{k: by_mode[m][name][k] for k in (
                "rot_before_median", "rot_after_avg_median", "trans_before_median", "trans_after_avg_median",
                "px_before_median", "px_after_avg_median", "mag_mae_t_cm", "mag_mae_r_deg",
                "median_pred_mae_t_cm", "median_pred_mae_r_deg")}})
    print("\nMagnitude head (RQ4), mean |ê - e| on train_dist / b4_dist: real | shuffled | black | median-pred")
    for name in ("train_dist", "b4_dist"):
        r = {m: by_mode[m][name] for m in imgsets}
        print(f"  {name:10} rot  {r['real']['mag_mae_r_deg']:5.2f}° | {r['shuffled']['mag_mae_r_deg']:5.2f}° | "
              f"{r['black']['mag_mae_r_deg']:5.2f}° | {r['real']['median_pred_mae_r_deg']:5.2f}°")
        print(f"  {name:10} trans {r['real']['mag_mae_t_cm']:5.2f}cm | {r['shuffled']['mag_mae_t_cm']:5.2f}cm | "
              f"{r['black']['mag_mae_t_cm']:5.2f}cm | {r['real']['median_pred_mae_t_cm']:5.2f}cm")
    print(f"\nOutput change when only the image changes (train_dist; 0 = ignores the image, ~1 = as large as the "
          f"normal variation between samples):\n  offset head: shuffled {sens['shuffled']['off_change_rel']:.3f}, "
          f"black {sens['black']['off_change_rel']:.3f} | magnitude head: shuffled {sens['shuffled']['mag_change_rel']:.3f}, "
          f"black {sens['black']['mag_change_rel']:.3f}\n  spread across the 3 frames of one episode: {within:.3f}")
    uv = image_use_verdict(sens["shuffled"]["off_change_rel"])
    print("verdict:", uv)

    with open(os.path.join(a.out_dir, "diagnose_ablation.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader(); w.writerows(table)
    result = {"ckpt": a.ckpt, "fusion": meta["fusion"], "device": device, "render_probe": probe,
              "cache_stats": stats, "probe_stats": probe_stats, "train_cache_stats": train_stats, "render_verdict": rv,
              "sensitivity_train_dist": sens, "within_episode_spread": within, "image_use_verdict": uv}
    json.dump(result, open(os.path.join(a.out_dir, "diagnose.json"), "w"), indent=2)
    print("\nsaved:", os.path.join(a.out_dir, "diagnose.json"), "| diagnose_ablation.csv | diagnose_frames.png",
          flush=True)
    return result


# ============================================================================ use in rollouts
class PoseCorrector:
    """Load pose_regressor.pt; estimate the supplied pose's error from a few frames of one episode.

    frames: RGB uint8 [H, W, 3] oriented as the policies see them (np.flipud of env.sim.render), rendered from
    the true camera; supplied_c2w: the (possibly wrong) cam->world pose the policy would get.
    Returns corrected_c2w (for the B2 ray map), sigma_hat (t cm, r deg) for B4-estimated, and the raw outputs.
    Predictions are averaged over the frames (the camera and its error are fixed within an episode).
    """

    def __init__(self, path, device="cuda"):
        import torch
        self.torch, self.device = torch, device
        self.meta = torch.load(path, map_location="cpu", weights_only=False)
        self.model = build_model(self.meta["fusion"], pretrained=False).to(device).eval()
        self.model.load_state_dict(self.meta["model"])
        self.raymaps = RayMaps(self.meta["K"], device)
        self.R_wb = np.asarray(self.meta["R_wb"])
        self.a = self.meta.get("sigma_scale", {"t": 1 / 1.6, "r": 1 / 1.6})

    def estimate(self, frames, supplied_c2w):
        torch = self.torch
        imgs = np.stack([np.asarray(f, dtype=np.uint8) for f in frames])
        sup = np.repeat(np.asarray(supplied_c2w, dtype=np.float64)[None], len(imgs), 0)
        with torch.no_grad():
            rgb = torch.from_numpy(imgs).to(self.device).permute(0, 3, 1, 2).float() / 255
            out = self.model(rgb, self.raymaps(sup))
        mag = out["mag"].mean(0).cpu().numpy(); off = out["off"].mean(0).cpu().numpy()
        return {"corrected_c2w": correct_pose_np(supplied_c2w, off[:3], off[3:], self.R_wb),
                "sigma_hat": (float(self.a["t"] * mag[0]), float(self.a["r"] * mag[1])),
                "e_hat": (float(mag[0]), float(mag[1])), "delta_cm": off[:3], "omega_deg": off[3:]}


# ============================================================================ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--dataset_path", required=True)
    t.add_argument("--out_dir", required=True)
    t.add_argument("--cache_dir", default="/tmp/pose_regressor_cache")
    t.add_argument("--fusion", choices=["late", "early"], default="late")
    t.add_argument("--n_train", type=int, default=20_000, help="cached training frames")
    t.add_argument("--train_frames_per_cam", type=int, default=2, help="timesteps rendered per fresh camera")
    t.add_argument("--val_groups", type=int, default=300, help="validation (demo, camera) groups, 3 frames each")
    t.add_argument("--steps", type=int, default=20_000)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--w_px", type=float, default=0.02, help="weight of the reprojection loss (pixels)")
    t.add_argument("--amp", type=int, default=1, help="fp16 autocast (fine for this regressor; T4 has no bf16)")
    t.add_argument("--eval_every", type=int, default=2000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--pretrained", type=int, default=1, help="ImageNet weights for the ResNet-18 (needs internet once)")
    # training noise (team decision; default covers the eval range up to 10 cm / 10 deg, mostly small)
    t.add_argument("--noise_dist", choices=["uniform", "loguniform"], default="loguniform")
    t.add_argument("--noise_t_max", type=float, default=10.0)
    t.add_argument("--noise_r_max", type=float, default=10.0)
    t.add_argument("--noise_p_clean", type=float, default=0.2)
    t.add_argument("--noise_log_min", type=float, default=0.1)
    # B4's training noise: the sigma-scale a_j is fitted on validation errors drawn from it
    t.add_argument("--b4_dist", choices=["uniform", "loguniform"], default="uniform")
    t.add_argument("--b4_t_max", type=float, default=5.0)
    t.add_argument("--b4_r_max", type=float, default=5.0)
    t.add_argument("--b4_p_clean", type=float, default=0.25)
    r = sub.add_parser("report", help="re-run the full validation on a saved pose_regressor.pt")
    r.add_argument("--ckpt", required=True)
    r.add_argument("--dataset_path", required=True)
    r.add_argument("--out_dir", required=True)
    r.add_argument("--cache_dir", default="/tmp/pose_regressor_cache")
    r.add_argument("--val_groups", type=int, default=300)
    d = sub.add_parser("diagnose", help="are the rendered frames real, and does a trained model use the image?")
    d.add_argument("--ckpt", required=True, help="pose_regressor.pt")
    d.add_argument("--dataset_path", required=True)
    d.add_argument("--out_dir", required=True)
    d.add_argument("--cache_dir", default="/tmp/pose_regressor_diag_cache")
    d.add_argument("--val_groups", type=int, default=300)
    d.add_argument("--batch", type=int, default=64)
    d.add_argument("--amp", type=int, default=1)
    d.add_argument("--train_cache", default=None, help="optional train_<N>_imgs.npy from the training run to check too")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    elif a.cmd == "diagnose":
        diagnose(a)
    else:
        import torch
        meta = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        env = make_env(a.dataset_path)
        val = build_cache(env, a.dataset_path, os.path.join(a.cache_dir, f"val_{a.val_groups}x3"), VAL_DEMOS,
                          a.val_groups, 3, CAM_SEED_VAL, "val")
        env.close()
        model = build_model(meta["fusion"], pretrained=False).cuda()
        model.load_state_dict(meta["model"])
        os.makedirs(a.out_dir, exist_ok=True)
        report(model, meta, val, RayMaps(meta["K"], "cuda"), a.out_dir)


if __name__ == "__main__":
    main()
