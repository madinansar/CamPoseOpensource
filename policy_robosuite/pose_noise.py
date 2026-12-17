"""Camera-pose noise for B3/B4 (uncertainty-aware camera conditioning).

Only the pose used to build the Plücker ray map is perturbed; RGB is still
rendered from the true pose.

Conventions (as in this repo):
  * Camera poses are cam->world 4x4 matrices in MuJoCo/OpenGL camera axes
    (+x right, +y up, camera looks down -z). Units: meters.
  * Translation noise delta is expressed in ROBOT-BASE axes and given in meters
    inside the code (the spec's cm are converted here).
  * Rotation noise omega is a rotation vector in CAMERA axes, in radians,
    applied by right-multiplication: R' = R @ exp([omega]_x).

With the pose given in world coordinates and the base->world rotation R_wb,
perturbing in base coordinates and mapping back to world reduces to
    t'_w = t_w + R_wb @ delta,     R'_w = R_w @ exp([omega]_x).

Noise is isotropic, so neither R_wb nor the camera-axis convention changes the
distribution of the perturbation; they only fix which concrete offset a given
random draw produces.

Every random draw is made unconditionally and in a fixed order (clean coin,
sigma_t, sigma_r, 3 normals for delta, 3 normals for omega), so a given
(seed, split, demo, camera, epoch) key yields the same offset directions in B3
and B4, and the eval "0.5x / 2x scale" modes can rescale scales without
touching the stored offset.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.spatial.transform import Rotation

CM_PER_M = 100.0

# Split tags used in the RNG key, so train and val draws never collide.
SPLIT_TRAIN = 0
SPLIT_VAL = 1


@dataclass(frozen=True)
class PoseNoiseConfig:
    enabled: bool = False
    p_clean: float = 0.25
    sigma_t_max_cm: float = 2.0
    sigma_r_max_deg: float = 5.0
    # True: re-draw (scales and offset) every epoch, still one draw per
    # (episode, view) within that epoch. False: one draw for the whole run.
    redraw_per_epoch: bool = True

    def to_dict(self):
        return asdict(self)


# --- sampling ---------------------------------------------------------------

def sample_noise_scales(rng, p_clean=0.25, sigma_t_max_cm=2.0, sigma_r_max_deg=5.0):
    """Per-episode generating scales (sigma_t in cm, sigma_r in degrees).

    With probability p_clean the episode is clean (0, 0). Otherwise
    sigma_t ~ U[0, sigma_t_max_cm] and sigma_r ~ U[0, sigma_r_max_deg],
    independently. All three draws are always consumed.
    """
    u_clean = rng.random()
    sigma_t_cm = rng.uniform(0.0, sigma_t_max_cm)
    sigma_r_deg = rng.uniform(0.0, sigma_r_max_deg)
    if u_clean < p_clean:
        return 0.0, 0.0
    return float(sigma_t_cm), float(sigma_r_deg)


def sample_offset(rng, sigma_t_cm, sigma_r_deg):
    """Draw delta ~ N(0, sigma_t^2 I3) [returned in m] and omega ~ N(0, sigma_r^2 I3) [returned in rad]."""
    z_t = rng.standard_normal(3)
    z_r = rng.standard_normal(3)
    delta_m = z_t * (sigma_t_cm / CM_PER_M)
    omega_rad = z_r * np.deg2rad(sigma_r_deg)
    return delta_m, omega_rad


def draw_episode_view_noise(cfg: PoseNoiseConfig, rng):
    """Scales plus offset for one (episode, view). Returns a dict."""
    sigma_t_cm, sigma_r_deg = sample_noise_scales(
        rng, cfg.p_clean, cfg.sigma_t_max_cm, cfg.sigma_r_max_deg
    )
    delta_m, omega_rad = sample_offset(rng, sigma_t_cm, sigma_r_deg)
    return {
        "sigma_t_cm": sigma_t_cm,
        "sigma_r_deg": sigma_r_deg,
        "delta_m": delta_m,
        "omega_rad": omega_rad,
    }


def episode_view_rng(seed, split, demo_idx, cam_idx, epoch=0):
    """Independent RNG keyed on (run seed, split, global demo index, camera index, epoch).

    Uses its own generator, so it never touches the global numpy/torch/random
    streams that the rest of the data pipeline (timestep, crop, camera choice) uses.
    """
    key = [int(seed), int(split), int(demo_idx), int(cam_idx), int(epoch)]
    if min(key) < 0:
        raise ValueError(f"RNG key entries must be non-negative, got {key}")
    return np.random.default_rng(np.random.SeedSequence(key))


# --- applying ---------------------------------------------------------------

def perturb_pose(R, t, delta, omega, R_world_base=None):
    """Return (R', t') with t' = t + R_wb @ delta and R' = R @ exp([omega]_x).

    R, t: cam->world rotation (3,3) and translation (3,) in meters.
    delta: translation offset in base axes, meters. omega: rotvec in camera axes, radians.
    R_world_base: base->world rotation; identity if None (base axes == world axes).
    A zero offset returns copies of the inputs unchanged (bit-identical).
    """
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    omega = np.asarray(omega, dtype=np.float64)

    if not np.any(delta) and not np.any(omega):
        return R.copy(), t.copy()

    d_world = delta if R_world_base is None else np.asarray(R_world_base, dtype=np.float64) @ delta
    R_new = R @ Rotation.from_rotvec(omega).as_matrix()
    t_new = t + d_world
    return R_new, t_new


def perturb_c2w(c2w, delta, omega, R_world_base=None):
    """4x4 version of perturb_pose; returns a new float64 array."""
    c2w = np.asarray(c2w, dtype=np.float64)
    if not np.any(delta) and not np.any(omega):
        return c2w.copy()
    R_new, t_new = perturb_pose(c2w[:3, :3], c2w[:3, 3], delta, omega, R_world_base)
    out = c2w.copy()
    out[:3, :3] = R_new
    out[:3, 3] = t_new
    return out


def pose_error(R, t, R_new, t_new):
    """Error magnitudes between true (R, t) and supplied (R', t').

    e_t: ||t' - t|| in cm (frame-independent). e_r: angle of R^T R' in degrees.
    These are also the regressor targets.
    """
    R = np.asarray(R, dtype=np.float64)
    R_new = np.asarray(R_new, dtype=np.float64)
    e_t_cm = float(np.linalg.norm(np.asarray(t_new, dtype=np.float64) - np.asarray(t, dtype=np.float64)) * CM_PER_M)
    # Rotation.magnitude() is accurate for small angles, unlike arccos of the trace.
    e_r_deg = float(np.degrees(Rotation.from_matrix(R.T @ R_new).magnitude()))
    return e_t_cm, e_r_deg
