"""Unit tests for pose_noise.py. CPU only; no robosuite needed.

Run from the repo root:  python -m pytest policy_robosuite/tests -q
"""
import json
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE_ROOT = os.path.dirname(HERE)
sys.path.insert(0, MODULE_ROOT)

from pose_noise import (  # noqa: E402
    PoseNoiseConfig, SPLIT_TRAIN, SPLIT_VAL, sample_noise_scales, sample_offset,
    perturb_pose, perturb_c2w, pose_error, draw_episode_view_noise, episode_view_rng,
)
from cam_embedding import PluckerEmbedder  # noqa: E402

MEAN_CHI3 = np.sqrt(8.0 / np.pi)  # E||z|| for z ~ N(0, I3), about 1.596


def _train_poses(n=20):
    with open(os.path.join(MODULE_ROOT, "camera_poses", "train_cameras.json")) as f:
        return [np.array(p) for p in json.load(f)["poses"][:n]]


def _intrinsics(fovy_deg=45.0, size=256):
    f = size / (2 * np.tan(np.deg2rad(fovy_deg) / 2))
    return np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]], dtype=np.float32)


def _plucker(embedder, c2w):
    """Same tensor path as EpisodicDataset.__getitem__ (float64 numpy -> float32 tensor)."""
    K = torch.from_numpy(_intrinsics()).unsqueeze(0).float()
    T = torch.from_numpy(c2w).unsqueeze(0).float()
    with torch.no_grad():
        return embedder(K, T)["plucker"][0]


@pytest.fixture(scope="module")
def embedder():
    return PluckerEmbedder(img_size=256, device="cpu")


# --- sigma = 0 reproduces B2 ---------------------------------------------------

def test_zero_offset_is_bit_identical(embedder):
    for c2w in _train_poses(5):
        R, t = c2w[:3, :3], c2w[:3, 3]
        R2, t2 = perturb_pose(R, t, np.zeros(3), np.zeros(3))
        assert np.array_equal(R2, R) and np.array_equal(t2, t)
        noisy = perturb_c2w(c2w, np.zeros(3), np.zeros(3), R_world_base=np.eye(3))
        assert noisy.dtype == c2w.dtype
        assert torch.equal(_plucker(embedder, noisy), _plucker(embedder, c2w))


def test_clean_episode_draw_is_bit_identical(embedder):
    cfg = PoseNoiseConfig(enabled=True, p_clean=1.0)
    c2w = _train_poses(1)[0]
    for demo in range(20):
        noise = draw_episode_view_noise(cfg, episode_view_rng(0, SPLIT_TRAIN, demo, demo, 3))
        assert noise["sigma_t_cm"] == 0.0 and noise["sigma_r_deg"] == 0.0
        noisy = perturb_c2w(c2w, noise["delta_m"], noise["omega_rad"])
        assert torch.equal(_plucker(embedder, noisy), _plucker(embedder, c2w))


def test_nonzero_offset_changes_ray_map(embedder):
    c2w = _train_poses(1)[0]
    noisy = perturb_c2w(c2w, np.array([0.01, 0, 0]), np.deg2rad([0, 2.0, 0]))
    assert not torch.allclose(_plucker(embedder, noisy), _plucker(embedder, c2w))


# --- distribution checks -------------------------------------------------------

@pytest.mark.parametrize("sigma_t_cm,sigma_r_deg", [(0.5, 1.0), (2.0, 5.0)])
def test_mean_magnitudes(sigma_t_cm, sigma_r_deg):
    rng = np.random.default_rng(0)
    c2w = _train_poses(1)[0]
    R, t = c2w[:3, :3], c2w[:3, 3]
    e_t, e_r = [], []
    for _ in range(10_000):
        delta, omega = sample_offset(rng, sigma_t_cm, sigma_r_deg)
        R2, t2 = perturb_pose(R, t, delta, omega)
        et, er = pose_error(R, t, R2, t2)
        e_t.append(et)
        e_r.append(er)
    # Standard error of the mean is about 0.4%; allow 2%.
    assert np.mean(e_t) == pytest.approx(MEAN_CHI3 * sigma_t_cm, rel=0.02)
    assert np.mean(e_r) == pytest.approx(MEAN_CHI3 * sigma_r_deg, rel=0.02)


def test_units_cm_and_deg():
    rng = np.random.default_rng(1)
    deltas, omegas = zip(*(sample_offset(rng, 1.0, 1.0) for _ in range(20_000)))
    assert np.std(np.concatenate(deltas)) == pytest.approx(0.01, rel=0.03)            # 1 cm -> 0.01 m
    assert np.std(np.concatenate(omegas)) == pytest.approx(np.deg2rad(1.0), rel=0.03)  # 1 deg -> rad


def test_scale_sampling():
    rng = np.random.default_rng(2)
    draws = np.array([sample_noise_scales(rng) for _ in range(20_000)])
    clean = (draws[:, 0] == 0) & (draws[:, 1] == 0)
    assert clean.mean() == pytest.approx(0.25, abs=0.015)
    noisy = draws[~clean]
    assert noisy[:, 0].min() >= 0 and noisy[:, 0].max() <= 2.0
    assert noisy[:, 1].min() >= 0 and noisy[:, 1].max() <= 5.0
    assert noisy[:, 0].mean() == pytest.approx(1.0, abs=0.03)
    assert noisy[:, 1].mean() == pytest.approx(2.5, abs=0.06)
    assert abs(np.corrcoef(noisy[:, 0], noisy[:, 1])[0, 1]) < 0.03  # independent


# --- geometry -----------------------------------------------------------------

def test_rotation_stays_orthonormal():
    rng = np.random.default_rng(3)
    for c2w in _train_poses(20):
        for _ in range(50):
            delta, omega = sample_offset(rng, 5.0, 10.0)
            R2, _ = perturb_pose(c2w[:3, :3], c2w[:3, 3], delta, omega)
            assert np.allclose(R2.T @ R2, np.eye(3), atol=1e-12)
            assert np.linalg.det(R2) == pytest.approx(1.0, abs=1e-12)


def test_pose_error_recovers_offset():
    rng = np.random.default_rng(4)
    c2w = _train_poses(1)[0]
    R, t = c2w[:3, :3], c2w[:3, 3]
    for _ in range(100):
        delta, omega = sample_offset(rng, 2.0, 5.0)
        R2, t2 = perturb_pose(R, t, delta, omega)
        et, er = pose_error(R, t, R2, t2)
        assert et == pytest.approx(np.linalg.norm(delta) * 100, rel=1e-9)
        assert er == pytest.approx(np.degrees(np.linalg.norm(omega)), rel=1e-7)


def test_rotation_is_in_camera_axes():
    """A twist about the camera's own z axis must leave the optical axis (camera -z) unchanged.
    With left-multiplication (world axes) it would not."""
    c2w = _train_poses(1)[0]
    R, t = c2w[:3, :3], c2w[:3, 3]
    R2, _ = perturb_pose(R, t, np.zeros(3), np.array([0, 0, np.deg2rad(5)]))
    assert np.allclose(R2[:, 2], R[:, 2], atol=1e-12)
    assert not np.allclose(R2[:, 0], R[:, 0])


def test_translation_is_in_base_axes():
    R_wb = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)  # base yawed 90 deg in world
    c2w = _train_poses(1)[0]
    _, t2 = perturb_pose(c2w[:3, :3], c2w[:3, 3], np.array([0.01, 0, 0]), np.zeros(3), R_world_base=R_wb)
    assert np.allclose(t2 - c2w[:3, 3], [0, 0.01, 0])


# --- keying / persistence --------------------------------------------------------

def test_same_key_same_draw_and_keys_are_independent():
    cfg = PoseNoiseConfig(enabled=True)
    a = draw_episode_view_noise(cfg, episode_view_rng(0, SPLIT_TRAIN, 7, 21, 5))
    b = draw_episode_view_noise(cfg, episode_view_rng(0, SPLIT_TRAIN, 7, 21, 5))
    for k in a:
        assert np.array_equal(a[k], b[k])
    others = [
        episode_view_rng(1, SPLIT_TRAIN, 7, 21, 5),  # seed
        episode_view_rng(0, SPLIT_VAL, 7, 21, 5),    # split
        episode_view_rng(0, SPLIT_TRAIN, 8, 21, 5),  # demo
        episode_view_rng(0, SPLIT_TRAIN, 7, 22, 5),  # view
        episode_view_rng(0, SPLIT_TRAIN, 7, 21, 6),  # epoch
    ]
    for rng in others:
        c = draw_episode_view_noise(cfg, rng)
        assert not np.array_equal(a["delta_m"], c["delta_m"])


def test_offset_direction_independent_of_scale():
    """Offsets are scale * fixed normals, so B3/B4 and the 0.5x/2x eval modes share directions."""
    r1, r2 = np.random.default_rng(9), np.random.default_rng(9)
    d1, w1 = sample_offset(r1, 1.0, 2.0)
    d2, w2 = sample_offset(r2, 2.0, 4.0)
    assert np.allclose(d2, 2 * d1) and np.allclose(w2, 2 * w1)


# --- log-uniform scale option -------------------------------------------------------

def test_uniform_default_matches_previous_sampler():
    """The default must reproduce the original sampler draw for draw (old runs stay reproducible)."""
    r_new, r_old = np.random.default_rng(11), np.random.default_rng(11)
    for _ in range(2000):
        new = sample_noise_scales(r_new, 0.25, 2.0, 5.0)
        u, t, r = r_old.random(), r_old.uniform(0.0, 2.0), r_old.uniform(0.0, 5.0)
        assert new == ((0.0, 0.0) if u < 0.25 else (t, r))


def test_loguniform_scale_sampling():
    rng = np.random.default_rng(3)
    draws = np.array([sample_noise_scales(rng, 0.3, 5.0, 5.0, "loguniform", 0.1) for _ in range(40_000)])
    clean = (draws[:, 0] == 0) & (draws[:, 1] == 0)
    assert clean.mean() == pytest.approx(0.3, abs=0.012)
    noisy = draws[~clean]
    assert noisy.min() >= 0.1 and noisy.max() < 5.0
    # log sigma is uniform on [log 0.1, log 5]: P(sigma < 1) = log(10) / log(50) ~ 0.589
    for col in (0, 1):
        assert (noisy[:, col] < 1.0).mean() == pytest.approx(np.log(10) / np.log(50), abs=0.012)
        assert np.median(noisy[:, col]) == pytest.approx(np.sqrt(0.1 * 5.0), rel=0.04)
    assert abs(np.corrcoef(np.log(noisy[:, 0]), np.log(noisy[:, 1]))[0, 1]) < 0.03


def test_loguniform_keeps_offset_directions():
    """Same RNG key -> same clean/noisy decision and same offset directions for both distributions."""
    for key in range(50):
        u = draw_episode_view_noise(PoseNoiseConfig(enabled=True, p_clean=0.3, sigma_t_max_cm=5, sigma_r_max_deg=5),
                                    episode_view_rng(0, SPLIT_TRAIN, key, 0, 1))
        g = draw_episode_view_noise(PoseNoiseConfig(enabled=True, p_clean=0.3, sigma_t_max_cm=5, sigma_r_max_deg=5,
                                                    sigma_dist="loguniform"),
                                    episode_view_rng(0, SPLIT_TRAIN, key, 0, 1))
        assert (u["sigma_t_cm"] == 0) == (g["sigma_t_cm"] == 0)
        if g["sigma_t_cm"] > 0:
            assert np.allclose(u["delta_m"] / u["sigma_t_cm"], g["delta_m"] / g["sigma_t_cm"])
            assert np.allclose(u["omega_rad"] / u["sigma_r_deg"], g["omega_rad"] / g["sigma_r_deg"])


def test_bad_sigma_dist_is_rejected():
    with pytest.raises(ValueError):
        PoseNoiseConfig(enabled=True, sigma_dist="gaussian")
    with pytest.raises(ValueError):
        PoseNoiseConfig(enabled=True, sigma_dist="loguniform", sigma_log_min=0.0)
