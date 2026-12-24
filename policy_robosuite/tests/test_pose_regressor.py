"""Unit tests for pose_regressor.py. CPU only; no robosuite or downloads needed.

Run from the repo root:  python -m pytest policy_robosuite/tests -q
"""
import json
import os
import sys

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE_ROOT = os.path.dirname(HERE)
sys.path.insert(0, MODULE_ROOT)

import pose_regressor as pr  # noqa: E402
from pose_noise import pose_error  # noqa: E402

R_WB = Rotation.from_euler("z", 30, degrees=True).as_matrix()
F = 309.0


def _poses(n=8, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([pr.sample_camera_pose(rng) for _ in range(n)])


def test_camera_sampler_matches_train_camera_distribution():
    P = _poses(4000)
    ref = np.array(json.load(open(os.path.join(MODULE_ROOT, "camera_poses", "train_cameras.json")))["poses"])
    for k in range(3):   # camera positions cover the same box
        assert abs(P[:, k, 3].min() - ref[:, k, 3].min()) < 0.05
        assert abs(P[:, k, 3].max() - ref[:, k, 3].max()) < 0.05
    for T in P[:50]:     # rotation part is orthonormal, right-handed; camera looks at the workspace
        R = T[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1)
        to_center = np.array(pr.CAM_CFG["workspace_center"]) - T[:3, 3]
        assert np.dot(-R[:, 2], to_center / np.linalg.norm(to_center)) > 0.95


def test_so3_exp_matches_scipy_and_is_stable_at_zero():
    w = torch.tensor(np.random.default_rng(1).normal(size=(20, 3)) * 0.3, dtype=torch.float64)
    w[0] = 0
    w[1] = 1e-7
    ref = Rotation.from_rotvec(w.numpy()).as_matrix()
    assert np.allclose(pr.so3_exp(w).numpy(), ref, atol=1e-10)
    g = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    pr.so3_exp(g).sum().backward()
    assert torch.isfinite(g.grad).all()


@pytest.mark.parametrize("seed", range(5))
def test_correction_exactly_inverts_noise(seed):
    rng = np.random.default_rng(seed)
    T = pr.sample_camera_pose(rng)
    d, o = rng.normal(size=3) * 3, rng.normal(size=3) * 4
    S = pr.noisy_pose(T, d, o, R_WB)
    e_t, e_r = pose_error(T[:3, :3], T[:3, 3], S[:3, :3], S[:3, 3])
    assert np.isclose(e_t, np.linalg.norm(d)) and np.isclose(e_r, np.linalg.norm(o))   # the regressor's targets
    C = pr.correct_pose_np(S, d, o, R_WB)
    assert np.allclose(C, T, atol=1e-10)
    Rc, tc = pr.correct_pose_torch(torch.tensor(S[None]), torch.tensor(d[None]), torch.tensor(o[None]),
                                   torch.tensor(R_WB))
    assert np.allclose(Rc[0].numpy(), T[:3, :3], atol=1e-10) and np.allclose(tc[0].numpy(), T[:3, 3], atol=1e-10)


def test_rot_angle_and_reprojection():
    P = torch.tensor(_poses(6))
    R, t = P[:, :3, :3], P[:, :3, 3]
    pts = torch.tensor(pr.SCENE_POINTS, dtype=torch.float64)
    assert torch.allclose(pr.reproj_px(pts, R, t, R, t, F), torch.zeros(6, dtype=torch.float64))
    uv = pr.project(pts, R, t, F)
    assert ((uv > -64) & (uv < 320)).float().mean() > 0.9          # workspace is (mostly) in view
    w = torch.tensor([[0.0, np.radians(1.0), 0.0]], dtype=torch.float64).expand(6, 3)
    R2 = R @ pr.so3_exp(w)
    assert torch.allclose(pr.rot_angle_deg(R, R2), torch.ones(6, dtype=torch.float64), atol=1e-9)
    px = pr.reproj_px(pts, R, t, R2, t, F)                          # 1 deg ~ f * pi/180 ~ 5.4 px
    assert torch.all((px > 4.5) & (px < 6.5))


def test_fixed_noise_conditions():
    rng = np.random.default_rng(0)
    d, o, st, sr = pr.fixed_noise(rng, "rot", 2.0)
    assert not d.any() and o.any() and (st, sr) == (0.0, 2.0)
    d, o, st, sr = pr.fixed_noise(rng, "trans", 5.0)
    assert d.any() and not o.any() and (st, sr) == (5.0, 0.0)


def test_draw_noise_units_follow_pose_noise():
    cfg = pr.noise_cfg("loguniform", 10, 10, 0.0, 0.1)
    rng = np.random.default_rng(0)
    draws = [pr.draw_noise(rng, cfg) for _ in range(4000)]
    ratio_t = np.array([np.linalg.norm(d) / st for d, _, st, _ in draws])   # actual / per-axis sigma ~ 1.6
    ratio_r = np.array([np.linalg.norm(o) / sr for _, o, _, sr in draws])
    assert abs(ratio_t.mean() - 1.596) < 0.05 and abs(ratio_r.mean() - 1.596) < 0.05
    med = pr.training_median(cfg, n=20_000)
    assert 0.5 < med[1] < 3.0     # log-uniform 0.1-10: median actual error ~1.6 deg


def test_fit_scale_recovers_known_factor():
    rng = np.random.default_rng(0)
    sigma = rng.uniform(0, 5, 500)
    e_hat = sigma * 1.6 * (1 + 0.05 * rng.normal(size=500))
    s = pr.fit_scale(e_hat, sigma)
    assert abs(s["a"] - 1 / 1.6) < 0.01 and s["oof_rmse_fit"] < 0.2


@pytest.mark.parametrize("fusion", ["late", "early"])
def test_model_shapes_and_gradients(fusion):
    m = pr.build_model(fusion, pretrained=False)
    rgb, ray = torch.rand(2, 3, 256, 256), torch.randn(2, 6, 256, 256)
    out = m(rgb, ray)
    assert out["mag"].shape == (2, 2) and out["off"].shape == (2, 6) and (out["mag"] >= 0).all()
    (out["mag"].sum() + out["off"].sum()).backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


def test_evaluate_and_corrector_end_to_end_on_cpu(tmp_path):
    """Tiny synthetic validation set: runs evaluate(), fit_scale on its output, saves and reloads PoseCorrector."""
    K = np.array([[F, 0, 128], [0, F, 128], [0, 0, 1]], dtype=np.float32)
    P = _poses(4)
    val = {"imgs": np.random.default_rng(0).integers(0, 255, (12, 256, 256, 3), dtype=np.uint8),
           "c2w": np.repeat(P, 3, 0), "group": np.repeat(np.arange(4), 3)}
    model = pr.build_model("late", pretrained=False)
    rays = pr.RayMaps(K, "cpu")
    tcfg = pr.noise_cfg("loguniform", 10, 10, 0.2, 0.1)
    bcfg = pr.noise_cfg("uniform", 5, 5, 0.25, 0.1)
    rows, raw = pr.evaluate(model, val, pr.val_conditions(tcfg, bcfg), rays, R_WB, K, np.array([1.0, 1.0]),
                            batch=6, device="cpu", amp=False)
    by = {r["condition"]: r for r in rows}
    assert by["clean"]["rot_before_median"] == 0 and by["rot_5deg"]["rot_before_median"] > 2
    assert by["trans_5cm"]["rot_before_median"] == 0 and by["trans_5cm"]["trans_before_median"] > 2
    # an untrained offset head outputs ~0, so "after" ~ "before"
    assert abs(by["rot_5deg"]["rot_after_avg_median"] - by["rot_5deg"]["rot_before_median"]) < 0.5
    assert raw["b4_dist"]["e_hat_group"].shape == (4, 2)
    meta = {"model": model.state_dict(), "fusion": "late", "R_wb": R_WB, "K": K, "sigma_scale": {"t": 0.6, "r": 0.6}}
    torch.save(meta, tmp_path / "pose_regressor.pt")
    pc = pr.PoseCorrector(str(tmp_path / "pose_regressor.pt"), device="cpu")
    est = pc.estimate(list(val["imgs"][:3]), P[0])
    assert est["corrected_c2w"].shape == (4, 4) and len(est["sigma_hat"]) == 2


def test_train_loop_smoke_with_fake_simulator(tmp_path, monkeypatch):
    """A few training steps + quick eval + final report + resume, with rendering replaced by random images."""
    import types
    K = np.array([[F, 0, 128], [0, F, 128], [0, 0, 1]], dtype=np.float32)

    class FakeEnv:
        def close(self):
            pass

    def fake_cache(env, dataset_path, path, demos, n_groups, fpg, cam_seed, what):
        rng = np.random.default_rng(cam_seed)
        P = np.stack([pr.sample_camera_pose(rng) for _ in range(n_groups)])
        n = n_groups * fpg
        return {"imgs": rng.integers(0, 255, (n, 256, 256, 3), dtype=np.uint8), "c2w": np.repeat(P, fpg, 0),
                "group": np.repeat(np.arange(n_groups), fpg)}

    monkeypatch.setattr(pr, "make_env", lambda path: FakeEnv())
    monkeypatch.setattr(pr, "intrinsics", lambda env: K)
    monkeypatch.setattr(pr, "build_cache", fake_cache)
    monkeypatch.setitem(sys.modules, "utils", types.SimpleNamespace(_get_robot_base_rotation=lambda env: R_WB))
    monkeypatch.setattr(pr, "training_median", lambda cfg, n=0, seed=0: np.array([1.0, 1.0]))
    args = dict(dataset_path="x.hdf5", out_dir=str(tmp_path), cache_dir=str(tmp_path), fusion="late", n_train=8,
                train_frames_per_cam=2, val_groups=2, steps=3, batch=2, lr=1e-4, w_px=0.02, amp=1, eval_every=2,
                seed=0, pretrained=0, noise_dist="loguniform", noise_t_max=10.0, noise_r_max=10.0,
                noise_p_clean=0.2, noise_log_min=0.1, b4_dist="uniform", b4_t_max=5.0, b4_r_max=5.0, b4_p_clean=0.25)
    pr.train(argparse_ns(args))
    for f in ("pose_regressor.pt", "best_model.pt", "last.pt", "regressor_report.csv", "regressor_report.json"):
        assert (tmp_path / f).exists(), f
    meta = torch.load(tmp_path / "pose_regressor.pt", map_location="cpu", weights_only=False)
    assert set(meta["sigma_scale"]) == {"t", "r"} and len(meta["val_rows"]) == 13
    args["steps"] = 4                       # resume from last.pt (step 3) and finish
    pr.train(argparse_ns(args))
    assert torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=False)["step"] == 4


def argparse_ns(d):
    import argparse
    return argparse.Namespace(**d)


# ---------------------------------------------------------------------------- diagnostics
def test_image_stats_flags_blank_and_duplicate_frames():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(4), 3)
    real = rng.integers(0, 255, (12, 32, 32, 3), dtype=np.uint8)
    s = pr.image_stats(real, groups)
    assert s["frac_blank"] == 0 and s["frac_unique"] == 1 and s["between_group_absdiff"] > 10
    assert pr.render_verdict(s).startswith("OK")
    blank = np.full_like(real, 128)
    s = pr.image_stats(blank, groups)
    assert s["frac_blank"] == 1 and s["frac_unique"] < 0.1 and s["between_group_absdiff"] == 0
    assert pr.render_verdict(s).startswith("PROBLEM")


def test_shuffled_index_takes_images_from_another_group():
    groups = np.repeat(np.arange(5), 3)
    idx = pr.shuffled_index(groups)
    assert sorted(idx) == list(range(15))                      # a permutation of the frames
    assert np.all(groups[idx] != groups)                       # every frame gets another camera's image
    assert np.all(idx - np.searchsorted(groups, groups[idx]) == np.arange(15) % 3)   # same timestep slot


class _RayOnly(torch.nn.Module):
    """Stub regressor that ignores the image (what a pose-prior shortcut looks like)."""
    def __init__(self, use_image=False):
        super().__init__()
        self.use_image = use_image

    def forward(self, rgb, ray):
        h = ray.mean((2, 3))                                    # [B, 6], depends on the supplied pose only
        if self.use_image:
            h = h + rgb.mean((2, 3)).repeat(1, 2) * 10
        return {"mag": h[:, :2].abs(), "off": h}


@pytest.mark.parametrize("use_image", [False, True])
def test_output_sensitivity_separates_image_use(use_image):
    K = np.array([[F, 0, 128], [0, F, 128], [0, 0, 1]], dtype=np.float32)
    P = _poses(6)
    groups = np.repeat(np.arange(6), 3)
    imgs = np.broadcast_to((np.arange(18) * 14).astype(np.uint8)[:, None, None, None], (18, 256, 256, 3)).copy()
    val = {"imgs": imgs, "c2w": np.repeat(P, 3, 0), "group": groups}     # every frame a different brightness
    _, _, sup, _ = pr._supplied_poses(val, "rot_5deg", ("fixed", "rot", 5.0), R_WB)
    sens, within = pr.output_sensitivity(_RayOnly(use_image), pr.RayMaps(K, "cpu"), val, sup,
                                         {"shuffled": imgs[pr.shuffled_index(groups)]}, 6, "cpu", False)
    if use_image:
        assert sens["shuffled"]["off_change_rel"] > 0.25 and within > 0
        assert pr.image_use_verdict(sens["shuffled"]["off_change_rel"]) == "uses the image"
    else:
        assert sens["shuffled"]["off_change_rel"] < 1e-6 and within < 1e-6
        assert pr.image_use_verdict(sens["shuffled"]["off_change_rel"]).startswith("IGNORES")


def test_diagnose_end_to_end_with_fake_simulator(tmp_path, monkeypatch):
    K = np.array([[F, 0, 128], [0, F, 128], [0, 0, 1]], dtype=np.float32)

    class FakeEnv:
        def close(self):
            pass

    def fake_cache(env, dataset_path, path, demos, n_groups, fpg, cam_seed, what):
        rng = np.random.default_rng(cam_seed)
        P = np.stack([pr.sample_camera_pose(rng) for _ in range(n_groups)])
        n = n_groups * fpg
        return {"imgs": rng.integers(0, 255, (n, 256, 256, 3), dtype=np.uint8), "c2w": np.repeat(P, fpg, 0),
                "group": np.repeat(np.arange(n_groups), fpg)}

    monkeypatch.setattr(pr, "make_env", lambda path: FakeEnv())
    monkeypatch.setattr(pr, "build_cache", fake_cache)
    monkeypatch.setattr(pr, "render_probe", lambda env, path: (
        {"renderer": "fake", "ms_per_frame": 1.0, "frames": 4},
        np.random.default_rng(1).integers(0, 255, (4, 256, 256, 3), dtype=np.uint8)))
    model = pr.build_model("late", pretrained=False)
    meta = {"model": model.state_dict(), "fusion": "late", "R_wb": R_WB, "K": K,
            "train_noise": pr.noise_cfg("loguniform", 10, 10, 0.2, 0.1).to_dict(),
            "b4_noise": pr.noise_cfg("uniform", 5, 5, 0.25, 0.1).to_dict(), "training_median": [1.0, 1.0]}
    torch.save(meta, tmp_path / "pose_regressor.pt")
    train_cache = tmp_path / "train_8_imgs.npy"
    np.save(train_cache, np.random.default_rng(2).integers(0, 255, (8, 256, 256, 3), dtype=np.uint8))
    args = argparse_ns(dict(ckpt=str(tmp_path / "pose_regressor.pt"), dataset_path="x.hdf5",
                            out_dir=str(tmp_path / "diag"), cache_dir=str(tmp_path), val_groups=4, batch=6, amp=1,
                            train_cache=str(train_cache)))
    res = pr.diagnose(args)
    for f in ("diagnose.json", "diagnose_ablation.csv", "diagnose_frames.png", "diagnose_train_frames.png"):
        assert (tmp_path / "diag" / f).exists(), f
    assert res["render_verdict"].startswith("OK") and res["train_cache_stats"]["frames"] == 8
    assert set(res["sensitivity_train_dist"]) == {"shuffled", "black"}
    rows = list(__import__("csv").DictReader(open(tmp_path / "diag" / "diagnose_ablation.csv")))
    assert len(rows) == 3 * len(pr.ABLATION_CONDS) and {r["images"] for r in rows} == {"real", "shuffled", "black"}


def test_render_reattaches_gl_context_every_frame():
    """Kaggle bug: a garbage-collected old context detached the current one, so renders returned garbage."""
    import types
    calls = []
    ctx = types.SimpleNamespace(gl_ctx=types.SimpleNamespace(make_current=lambda: calls.append("current")))
    model = types.SimpleNamespace(camera_name2id=lambda name: 0, cam_pos=np.zeros((1, 3)), cam_quat=np.zeros((1, 4)))

    def fake_render(camera_name, height, width, depth):
        calls.append("render")
        return np.zeros((height, width, 3), np.uint8)

    sim = types.SimpleNamespace(_render_context_offscreen=ctx, model=model, set_state_from_flattened=lambda s: None,
                                forward=lambda: None, render=fake_render)
    env = types.SimpleNamespace(sim=sim)
    for _ in range(2):
        pr.render(env, None, _poses(1)[0])
    assert calls == ["current", "render", "current", "render"]


def test_cache_check_stops_on_garbage_frames():
    groups = np.repeat(np.arange(10), 2)
    same = np.repeat(np.random.default_rng(0).integers(0, 255, (1, 256, 256, 3), dtype=np.uint8), 20, 0)
    with pytest.raises(RuntimeError, match="rendering is broken"):
        pr.assert_real_frames(same, groups, "train")
    real = np.random.default_rng(1).integers(0, 255, (20, 256, 256, 3), dtype=np.uint8)
    assert pr.assert_real_frames(real, groups, "train")["frac_unique"] == 1.0


def test_resume_ignores_checkpoints_from_before_the_render_fix(tmp_path, monkeypatch, capsys):
    torch.save({"step": 20000, "best": 1.0, "model": {}, "opt": {}, "sched": {}, "scaler": {}}, tmp_path / "last.pt")
    test_train_loop_smoke_with_fake_simulator(tmp_path, monkeypatch)      # trains 3 + 1 steps from scratch
    assert "IGNORING" in capsys.readouterr().out
    assert (tmp_path / "last.pt.before_render_fix").exists()


def _fake_env(blank_with_msaa, blank_without=False, garbage=False):
    import types
    quality = types.SimpleNamespace(offsamples=4)
    model = types.SimpleNamespace(_model=types.SimpleNamespace(vis=types.SimpleNamespace(quality=quality)),
                                  camera_name2id=lambda name: 0, cam_pos=np.zeros((1, 3)))
    rebuilt = []
    ctx = types.SimpleNamespace(gl_ctx=types.SimpleNamespace(make_current=lambda: None),
                                con=types.SimpleNamespace(free=lambda: None),
                                _set_mujoco_context_and_buffers=lambda: rebuilt.append(True))

    def render(camera_name, height, width, depth):
        blank = (blank_with_msaa and quality.offsamples > 0) or (blank_without and quality.offsamples == 0)
        if blank:
            return np.zeros((height, width, 3), np.uint8)
        seed = 0 if garbage else int(1000 * model.cam_pos[0, 1])      # a real renderer: image depends on camera
        return np.random.default_rng(seed).integers(0, 255, (height, width, 3), dtype=np.uint8)

    sim = types.SimpleNamespace(_render_context_offscreen=ctx, model=model, render=render, forward=lambda: None)
    return types.SimpleNamespace(sim=sim), quality, rebuilt


def test_check_renderer_turns_msaa_off_only_when_frames_are_blank(monkeypatch):
    """Kaggle: Mesa llvmpipe returned blank frames with MSAA; the team's OSMesa hotfix sets offsamples = 0."""
    monkeypatch.setattr(pr, "gl_make_current", lambda env: None)
    monkeypatch.setattr(pr, "renderer_name", lambda: "fake")
    env, q, rebuilt = _fake_env(blank_with_msaa=False)
    assert pr.check_renderer(env)["msaa"] and q.offsamples == 4 and not rebuilt     # GPU: untouched
    env, q, rebuilt = _fake_env(blank_with_msaa=True)
    assert not pr.check_renderer(env)["msaa"] and q.offsamples == 0 and rebuilt     # software GL: rebuilt
    env, q, rebuilt = _fake_env(blank_with_msaa=True, blank_without=True)
    with pytest.raises(RuntimeError, match="blank frames.*also without MSAA"):
        pr.check_renderer(env)


def test_check_renderer_rejects_identical_garbage_frames(monkeypatch):
    """Kaggle run 3: leftover memory (mean ~58, std ~76) is not blank, but identical for every camera."""
    monkeypatch.setattr(pr, "gl_make_current", lambda env: None)
    monkeypatch.setattr(pr, "renderer_name", lambda: "fake")
    env, q, rebuilt = _fake_env(blank_with_msaa=False, garbage=True)
    with pytest.raises(RuntimeError, match="same image"):
        pr.check_renderer(env)
    assert rebuilt                        # tried without MSAA first
