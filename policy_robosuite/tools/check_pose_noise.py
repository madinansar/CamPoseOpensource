"""Visual and loader-level checks for the B3 pose-noise augmentation.

  raymap (CPU, no robosuite):
      python policy_robosuite/tools/check_pose_noise.py raymap --cam 0 --sigma_t_cm 2 --sigma_r_deg 5
    Saves clean | noisy ray-direction maps (direction as color) and the moment maps.

  loader (GPU + robosuite + demos, run it on Kaggle before the pilot):
      python policy_robosuite/tools/check_pose_noise.py loader --dataset_suffix liftrand_eef_delta
    Builds EpisodicDataset with pose noise off and on from the same global RNG state and asserts that
      * RGB, qpos, actions and the sampled timestep/camera are identical (noise uses its own RNG),
      * with p_clean=1 the whole image tensor (RGB + ray map) is bit-identical to noise off (= B2),
      * the perturbation is the same for every timestep of an (episode, view) within an epoch,
        and is re-drawn across epochs when redraw_per_epoch=1,
    and saves RGB | clean ray map | noisy ray map for a few samples.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch

MODULE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, MODULE_ROOT)

from pose_noise import draw_episode_view_noise, episode_view_rng, perturb_c2w, pose_error, PoseNoiseConfig, SPLIT_TRAIN  # noqa: E402


def _to_uint8(x):
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def _dir_rgb(plucker_hwc):
    """Viewdirs (last 3 channels) mapped from [-1, 1] to colors."""
    return _to_uint8((plucker_hwc[..., 3:6] + 1) / 2)


def _moment_rgb(plucker_hwc, scale):
    return _to_uint8(plucker_hwc[..., 0:3] / (2 * scale) + 0.5)


def _save_row(images, path):
    from PIL import Image
    Image.fromarray(np.concatenate(images, axis=1)).save(path)
    print(f"saved {path}")


def raymap(args):
    from cam_embedding import PluckerEmbedder
    with open(os.path.join(MODULE_ROOT, "camera_poses", args.poses_file)) as f:
        c2w = np.array(json.load(f)["poses"][args.cam])
    rng = np.random.default_rng(args.seed)
    z_t, z_r = rng.standard_normal(3), rng.standard_normal(3)
    delta, omega = z_t * args.sigma_t_cm / 100.0, z_r * np.deg2rad(args.sigma_r_deg)
    noisy = perturb_c2w(c2w, delta, omega)
    e_t, e_r = pose_error(c2w[:3, :3], c2w[:3, 3], noisy[:3, :3], noisy[:3, 3])
    print(f"e_t = {e_t:.3f} cm, e_r = {e_r:.3f} deg")

    fovy = np.deg2rad(args.fovy_deg)
    f = 256 / (2 * np.tan(fovy / 2))
    K = torch.tensor([[f, 0, 128], [0, f, 128], [0, 0, 1]], dtype=torch.float32)[None]
    emb = PluckerEmbedder(img_size=256, device="cpu")
    with torch.no_grad():
        p_clean = emb(K, torch.from_numpy(c2w).float()[None])["plucker"][0].numpy()
        p_noisy = emb(K, torch.from_numpy(noisy).float()[None])["plucker"][0].numpy()
    scale = np.abs(p_clean[..., :3]).max()
    diff = np.abs(p_noisy - p_clean).max(-1, keepdims=True)
    diff_img = _to_uint8(np.repeat(diff / max(diff.max(), 1e-12), 3, -1))
    os.makedirs(args.out_dir, exist_ok=True)
    _save_row([_dir_rgb(p_clean), _dir_rgb(p_noisy), _moment_rgb(p_clean, scale), _moment_rgb(p_noisy, scale), diff_img],
              os.path.join(args.out_dir, f"raymap_cam{args.cam}_t{args.sigma_t_cm}_r{args.sigma_r_deg}.png"))
    print("columns: clean dirs | noisy dirs | clean moment | noisy moment | |difference| (normalized)")


def _build_env(args):
    import h5py
    import robosuite as suite
    from robosuite.wrappers.action_wrapper import wrap_env_action_space
    with h5py.File(args.dataset_path, "r") as f:
        env_config = json.loads(f["data"].attrs["env_args"])
        action_space = f["data"].attrs["action_space"]
    env_kwargs = env_config["env_kwargs"]
    env_kwargs.update({"has_renderer": False, "has_offscreen_renderer": True, "use_camera_obs": False,
                       "camera_heights": 256, "camera_widths": 256})
    if args.original and "Rand" in env_config["env_name"]:
        env_kwargs["original"] = True
    env = suite.make(env_name=env_config["env_name"], camera_names=["agentview"], **env_kwargs)
    if action_space in ("eef_delta", "joint_delta"):
        env = wrap_env_action_space(env, action_space)
    env.reset()
    return env


def _seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def loader(args):
    from utils import EpisodicDataset, get_norm_stats
    args.dataset_dir = args.dataset_dir or os.path.join(MODULE_ROOT, "demos")
    args.dataset_path = os.path.join(args.dataset_dir, args.dataset_suffix + ".hdf5")
    args.camera_poses_dir = os.path.join(MODULE_ROOT, "camera_poses")
    args.use_plucker, args.default_cam, args.use_cam_pose = True, False, False

    env = _build_env(args)
    stats = get_norm_stats(args.dataset_path, num_demos=args.num_episodes, policy_class="act")
    demos = list(range(args.num_demos_checked))

    def make(enabled, p_clean):
        a = argparse.Namespace(**vars(args))
        a.pose_noise, a.pose_noise_p_clean = enabled, p_clean
        return EpisodicDataset(demos, stats, a, camera_poses_file="train_cameras.json", transform="id", env=env)

    ds_off, ds_on, ds_clean = make(False, 0.25), make(True, args.p_clean), make(True, 1.0)
    os.makedirs(args.out_dir, exist_ok=True)
    n_noisy = 0
    for epoch in (0, 1):
        for ds in (ds_off, ds_on, ds_clean):
            ds.set_epoch(epoch)
        for i in demos:
            s = 1000 * epoch + i
            _seed_all(s); off = ds_off[i]; state_off = np.random.get_state()[2]
            _seed_all(s); on = ds_on[i]; state_on = np.random.get_state()[2]
            _seed_all(s); clean = ds_clean[i]
            assert state_off == state_on, "pose noise consumed the global numpy RNG"
            for k in ("qpos", "actions", "is_pad"):
                assert torch.equal(off[k], on[k]), k
            assert torch.equal(off["image"][:, :3], on["image"][:, :3]), "RGB must come from the true pose"
            assert torch.equal(off["image"], clean["image"]), "p_clean=1 must reproduce noise-off bit for bit"
            sig = on["pose_noise_sigma"][0].tolist()
            changed = not torch.equal(off["image"][:, 3:], on["image"][:, 3:])
            assert changed == (sig != [0.0, 0.0]), (sig, changed)
            n_noisy += changed
            if epoch == 0 and i < args.num_saved:
                rgb = _to_uint8(off["image"][0, :3].permute(1, 2, 0).float().cpu().numpy())
                pc = off["image"][0, 3:].permute(1, 2, 0).float().cpu().numpy()
                pn = on["image"][0, 3:].permute(1, 2, 0).float().cpu().numpy()
                _save_row([rgb, _dir_rgb(pc), _dir_rgb(pn)],
                          os.path.join(args.out_dir, f"loader_demo{i}_st{sig[0]:.2f}cm_sr{sig[1]:.2f}deg.png"))

    # Persistence: two different timesteps of the same (episode, view, epoch) get the same ray-map pose.
    ds_on.set_epoch(0)
    cfg, cam = ds_on.pose_noise, args.m * 0
    a = draw_episode_view_noise(cfg, episode_view_rng(args.seed, SPLIT_TRAIN, 0, cam, 0))
    b = draw_episode_view_noise(cfg, episode_view_rng(args.seed, SPLIT_TRAIN, 0, cam, 0))
    c = draw_episode_view_noise(cfg, episode_view_rng(args.seed, SPLIT_TRAIN, 0, cam, 1))
    assert np.array_equal(a["delta_m"], b["delta_m"]) and not np.array_equal(a["delta_m"], c["delta_m"])
    print(f"OK: {2 * len(demos)} samples checked, {n_noisy} had a perturbed ray map "
          f"(expected about {1 - args.p_clean:.0%}). R_world_base =\n{ds_on.R_world_base}")
    del ds_off, ds_on, ds_clean  # they close the shared env


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("raymap")
    r.add_argument("--poses_file", default="train_cameras.json")
    r.add_argument("--cam", type=int, default=0)
    r.add_argument("--sigma_t_cm", type=float, default=2.0)
    r.add_argument("--sigma_r_deg", type=float, default=5.0)
    r.add_argument("--fovy_deg", type=float, default=45.0, help="agentview fovy in robosuite (45)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out_dir", default="pose_noise_checks")
    l = sub.add_parser("loader")
    l.add_argument("--dataset_dir", default=None)
    l.add_argument("--dataset_suffix", default="liftrand_eef_delta")
    l.add_argument("--original", type=int, default=0)
    l.add_argument("--num_episodes", type=int, default=200)
    l.add_argument("--num_demos_checked", type=int, default=20)
    l.add_argument("--num_saved", type=int, default=4)
    l.add_argument("--num_side_cam", type=int, default=1)
    l.add_argument("--n", type=int, default=3)
    l.add_argument("--m", type=int, default=1)
    l.add_argument("--seed", type=int, default=0)
    l.add_argument("--prob_drop_proprio", type=float, default=1.0)
    l.add_argument("--p_clean", type=float, default=0.25)
    l.add_argument("--pose_noise_sigma_t_max_cm", type=float, default=2.0)
    l.add_argument("--pose_noise_sigma_r_max_deg", type=float, default=5.0)
    l.add_argument("--pose_noise_redraw_per_epoch", type=int, default=1)
    l.add_argument("--out_dir", default="pose_noise_checks")
    args = p.parse_args()
    raymap(args) if args.mode == "raymap" else loader(args)


if __name__ == "__main__":
    main()
