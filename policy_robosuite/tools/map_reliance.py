"""How much does a trained policy use its Plücker ray map?  (no rollouts; about 10 min on any GPU)

For each checkpoint, the policy predicts action chunks on held-out frames (demos 200-209, held-out test
cameras) while the ray map is built from: the true pose, a pose off by 1/2/5 deg or 1/2/5 cm (per-axis sigma,
as in the noise test), another test camera's pose, or nothing (all-zero map). The image is always rendered
from the true camera.

Prediction error is the L1 distance between the predicted chunk (inference mode: CVAE prior, no demo actions
given to the model) and the demonstrated chunk, in normalized action units. Every condition sees the very same
frames, timesteps, cameras and error directions, so the differences are paired.

  error rises clearly when the pose is wrong  -> the policy uses the ray map
  error barely moves                          -> the policy ignores it (the old B3 failure)

Compare checkpoints at the SAME epoch (e.g. B3 uniform vs B3log, both at 3000).

usage:
  python policy_robosuite/tools/map_reliance.py --weights A.pt B.pt --dataset_path liftrand_eef_delta.hdf5 \\
      --out_dir results/ [--passes 30] [--labels B3_uniform B3log]
Weights: snapshot files ({variant}_seed_0_epoch_XXXXX.pt) or training checkpoints (epoch_N.pth,
with config.json and dataset_stats.json in the same folder).
Outputs: map_reliance.csv (one row per checkpoint and condition), map_reliance.json, printed table.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
POLICY_DIR = os.path.dirname(HERE)
sys.path.insert(0, POLICY_DIR)

CONDITIONS = [  # name, kind, size
    ("clean", "clean", 0.0),
    ("rot_1deg", "rot", 1.0), ("rot_2deg", "rot", 2.0), ("rot_5deg", "rot", 5.0),
    ("trans_1cm", "trans", 1.0), ("trans_2cm", "trans", 2.0), ("trans_5cm", "trans", 5.0),
    ("wrong_cam", "wrong_cam", 0.0),
    ("zero_map", "zero_map", 0.0),
]
NOISE_SEED = 1234


def condition_pose(kind, size, cam_pose, cam_idx, all_poses, z_t, z_r, R_world_base):
    """Pose used for the ray map under one condition (None for zero_map, handled by the caller)."""
    from pose_noise import perturb_c2w
    if kind == "clean" or kind == "zero_map":
        return np.array(cam_pose, dtype=np.float64)
    if kind == "wrong_cam":
        return np.array(all_poses[(cam_idx + len(all_poses) // 2) % len(all_poses)], dtype=np.float64)
    if kind == "rot":
        return perturb_c2w(cam_pose, np.zeros(3), z_r * np.deg2rad(size), R_world_base)
    if kind == "trans":
        return perturb_c2w(cam_pose, z_t * (size / 100.0), np.zeros(3), R_world_base)
    raise ValueError(kind)


def make_env(dataset_path):
    import h5py
    import robosuite as suite
    from robosuite.wrappers.action_wrapper import wrap_env_action_space
    with h5py.File(dataset_path, "r") as f:
        env_cfg = json.loads(f["data"].attrs["env_args"])
        action_space = f["data"].attrs["action_space"]
    kw = env_cfg["env_kwargs"]
    kw.update(has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False,
              camera_heights=256, camera_widths=256)
    env = suite.make(env_name=env_cfg["env_name"], camera_names=["agentview"], **kw)
    if action_space in ("eef_delta", "joint_delta"):
        env = wrap_env_action_space(env, action_space)
    env.reset()
    return env


def build_probe_dataset(args, norm_stats, env):
    """Held-out demos and test cameras; the ray-map pose is set by self.condition."""
    from utils import EpisodicDataset, _get_robot_base_rotation

    class ProbeDataset(EpisodicDataset):
        condition = ("clean", "clean", 0.0)
        pass_idx = 0

        def _plucker_pose(self, cam_pose, demo_idx, cam_idx):
            rng = np.random.default_rng([NOISE_SEED, self.pass_idx, int(self.demo_indices[demo_idx]), int(cam_idx)])
            z_t, z_r = rng.standard_normal(3), rng.standard_normal(3)
            _, kind, size = self.condition
            return condition_pose(kind, size, cam_pose, cam_idx, self.camera_poses, z_t, z_r, self.R_world_base), (0.0, 0.0)

        def __del__(self):
            # EpisodicDataset.__del__ closes the env. The env is shared by every checkpoint's dataset,
            # so discarding one dataset must not close it (main() closes it at the end).
            pass

    first = args.num_episodes
    ds = ProbeDataset(list(range(first, first + 10)), norm_stats, args,
                      camera_poses_file="test_cameras.json", transform="id", env=env)
    ds.R_world_base = _get_robot_base_rotation(env)
    return ds


def evaluate(policy, ds, passes, chunk):
    """Per-frame L1 errors for every condition, on identical frames. Returns {condition: np.array}."""
    import torch
    out = {}
    for cond in CONDITIONS:
        ds.condition = cond
        errs = []
        for p in range(passes):
            ds.pass_idx = p
            np.random.seed(10_000 + p)          # same timestep and camera per demo in every condition
            torch.manual_seed(10_000 + p)
            items = [ds[i] for i in range(len(ds))]
            image = torch.stack([it["image"] for it in items])
            if cond[1] == "zero_map":
                image[:, :, 3:9] = 0
            batch = {"qpos": torch.stack([it["qpos"] for it in items]), "image": image,
                     "cam_extrinsics": torch.stack([it["cam_extrinsics"] for it in items])}
            actions = torch.stack([it["actions"] for it in items])[:, :chunk]
            is_pad = torch.stack([it["is_pad"] for it in items])[:, :chunk]
            with torch.no_grad():
                a_hat = policy(batch)
            l1 = (a_hat - actions).abs().mean(-1)                      # [B, chunk]
            valid = (~is_pad).float()
            errs.append(((l1 * valid).sum(1) / valid.sum(1).clamp(min=1)).cpu().numpy())
        out[cond[0]] = np.concatenate(errs)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--dataset_path", required=True)
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--passes", type=int, default=30, help="frames per demo; 10 held-out demos per pass")
    a = ap.parse_args()
    labels = a.labels or [os.path.basename(w).replace(".pt", "") for w in a.weights]
    assert len(labels) == len(a.weights), "one label per weights file"

    import torch
    from models.act import ACTPolicy

    env = make_env(a.dataset_path)
    import OpenGL.GL  # noqa: F401  (after suite.make, as in train.py)
    os.makedirs(a.out_dir, exist_ok=True)
    rows, summary = [], {}
    for label, wpath in zip(labels, a.weights):
        ck = torch.load(wpath, map_location="cpu", weights_only=False)
        if "config" not in ck:
            # a training checkpoint (epoch_N.pth): config and stats sit next to it
            d = os.path.dirname(os.path.abspath(wpath))
            ck["config"] = json.load(open(os.path.join(d, "config.json")))
            ck["dataset_stats"] = json.load(open(os.path.join(d, "dataset_stats.json")))
        args = argparse.Namespace(**ck["config"])
        args.dataset_path = a.dataset_path
        args.camera_poses_dir = os.path.join(POLICY_DIR, "camera_poses")
        args.action_dim = 8 if "joint" in a.dataset_path else 7
        args.pose_noise = False                     # the probe sets the ray-map pose itself
        args.use_fp16 = False
        args.m, args.n = 10, 3                      # spread the 10 held-out demos over all 100 test cameras
        stats = {k: np.asarray(v, dtype=np.float32) for k, v in ck["dataset_stats"].items()}
        policy = ACTPolicy(args).cuda()
        policy.load_state_dict(ck["model_state_dict"])
        policy.eval()
        ds = build_probe_dataset(args, stats, env)
        errs = evaluate(policy, ds, a.passes, policy.model.chunk_size)
        base = errs["clean"]
        summary[label] = {"weights": os.path.basename(wpath), "epoch": ck.get("epoch"), "frames": int(len(base))}
        for name, _, _ in CONDITIONS:
            d = errs[name] - base
            se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
            row = {"label": label, "epoch": ck.get("epoch"), "condition": name, "frames": len(base),
                   "l1": round(float(errs[name].mean()), 5),
                   "increase_vs_clean": round(float(d.mean()), 5),
                   "increase_ci95": round(float(1.96 * se), 5),
                   "increase_pct": round(float(100 * d.mean() / base.mean()), 1)}
            rows.append(row)
            summary[label][name] = row
        del policy, ds
        torch.cuda.empty_cache()
        # partial results survive a crash in a later checkpoint
        with open(os.path.join(a.out_dir, "map_reliance.partial.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    env.close()

    with open(os.path.join(a.out_dir, "map_reliance.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(summary, open(os.path.join(a.out_dir, "map_reliance.json"), "w"), indent=2)

    names = [c[0] for c in CONDITIONS[1:]]
    print("\nIncrease in action error vs the true pose (% of the clean error; higher = uses the map more)")
    print(f"{'checkpoint':28} {'clean L1':>9} " + " ".join(f"{n:>10}" for n in names))
    for label in labels:
        s = summary[label]
        print(f"{label:28} {s['clean']['l1']:9.4f} " + " ".join(f"{s[n]['increase_pct']:9.1f}%" for n in names))
    print("\n95% CI of each increase (L1 units) is in map_reliance.csv. Files:", os.path.abspath(a.out_dir))


if __name__ == "__main__":
    main()
