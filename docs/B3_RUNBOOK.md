# B3 / B4 runbook (uncertainty-aware camera conditioning)

Branch: `b3-pose-noise` on https://github.com/madinansar/CamPoseOpensource

Open the Colab notebook directly:
https://colab.research.google.com/github/madinansar/CamPoseOpensource/blob/b3-pose-noise/colab/b3_loader_check_and_pilot.ipynb

## Get the code on another PC

```bash
git clone -b b3-pose-noise https://github.com/madinansar/CamPoseOpensource.git
cd CamPoseOpensource
# CPU-only unit tests (no robosuite needed): needs numpy scipy torch einops pytest
pip install numpy scipy torch einops pytest pillow
python -m pytest policy_robosuite/tests -q
# Ray-map picture (clean vs noisy), CPU:
python policy_robosuite/tools/check_pose_noise.py raymap --cam 0 --sigma_t_cm 2 --sigma_r_deg 5
```

Already cloned: `git fetch && git checkout b3-pose-noise && git pull`.

## What is in the branch

| File | What |
|---|---|
| `policy_robosuite/pose_noise.py` | `sample_noise_scales`, `sample_offset`, `perturb_pose`, `pose_error`, keyed RNG |
| `policy_robosuite/utils.py` | Loader hook: only the ray-map pose is perturbed; RGB uses the true pose. Batches carry `pose_noise_sigma` [num_cam, 2] (cm, deg) for B4 |
| `policy_robosuite/train.py` | `--pose_noise*` flags, per-epoch re-draw, exact resume (RNG state in checkpoints), `--time_limit_hours`, GPU check |
| `policy_robosuite/gpu_profile.py` | GPU order A100 > L4 > T4; stops on other GPUs (`--gpu_strict 0` to allow); T4 -> fp32 |
| `policy_robosuite/tests/test_pose_noise.py` | 13 CPU tests (bit-identical at sigma=0, mean magnitude ~1.596 sigma, orthonormality, axes) |
| `policy_robosuite/tools/check_pose_noise.py` | `raymap` (CPU picture) and `loader` (GPU + robosuite end-to-end check) |
| `colab/b3_loader_check_and_pilot.ipynb` | Colab: install, demos to Drive, tests, loader check, pilot with resume test |

## Colab steps (the notebook does these in order)

0. Edit the config cell: `SEED`, `B2_FLAGS` (must equal B2's real command), `USE_WANDB`.
1. Runtime > Change runtime type: **A100**, else **L4**, else **T4**. Code cannot choose; it checks and stops on others.
   T4 runs fp32 (no native bf16); record that.
2. Mount Drive. Everything persistent goes in `MyDrive/campose/` (demos, checkpoints, check images).
3. Clone the branch. SSH submodule URLs are rewritten to HTTPS. Private repo: Colab secret `GITHUB_TOKEN`.
4. pip install + `pip install -e robosuite_source`; `MUJOCO_GL=egl`.
5. Demos: downloaded once to Drive (same gdown folder as `setup.sh`), copied to `/content/demos`.
6. Unit tests: must pass.
7. Loader check: must print `OK: ... samples checked`. Look at the RGB | clean | noisy images.
8. Pilot: 8a trains epochs 0-100, 8b must print `Resumed from checkpoint at epoch 100; continuing at epoch 100`
   and run to epoch 300. After a disconnect: rerun cells 0-5 and 8b.
9. Loss curves should look like B2's early curves; eval success at epochs 0 and 300 is printed.

## Full B3 run (after a good pilot)

Same command as the pilot with the pilot-only flags removed:

```bash
python policy_robosuite/train.py --name b3_seed_<S> --seed <S> --dataset_dir /content/demos \
  --ckpt_dir /content/drive/MyDrive/campose/checkpoints/b3_seed_<S> \
  <B2 flags> --pose_noise 1 --num_epochs <B2's epochs> --save_every 250 --time_limit_hours 11
```

Relaunch the identical command after each session ends; it resumes from the newest `epoch_*.pth`.
`gpu_sessions.jsonl` in the checkpoint folder records GPU and precision per session.

## B3 results so far and the small-noise retrain

| Run | Noise (max per-axis sigma) | Result |
|---|---|---|
| `b3_seed_{0,1,2}` (pilot notebook, `campose/checkpoints/`) | 2 cm / 5°, p_clean 0.25, 10k epochs, bf16 | not noise-tested |
| `B3_seed_0` (team notebook, `campose/team_setup/`) | 5 cm / 5°, p_clean 0.25, 20k epochs, fp32 | ~36% under **every** noise level (B2: 58% clean, B1: 28%) |

The flat ~36% means B3 barely uses the ray map. Per-axis sigma up to 5° gives actual rotation errors around 4° on
average (up to ~13°). B2's own curve shows the map is already badly degraded at 2°, so about 70% of the training maps
were misleading. Retrain with realistic calibration error:

- **Train:** [colab/b3_small_noise_train.ipynb](https://colab.research.google.com/github/madinansar/CamPoseOpensource/blob/b3-pose-noise/colab/b3_small_noise_train.ipynb).
  Default preset `B3log`: sigma log-uniform on [0.1, 5] cm / deg, p_clean 0.3 (`--pose_noise_sigma_dist loguniform`);
  ~64% of samples clean or small, ~17% strongly wrong (uniform 0-5 gave 43%). `B3s15` / `B3s20` = small range only.
  Everything else is as for B3. B4 must use the same distribution for a fair B3 vs B4 comparison.
- **Early check (before the full 9.5 h):** the training notebook runs it by itself at epoch 3000 (background, ~10 min,
  verdict printed in the last cell). To rerun it separately: [colab/map_reliance_check.ipynb](https://colab.research.google.com/github/madinansar/CamPoseOpensource/blob/b3-pose-noise/colab/map_reliance_check.ipynb)
  (`policy_robosuite/tools/map_reliance.py`). It compares how much the action error rises with a wrong ray-map pose
  for `B3log` vs the old uniform B3 at the same epoch. Clearly larger rises = `B3log` uses the map: keep training.
- **Evaluate:** [colab/b3_noise_eval.ipynb](https://colab.research.google.com/github/madinansar/CamPoseOpensource/blob/b3-pose-noise/colab/b3_noise_eval.ipynb).
  The team's noise test plus `wrong_cam` (the ray map comes from test camera k+50) and `zero_map` (an all-zero ray map).
  If a variant's `wrong_cam` score equals its clean score, it ignores the pose.

## Pose-error regressor (RQ4) + pose correction (extension)

- **Code:** `policy_robosuite/pose_regressor.py` (tests: `policy_robosuite/tests/test_pose_regressor.py`).
  Input = RGB from the true camera + ray map from the supplied (noisy) pose. Two heads: magnitude ê_t, ê_r
  (proposal; σ̂ = a·ê for B4-estimated) and offset δ̂, ω̂ (extension; corrected pose for B2).
- **Run on Colab (use this):** `colab/pose_regressor_colab.ipynb`, Run all on an L4; results on Drive under
  `team_setup/pose_regressor/regressor_<fusion>/`. A render check stops it if the frames are not real images.
- Kaggle (`kaggle/pose_regressor_train.ipynb`) did not render: the current Kaggle image's OpenGL gave garbage or
  blank frames in three different ways. Kept for reference; the frame checks stop it within a minute.
- **Data:** demos 0-199 rendered once from fresh cameras of the train-camera distribution; a new error per sample
  per step. Validation: demos 200-209, other fresh cameras (not the rollout test cameras), 3 frames per episode.
- **Team decision still open:** training-noise range. Default log-uniform 0.1-10 cm / deg, p_clean 0.2 (covers
  the eval up to 10). The B4 scale a_j is fitted on errors from B4's own rule (uniform 0-5, p_clean 0.25).
- **Rollouts:** `PoseCorrector(path).estimate(frames, supplied_c2w)` gives the corrected pose and σ̂;
  not yet wired into the noise eval.

## Decisions (recorded)

- **Noise re-drawn every epoch** (`--pose_noise_redraw_per_epoch 1`), fixed within an (episode, view).
  An epoch draws one frame per demo, so persistence across frames only matters at eval; a single draw for
  the whole run would give only ~600 offsets. Validation uses one fixed draw so val loss is comparable.
- RNG key: (seed, split, global demo index, camera index, epoch). B3 and B4 with the same seed get identical offsets.
- Translation in base axes (base rotation read from `robot0_base`), rotation in camera axes (right-multiplied).

## Open items

- Get B2's exact launch command (epochs: paper used 20001, plan says 10k; seeds).
- Validation uses `test_cameras[0..11]`, which overlap the eval scene-camera pairs. Team decision needed.
- `wandb.init(resume='must')`: if offline resume fails in 8b, set `USE_WANDB=True` (needs `WANDB_API_KEY` secret).
- B4 (next): append (sigma_t/2, sigma_r/5) to qpos **after** the proprio drop (`prob_drop_proprio` defaults to 1.0,
  so qpos is always zeroed); `--obs_dim 9`; same in eval.
- Mehmet's eval code is not in this fork yet.
