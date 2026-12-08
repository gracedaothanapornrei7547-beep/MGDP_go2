# MGDP-Lab (Isaac Lab 2.3.2 · Unitree Go2 · RealSense D435)

Standalone, self-contained Isaac Lab 2.3.2 implementation of **MGDP (Mastering a Generalized Depth Perception Model for Quadruped Locomotion)** tailored for RTX 4060 8 GB, official Unitree Go2 + RealSense D435 mount, and 2027 Robocon `20×20 cm` staggered stepping stones (`robocon_stones`).

---

## Demo — 1:1 Robocon `20×20 cm` Stepping Stones (`0.50 m` Pit)

![Unitree Go2 MGDP-Lab — Robocon 20x20 cm Stepping Stones (0.50 m Pit)](assets/robocon_stones_demo.gif)

- **Full-HD Video**: [`assets/robocon_stones_demo.mp4`](assets/robocon_stones_demo.mp4) (`1280×720`, `50 fps`, `5.20 s`, `1.80 MB`)
- **Clip Telemetry (`P2N_20` / Stage 2 Locked v4, 500 Hz MuJoCo Sim2Sim)**:
  - Scene: `robocon_stones` (`0.50 m` deep anti-cheat pit, `20×20 cm` stone tops, `rigid` foot contact, `cmd_vx = 0.65 m/s`, `--heading_hold`)
  - Result: **`6/6` stone tops contacted**, **`flr = 0`**, **`hits(base/hip/thigh/calf) = 0/0/0/0`**, **`tau_sat = 0.00%`**, `dx = +3.749 m`, `dy = +0.001 m`, `avg_vx = 0.753 m/s`, `max_pitch = 2.9°`, `reached = 3.3 s` → **`ROBOCON_PASS=True ZERO_FLOOR=True`**
  - Top-right PiP shows real-time `32×56` offscreen MuJoCo D435 depth (`10 Hz`) alongside the World Model's reconstructed `33×21` ego-centric local elevation map (`GRU` memory retaining stone coordinates under all four feet).

---

## Key Architecture Highlights (`Stage 2 Locked v4 — P2N_20`)

- **Official Go2 D435 Mount & Warp Rendering** ([`source/mgdp_lab/sensors/d435_depth.py`](source/mgdp_lab/sensors/d435_depth.py)):
  - `RayCasterCamera` on Go2 `base` at `pos=(0.34, 0.0, 0.07) m`, pitched **`30°` downward**, `58°` VFOV / `88.26°` HFOV, square-pixel **`32×56`** depth @ **`10 Hz`** (`0.00°` ray-for-ray parity with MuJoCo OpenGL EGL).
  - Combines MGDP noise/dropout/extrinsics randomization with Go2/D435i realistic stereo modeling (`0.18 m` near cutoff, quadratic range noise, stripe/spark artifacts, `0–80 ms` latency ring buffer).
- **MGDP World Model & Elevation Memory** ([`source/mgdp_lab/algo/world_model.py`](source/mgdp_lab/algo/world_model.py)):
  - `ImageEncoder` (GroupNorm + SiLU) + UNet `ImageDecoder` (depth denoising + Sobel edge loss).
  - `MapEncoder` / `MapDecoder` + InfoNCE contrastive alignment against ego-centric **`33×21`** local elevation map (`x ∈ [-0.45, +1.15] m`, `y ∈ [-0.50, +0.50] m`, `5 cm` resolution — each `20×20 cm` stone spans a `4×4` grid block).
  - Motion-conditioned `GRU` (`96-dim` memory token) + `VisualHeightDecoder` trained with **14-tick (`1.40 s`) BPTT**, preserving stepping-stone coordinates as they pass under the front and rear feet.
- **Unified Clock-Free Actor-Critic & TorchScript Deploy** ([`source/mgdp_lab/algo/actor_critic.py`](source/mgdp_lab/algo/actor_critic.py)):
  - Single-weight deployable policy (`obs_dim=45`, `10-step` proprio history `200 ms`, `7-dim` proprio estimator + `64-dim` proprio encoder, `96-dim` visual GRU memory):
    - Blind-gated `proprio_hist_res` enables pure blind (`mem_tok=0`) 15 cm stair climbing.
    - Asymmetric gated `stone_expert` + calibrated `stone_gate` seamlessly engages on stepping-stone cliffs while remaining silent (`< 0.015`) on flat ground, 15 cm stairs, boxes, and `10 cm` drop-offs.
  - Exported as self-contained TorchScript [`policy_deploy_stage2_locked.pt`](logs/go2_mgdp_stage2/stage2_locked_baseline/policy_deploy_stage2_locked.pt).

---

## Quantitative Benchmarks (`Stage 2 Locked v4 — P2N_20`)

Full checksums and per-case logs are recorded in [`logs/go2_mgdp_stage2/stage2_locked_baseline/MANIFEST.md`](logs/go2_mgdp_stage2/stage2_locked_baseline/MANIFEST.md).

| Verification Gate | Scope | Verified Result |
| :--- | :--- | :--- |
| **Gate 1 — Isolation & Parity** | Base AC vs Stage 1 `A2_BEST`, `stone_expert` vs `P2J_150`, PyTorch vs TorchScript | `0.000000e+00` diff (`sighted` & `blind`) |
| **Gate 2 — MuJoCo Flat Regression** | `0.0–1.2 m/s`, `±0.8 rad/s` yaw, transitions (`rigid` & `rubber`) | **`ALL PASS`** (`0 FAIL`, `0.00% tau_sat`) |
| **Gate 3 — Generalization Suite (`G1–G5`)** | Sighted/blind 15 cm up-stairs, down-stairs, boxes, `10 cm` drop-offs, stones `0.30–0.90 m/s` | **`38/38 rigid` + `9/9 rubber` PASS** (`0 FAIL`) |
| **Gate 4 — Stepping-Stone Gait** | `0.10 / 0.50 m` pit, normal & mirrored layout (`cmd_vx=0.65 m/s`) | **`rigid 4/4 ALL PASS`**; `rubber 4/4 ZERO_FLOOR` |
| **Gate 5 — Official Robocon Matrix** | 16/16 (`rigid`/`rubber`, `0.10`/`0.50 m`, `std`/`mir`, `0.60`/`0.80 m/s`, open-loop, push) | **`16/16 ROBOCON_PASS=True ZERO_FLOOR=True`** |
| **Gate 6 — Isaac Lab `robocon_stones_l9`** | Noisy D435 + `0–80 ms` random latency (`N=64` per condition) | `98.4%` (`0.10 m`), **`98.4–100.0%`** (`0.50 m`, `0.60–0.65 m/s`), `97.1%` (`0–60 ms` @ `0.80 m/s`) |

---

## Directory Layout

```text
MGDP/
├── assets/
│   ├── robocon_stones_demo.gif        # Inline README demo GIF (680px, 15 fps, 2-pass palette)
│   └── robocon_stones_demo.mp4        # Full-HD MuJoCo Sim2Sim demo (1280×720, 50 fps)
├── logs/
│   ├── go2_mgdp_stage1/stage1_locked_baseline/
│   │   ├── MANIFEST.md
│   │   ├── model_stage1_locked.pt
│   │   └── policy_deploy_stage1_locked.pt
│   └── go2_mgdp_stage2/stage2_locked_baseline/
│       ├── MANIFEST.md                # Full 6-Gate audit & SHA256 ledger for P2N_20
│       ├── model_stage2_locked.pt
│       └── policy_deploy_stage2_locked.pt
├── scripts/
│   ├── train.py                       # Stage 0 / Stage 1 / Stage 2 PPO + World Model trainer
│   ├── play.py                        # Isaac Lab rollout, diagnostic panels & TorchScript export
│   └── deploy_mujoco.py               # MuJoCo 500 Hz closed-loop Sim2Sim & Robocon auditor
├── tool/
│   ├── audit_gait_mujoco.py           # MuJoCo flat gait integrity & telemetry auditor
│   ├── audit_generalization_mujoco.py # G1–G5 stairs, blind fallback, boxes & stones auditor
│   ├── audit_stones_gait_mujoco.py    # Robocon stepping-stone foot-gap & clearance auditor
│   ├── bench_warp_camera.py           # Stage 0 RTX 4060 VRAM, FPS & D435 geometry benchmark
│   ├── eval_stones_isaaclab.py        # Multi-env deterministic Isaac Lab L9 stones evaluator
│   └── record_demo_mujoco.py          # Offscreen dual-EGL MP4/GIF demo video recorder
└── source/mgdp_lab/                   # Self-contained RL package (zero edits to env_isaaclab)
```

---

## Quick Start Commands (using `/home/rum/env_isaaclab`)

Run commands from the repository root (`MGDP/`):

### 1. MuJoCo Sim2Sim Deployment & Quantitative Audits
```bash
# Interactive / headless closed-loop 1:1 Robocon stones run (Stage 2 Locked v4)
OMP_NUM_THREADS=4 MUJOCO_GL=egl /home/rum/env_isaaclab/bin/python scripts/deploy_mujoco.py \
  --policy logs/go2_mgdp_stage2/stage2_locked_baseline/policy_deploy_stage2_locked.pt \
  --scene robocon_stones --pit_depth 0.50 --cmd_vx 0.65 --heading_hold --foot_contact rigid

# Record showcase MP4 + GitHub GIF with live Depth & Predicted Elevation PiP
OMP_NUM_THREADS=4 MUJOCO_GL=egl /home/rum/env_isaaclab/bin/python tool/record_demo_mujoco.py \
  --policy logs/go2_mgdp_stage2/stage2_locked_baseline/policy_deploy_stage2_locked.pt \
  --scene robocon_stones --pit_depth 0.50 --cmd_vx 0.65 --heading_hold --foot_contact rigid \
  --duration 5.2 --gif_fps 15 --gif_width 680 \
  --out_mp4 assets/robocon_stones_demo.mp4 --out_gif assets/robocon_stones_demo.gif

# Flat gait + G1–G5 generalization + stepping-stone integrity audits
OMP_NUM_THREADS=4 /home/rum/env_isaaclab/bin/python tool/audit_gait_mujoco.py \
  --policy logs/go2_mgdp_stage2/stage2_locked_baseline/policy_deploy_stage2_locked.pt \
  --profile natural --foot_contact rigid

OMP_NUM_THREADS=4 MUJOCO_GL=egl /home/rum/env_isaaclab/bin/python tool/audit_generalization_mujoco.py \
  --policy logs/go2_mgdp_stage2/stage2_locked_baseline/policy_deploy_stage2_locked.pt \
  --foot_contact rigid --groups G1 G2 G3 G4 G5

OMP_NUM_THREADS=4 MUJOCO_GL=egl /home/rum/env_isaaclab/bin/python tool/audit_stones_gait_mujoco.py \
  --policy logs/go2_mgdp_stage2/stage2_locked_baseline/policy_deploy_stage2_locked.pt \
  --pit_depths 0.10 0.50 --mirror --foot_contact rigid
```

### 2. Isaac Lab Benchmarks, Visual Rollout & Training
```bash
# Stage 0 D435 geometry & VRAM check (32x56 square-pixel sensor)
/home/rum/env_isaaclab/bin/python tool/bench_warp_camera.py --num_envs 1024 --height 32 --width 56

# 64-env Isaac Lab L9 20x20 cm stepping-stones evaluation
/home/rum/env_isaaclab/bin/python tool/eval_stones_isaaclab.py \
  --checkpoint logs/go2_mgdp_stage2/stage2_locked_baseline/model_stage2_locked.pt \
  --terrain robocon_stones_l9 --pit_depth 0.50 --num_envs 64 --steps 450 --cmd_vx 0.65 --headless

# Export TorchScript deploy module & diagnostic depth/height panels
/home/rum/env_isaaclab/bin/python scripts/play.py \
  --stage 2 --checkpoint logs/go2_mgdp_stage2/stage2_locked_baseline/model_stage2_locked.pt --export_deploy

# Train Stage 1 (general multi-terrain + blind fallback) / Stage 2 (Robocon stones)
/home/rum/env_isaaclab/bin/python scripts/train.py \
  --stage 1 --num_envs 1024 --max_iterations 800 --headless --run_name go2_s1
```
