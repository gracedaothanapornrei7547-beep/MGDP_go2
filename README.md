# MGDP-Go2

Depth-perceptive quadruped locomotion framework for the **Unitree Go2** equipped with a forward-mounted **Intel RealSense D435** depth camera, built on **NVIDIA Isaac Lab 2.3.2** and validated via closed-loop **500 Hz MuJoCo Sim2Sim**. Implements a single-weight unified policy covering omnidirectional flat locomotion, sighted and pure-blind stair climbing, discrete obstacles, and staggered `20×20 cm` stepping stones (Robocon specification).

---

## Demo

![Unitree Go2 traversing 20x20 cm stepping stones in MuJoCo Sim2Sim](assets/robocon_stones_demo.gif)

- **Full-Resolution Video**: [`assets/robocon_stones_demo.mp4`](assets/robocon_stones_demo.mp4) (`1280×720`, `50 fps`, `5.20 s`)
- **Verified Rollout Telemetry (500 Hz MuJoCo Sim2Sim)**:
  - **Course**: Staggered `20×20 cm` stepping stones over a `0.50 m` deep pit, `rigid` foot contact, `cmd_vx = 0.65 m/s` (`--heading_hold`)
  - **Outcome**: **`6/6`** stone tops contacted, **`0`** floor contacts (`flr1=0`, `flr2=0`), **`0/0/0/0`** non-foot hits (`base/hip/thigh/calf`), **`0.00%`** torque saturation, `2.9°` peak pitch, `avg_vx = 0.753 m/s`, `dx = +3.749 m` (`ROBOCON_PASS=True`, `ZERO_FLOOR=True`)
  - **HUD & PiP**: Top-right panels visualize live offscreen `32×56` D435 depth (`10 Hz`) alongside the `33×21` ego-centric local elevation map reconstructed by the temporal GRU World Model.

---

## Architecture

### System Specifications

| Component | Configuration |
| :--- | :--- |
| **Control Loop** | `50 Hz` policy inference (`500 Hz` physics simulation, `dt = 0.002 s`, `decimation = 10`) |
| **Depth Sensor** | `32×56` square pixels @ `10 Hz`, mounted at `(0.34, 0.0, 0.07) m`, `30°` downward pitch, `58°` VFOV / `88.26°` HFOV |
| **Elevation Grid** | `33×21` ego-centric local heightmap (`5 cm` resolution, `x ∈ [-0.45, +1.15] m`, `y ∈ [-0.50, +0.50] m`) |
| **Visual Memory** | `96-dim` motion-conditioned `GRU`, trained with `14-tick` (`1.40 s`) BPTT |
| **Policy Input** | `45-dim` proprioception + `10-step` (`200 ms`) history + `7-dim` state estimator + `64-dim` proprio latent + `96-dim` visual token |
| **Deployment Format** | Self-contained TorchScript module (`.pt`) |

### Core Modules

- **D435 Depth Sensing & Sim2Sim Alignment** ([`source/mgdp_lab/sensors/d435_depth.py`](source/mgdp_lab/sensors/d435_depth.py)): Square-pixel Warp `RayCasterCamera` matched ray-for-ray (`0.00°` angular discrepancy) with MuJoCo offscreen EGL depth, incorporating `0.18 m` stereo near cutoff, distance-quadratic noise, dropout/stripe/spark artifacts, and a `0–80 ms` latency ring buffer.
- **World Model & Elevation Memory** ([`source/mgdp_lab/algo/world_model.py`](source/mgdp_lab/algo/world_model.py)): `ImageEncoder` + UNet `ImageDecoder` (explicit depth denoising + Sobel edge loss), InfoNCE cross-modal alignment via `MapEncoder` / `MapDecoder` against the `33×21` elevation grid, and a motion-conditioned `GRU` + `VisualHeightDecoder` preserving stone geometry underneath both front and rear feet.
- **Unified Clock-Free Policy & Gated Stepping-Stone Expert** ([`source/mgdp_lab/algo/actor_critic.py`](source/mgdp_lab/algo/actor_critic.py)): Single-weight asymmetric actor-critic combining a blind-gated proprioceptive residual (`proprio_hist_res`, enabling pure-blind `15 cm` stair climbing when visual memory is zeroed) with a visually gated stepping-stone expert (`stone_expert` + calibrated `stone_gate`), exported to [`policy_deploy_stage2_locked.pt`](logs/go2_mgdp_stage2/stage2_locked_baseline/policy_deploy_stage2_locked.pt).

---

## Benchmarks

Detailed per-case metrics and SHA-256 checksums are documented in [`logs/go2_mgdp_stage2/stage2_locked_baseline/MANIFEST.md`](logs/go2_mgdp_stage2/stage2_locked_baseline/MANIFEST.md).

| Evaluation Suite | Coverage | Verified Result |
| :--- | :--- | :--- |
| **Flat Locomotion (MuJoCo Sim2Sim)** | `0.0–1.2 m/s`, `±0.8 rad/s` yaw, speed transitions (`rigid` & `rubber` foot contacts) | **`ALL PASS`** (`0` failures, `0.00%` torque saturation) |
| **Multi-Terrain & Blind Fallback (MuJoCo Sim2Sim)** | Sighted & pure-blind `15 cm` up-stairs, down-stairs, discrete boxes, `10 cm` drop-offs, `0.30–0.90 m/s` stones | **`38/38` (`rigid`) + `9/9` (`rubber`) PASS** (`0` failures) |
| **Stepping-Stone Gait Integrity (MuJoCo Sim2Sim)** | `0.10 / 0.50 m` pits, standard & mirrored layouts (`cmd_vx = 0.65 m/s`) | **`4/4 ALL PASS`** (`rigid`); `4/4 ZERO_FLOOR` (`rubber`) |
| **Robocon `20×20 cm` Suite (MuJoCo Sim2Sim)** | `16` scenarios (`0.10 / 0.50 m`, `std`/`mir`, `rigid`/`rubber`, `0.60`/`0.80 m/s`, open-loop, push) | **`16/16 PASS`** (`6/6` stones, `0` floor contacts, `0` hits) |
| **Noisy + Latency Evaluation (Isaac Lab)** | `20×20 cm` stones with D435 sensor noise & `0–80 ms` random latency (`N = 64`) | `98.4%` (`0.10 m`), **`98.4–100.0%`** (`0.50 m` @ `0.60–0.65 m/s`), `97.1%` (`0–60 ms` @ `0.80 m/s`) |
| **TorchScript Export Parity** | PyTorch vs exported `policy_deploy_stage2_locked.pt` (sighted & pure-blind) | `0.000e+00` max action difference |

---

## Project Structure

```text
MGDP_go2/
├── assets/
│   ├── robocon_stones_demo.gif        # Inline demo animation
│   └── robocon_stones_demo.mp4        # 1280×720 50 fps Sim2Sim video clip
├── logs/
│   ├── go2_mgdp_stage1/stage1_locked_baseline/
│   │   ├── MANIFEST.md
│   │   ├── model_stage1_locked.pt
│   │   └── policy_deploy_stage1_locked.pt
│   └── go2_mgdp_stage2/stage2_locked_baseline/
│       ├── MANIFEST.md
│       ├── model_stage2_locked.pt
│       └── policy_deploy_stage2_locked.pt
├── scripts/
│   ├── train.py                       # Stage 0 / Stage 1 / Stage 2 training entry point
│   ├── play.py                        # Isaac Lab evaluation, diagnostics & TorchScript export
│   └── deploy_mujoco.py               # MuJoCo 500 Hz closed-loop Sim2Sim & Robocon auditor
├── tool/
│   ├── audit_gait_mujoco.py           # MuJoCo flat gait telemetry auditor
│   ├── audit_generalization_mujoco.py # Multi-terrain, blind fallback & obstacle suite
│   ├── audit_stones_gait_mujoco.py    # Stepping-stone foothold & clearance auditor
│   ├── bench_warp_camera.py           # Camera geometry, VRAM & throughput benchmark
│   ├── eval_stones_isaaclab.py        # Multi-env Isaac Lab stepping-stone evaluator
│   └── record_demo_mujoco.py          # Offscreen dual-EGL MP4/GIF demo recorder
└── source/mgdp_lab/                   # Self-contained RL package for Isaac Lab 2.3.2
```

---

## Prerequisites

- **Training & Isaac Lab Evaluation**: NVIDIA Isaac Lab `2.3.2`, PyTorch with CUDA support.
- **MuJoCo Sim2Sim & Video Recording**: Python `3.10+`, PyTorch, MuJoCo `>= 3.x`, NumPy, Pillow, FFmpeg (`libx264` for MP4 export).
- **Unitree Go2 Robot Assets**: Configure `GO2_RESOURCES_DIR` in [`source/mgdp_lab/__init__.py`](source/mgdp_lab/__init__.py) and `GO2_RES_DIR` in [`scripts/deploy_mujoco.py`](scripts/deploy_mujoco.py) to point to your local Unitree Go2 URDF and MuJoCo XML resource directory before running simulation scripts.

---

## Quick Start

Run all commands from the repository root (`MGDP_go2/`):

### 1. MuJoCo Sim2Sim Deployment & Audits
```bash
# Closed-loop 1:1 Robocon stepping-stones deployment
OMP_NUM_THREADS=4 MUJOCO_GL=egl python scripts/deploy_mujoco.py \
  --policy logs/go2_mgdp_stage2/stage2_locked_baseline/policy_deploy_stage2_locked.pt \
  --scene robocon_stones --pit_depth 0.50 --cmd_vx 0.65 --heading_hold --foot_contact rigid

# Record MP4 + GIF demo with live D435 Depth and Predicted Elevation overlays
OMP_NUM_THREADS=4 MUJOCO_GL=egl python tool/record_demo_mujoco.py \
  --policy logs/go2_mgdp_stage2/stage2_locked_baseline/policy_deploy_stage2_locked.pt \
  --scene robocon_stones --pit_depth 0.50 --cmd_vx 0.65 --heading_hold --foot_contact rigid \
  --duration 5.2 --gif_fps 15 --gif_width 680 \
  --out_mp4 assets/robocon_stones_demo.mp4 --out_gif assets/robocon_stones_demo.gif

# Flat gait, multi-terrain generalization, and stepping-stone integrity audits
OMP_NUM_THREADS=4 python tool/audit_gait_mujoco.py \
  --policy logs/go2_mgdp_stage2/stage2_locked_baseline/policy_deploy_stage2_locked.pt \
  --profile natural --foot_contact rigid

OMP_NUM_THREADS=4 MUJOCO_GL=egl python tool/audit_generalization_mujoco.py \
  --policy logs/go2_mgdp_stage2/stage2_locked_baseline/policy_deploy_stage2_locked.pt \
  --foot_contact rigid --groups G1 G2 G3 G4 G5

OMP_NUM_THREADS=4 MUJOCO_GL=egl python tool/audit_stones_gait_mujoco.py \
  --policy logs/go2_mgdp_stage2/stage2_locked_baseline/policy_deploy_stage2_locked.pt \
  --pit_depths 0.10 0.50 --mirror --foot_contact rigid
```

### 2. Isaac Lab Benchmarks, Export & Training
```bash
# D435 camera geometry & throughput benchmark
python tool/bench_warp_camera.py --num_envs 1024 --height 32 --width 56

# 64-env Isaac Lab stepping-stones evaluation
python tool/eval_stones_isaaclab.py \
  --checkpoint logs/go2_mgdp_stage2/stage2_locked_baseline/model_stage2_locked.pt \
  --terrain robocon_stones_l9 --pit_depth 0.50 --num_envs 64 --steps 450 --cmd_vx 0.65 --headless

# Export TorchScript deploy module & diagnostic depth/height panels
python scripts/play.py \
  --stage 2 --checkpoint logs/go2_mgdp_stage2/stage2_locked_baseline/model_stage2_locked.pt --export_deploy

# Stage 1 general multi-terrain training
python scripts/train.py \
  --stage 1 --num_envs 1024 --max_iterations 800 --headless --run_name go2_s1
```

---

## Acknowledgements

- [MGDP (`arclab-hku/MGDP`)](https://github.com/arclab-hku/MGDP) for the generalized depth perception world model architecture
- [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab) & [MuJoCo](https://mujoco.org/)
- Unitree Robotics Go2 robot model
