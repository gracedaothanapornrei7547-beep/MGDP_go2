# Stage 1 Locked Baseline Manifest

- **Locked Timestamp**: 2026-11-27 22:20 (+08:00)
- **Source Run**: `/home/rum/isaac/MGDP/logs/go2_mgdp_stage1/2026-11-27_21-35-17_go2_s1_multi_v6_flatdamp/`
- **Blend Recipe**: `0.80 * v5_wide/model_soup_best_250_a50.pt + 0.20 * v6_flatdamp/model_best.pt`
  - `world_model` state_dict max abs diff: `0.0000000000`
  - Export parity (`model` vs TorchScript deploy): `0.000e+00`
  - `action_std mean`: `0.4401`
  - Camera hardware spec: D435i (`32x56`, 10 Hz + latency ring)

## Locked Files & SHA256
- `model_stage1_locked.pt`:
  - `sha256`: `b83f432315d8ba4943f514da407296d91fa42d7b3ecd11f313d5a68097e4b501`
  - Source: `model_soup_a50_v6b_b20.pt`
- `policy_deploy_stage1_locked.pt`:
  - `sha256`: `5bed46f38717f36c3874312ea7ad33691b2b104a15f73eb9322834456dac63fd`
  - Source: `policy_deploy_soup_a50_v6b_b20.pt`

## Verified Stage 1 Dual-Gate Results
- **15 cm 5-Step Stairs (`deploy_mujoco.py --scene stairs`)**: `4/4 STAIRS_PASS=True` (`hits(base/hip/thigh/calf) = 0/0/0/0`)
- **75-Check Flat Regression (`audit_gait_mujoco.py`)**:
  - `rigid`: `75/75 PASS` (`0 FAIL`, `trans_pitch_max=3.81 deg`, `STR 0.6 W_F/W_R=0.284/0.299 m`, `STR 0.8 W_F/W_R=0.276/0.292 m`)
  - `rubber`: `75/75 PASS` (`0 FAIL`, `trans_pitch_max=3.92 deg`)
- **Live MuJoCo GUI Showcase**: `44.8s`, `dx=+40.007m`, `dy=+0.087m`, `avg_vx=0.905m/s`, `max_rpy=(0.6, 1.8, 0.6) deg`, `fell=False`, `trot_diag=80.6%`
