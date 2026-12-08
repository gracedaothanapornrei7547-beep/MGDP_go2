# MGDP Go2 Stage 2 Locked Baseline Manifest (v4 — Clock-Free Unified + Calibrated Stone Gate `P2N_20`)

- **Locked Timestamp**: `2026-12-08 18:41 (+08:00)`
- **Baseline Directory**: `/home/rum/isaac/MGDP/logs/go2_mgdp_stage2/stage2_locked_baseline/`
- **Policy Architecture**: Clock-Free Unified All-Terrain Policy (`obs_dim=45`, `history_len=10`, `proprio_est_dim=7`, `proprio_latent_dim=64`, `visual_mem_dim=96`, frozen Stage-1 World Model + Blind-Gated Proprio-Hist Residual + Asymmetric Gated `stone_expert` + Track-1 Calibrated `stone_gate`).
- **Single-Weight Coverage (Zero External Mode Switching)**: Flat omni/yaw/transitions, sighted & pure blind-fallback (`mem_tok=0`) 15 cm up-stairs, down-stairs, discrete boxes, `0.08–0.18 m` traversable raised-platform drop-offs, and `0.10 / 0.50 m` pit `20×20 cm` Robocon 2027 stepping stones.

---

## 1. Locked Files & SHA256 Checksums

### Stage 2 Locked v4 — `P2N_20` (Current)
| File | Source | SHA256 |
| :--- | :--- | :--- |
| `model_stage2_locked.pt` | `2026-12-08_16-49-10_go2_cf_p2n_gate_calib/model_20.pt` | `3e043e0fe701954b96aba68c3934d74cce86354411cd73def5f301dc65382ed8` |
| `policy_deploy_stage2_locked.pt` | `2026-12-08_16-49-10_go2_cf_p2n_gate_calib/policy_deploy_20.pt` | `21c5673a1b56a6ac09d932b1f4fea4d298296c5be4c4c9631dc3c5b9ce29b884` |

### Immutable Lineage & Archived Baselines
- **Clock-Free Stage 1 Base Anchor (`A2_BEST`)**: `/home/rum/isaac/MGDP/logs/go2_mgdp_stage1/2026-12-01_21-28-54_go2_cf_p1_a2_blind/model_50.pt` (`sha256: 149b2f287910439caf112c5487af08d99597edac4f52e31ac18d75ccafcc1beb`)
- **Stage 2 Stone Expert Precursor (`P2J_150`)**: `/home/rum/isaac/MGDP/logs/go2_mgdp_stage2/2026-12-08_00-14-47_go2_cf_p2j_asym_margin/model_150.pt` (`sha256: b406d360427b2d928914d0d351877a62e96b095082859163a5dd6f01e8f2302e`) — `stone_action_std = 0.269` (`min=0.263`, `max=0.273`), asymmetric edge margin `(-0.115, +0.055, 0.045)` weight `-8.0` absorbing the `-7.0 cm` PhysX/latency/rubber shift.
- **Track 1 Gate Calibration (`P2N_20` — LOCKED)**: `/home/rum/isaac/MGDP/logs/go2_mgdp_stage2/2026-12-08_16-49-10_go2_cf_p2n_gate_calib/model_20.pt` — 100-iter run (`1024 envs`, `lr=1.5e-4`, `--freeze_wm --freeze_all_except_stone_gate --stage2_gate_calib`, staggered `episode_length_buf` resets, symmetric `vis_b` + `vis_m_b` weighted BCE, zero-conflict `both_deep_side & fwd_deep_drop` cliff rule); converged on TensorBoard (`g_flat=0.0002`, `g_stairs=0.0006`, `g_stairs_down=0.0028`, `g_boxes=0.0039`, `g_blind=0.0024`, `g_dropoff=0.0128`, `g_deep_cliff=0.8216`, `g_stones=0.9773`, `ppo/gate_loss=0.0111`). `iter=20` selected as the unique checkpoint achieving `0 FAIL` on BOTH `G1..G5 rigid` AND `Stone Gait rigid`.
- **Archived Stage 2 v3 (Clocked 47-dim Stage 2H)**: `/home/rum/isaac/MGDP/logs/go2_mgdp_stage2/stage2_v3_clocked_archive/`
  - `model_stage2_locked.pt`: `23233e26e791a123840d9c504d6986a1e507ac89eb0f30cd536f778a4b8a11a2`
  - `policy_deploy_stage2_locked.pt`: `b08c470411970ed3dcc67a5585ff1eacab115dade57ae45dac72cd3ff4af5a82`
  - `MANIFEST.md`: `52070d64f47db9100e8740335cac0786a7bca2fef5348d778a8c2e7085941ef0`
- **Archived Stage 2 v2**: `/home/rum/isaac/MGDP/logs/go2_mgdp_stage2/stage2_v2_gait_archive/`
  - `model_stage2_locked.pt`: `8eecbcec38d6bc2d94ceedc3d342e640f0a8371437cf7c88ed4c312000d0167e`
  - `policy_deploy_stage2_locked.pt`: `dc8d82e8206ae65094ee1e457b0fa9994b2f84b58dc06c3327834e25147398d3`
- **Archived Stage 2 v1**: `/home/rum/isaac/MGDP/logs/go2_mgdp_stage2/stage2_v1_crouch_archive/`
  - `model_stage2_locked.pt`: `c84e75fdd727076ec97dc9daee7ddd3f2ca203b96f35c488b377077609d11b34`
  - `policy_deploy_stage2_locked.pt`: `0638195559915e21fcae95b78e56471615e84437e7f7fb60d9fd2ba239407d01`
- **Archived Stage 1 Baseline**: `/home/rum/isaac/MGDP/logs/go2_mgdp_stage1/stage1_locked_baseline/`

---

## 2. Complete 6-Gate Quantitative Acceptance (`P2N_20`)

### Gate 1 — Bit-Exact Parameter Isolation & TorchScript Parity (`PASS`)
- `world_model` (`152/152` tensors) vs `A2_BEST`: `0.000000e+00`
- All 7 base AC groups (`proprio_estimator`, `proprio_encoder`, `proprio_latent_norm`, `visual_norm`, `proprio_hist_res`, `actor`, `log_std`) vs `A2_BEST`: `0.000000e+00`
- `stone_visual_norm.`, `stone_expert.`, `stone_log_std` vs `P2J_150`: `0.000000e+00`
- `stone_gate.` (`4/4` tensors) vs `P2J_150`: `5.458075e-02` (calibrated in Track 1)
- PyTorch vs TorchScript (`policy_deploy_stage2_locked.pt`):
  - Sighted (`act / mem / hid / ph / hold_act`): `0.000e+00`
  - Pure blind (`mem_tok=0`): `act=0.000e+00`, `stone_gate(zeros)=0.001061`

### Gate 2 — MuJoCo 500 Hz Flat Gait Regression (`rigid` + `rubber`: `ALL PASS`, 0 FAIL)
Tool: `tool/audit_gait_mujoco.py --profile natural --foot_contact {rigid,rubber}`
- **Flat `rigid` (`ALL PASS`, 0 FAIL)**:
  - `STILL [0,0,0]`: `|v|=0.0001 m/s`, `all4=100.0%`, `|da|=0.0001`, `yaw_max=0.24°`, `hip_asym=0.0040`, `W_F/W_R=0.304/0.339 m`, `q_clip/tau_sat/dq_sat=0.00%`
  - `STRAIGHT [0.6,0,0]`: `vx=0.588 (err=-0.012)`, `|dy|=0.008 m`, `z=0.349 m`, `diag=(47.1%/48.0%)`, `freq=2.60 Hz ×4`, `duty=(52.0/52.9/52.6/51.0)%`, `air=(0.185/0.186/0.187/0.188) s`, `clr95=(8.1/8.1/6.8/6.9) cm`, `slide=(0.06/0.11/0.08/0.06) m/s`, `q_clip/tau_sat/dq_sat=0.00%`, `max_|dq|=12.20`
  - `STRAIGHT [0.8,0,0]`: `vx=0.782 (err=-0.018)`, `|dy|=0.069 m`, `z=0.346 m`, `diag=(48.2%/48.7%)`, `freq=(2.80/2.60/2.60/2.80) Hz`, `duty=(51.3/51.7/50.9/50.2)%`, `air=(0.185/0.185/0.188/0.189) s`, `clr95=(8.4/8.3/7.5/7.6) cm`, `q_clip/tau_sat/dq_sat=0.00%`, `max_|dq|=13.34`
  - `STRAIGHT [1.2,0,0]`: `vx=1.161 (err=-0.039)`, `diag=(49.2%/46.9%)`, `stride=43.0 cm`, `q_clip/tau_sat=0.00%`, `dq_sat=0.65%`, `max_|dq|=15.17`
  - `YAW ±0.8`: `wz=+0.810 / -0.810`, `freq=2.44 Hz ×4` both ways, `xy_drift=0.037 / 0.019 m`, `tau_sat=0.00%`
  - `TRANS`: `fell=False`, `roll_max=3.72°`, `pitch_max=4.76°`
- **Flat `rubber` (`ALL PASS`, 0 FAIL)**:
  - `STILL`: `|v|=0.0002 m/s`, `all4=100.0%`, `q_clip/tau_sat/dq_sat=0.00%`
  - `0.6 m/s`: `vx=0.578`, `z=0.349 m`, `diag=(46.0%/47.2%)`, `duty=(52.8/54.0/53.3/51.9)%`, `q_clip/tau_sat/dq_sat=0.00%`, `max_|dq|=12.22`
  - `0.8 m/s`: `vx=0.773`, `z=0.345 m`, `diag=(47.8%/47.2%)`, `duty=(52.8/52.2/51.2/51.6)%`, `q_clip/tau_sat/dq_sat=0.00%`, `max_|dq|=13.27`
  - `1.2 m/s`: `vx=1.149`, `tau_sat=0.00%`, `dq_sat=0.67%`, `max_|dq|=15.20`
  - `YAW ±0.8`: `wz=+0.808 / -0.808`, `freq=2.44 Hz ×4`, `xy_drift=0.043 / 0.009 m`
  - `TRANS`: `fell=False`, `roll_max=3.62°`, `pitch_max=4.86°`

### Gate 3 — Generalization Suite (`G1..G5 rigid` 38/38 + `G5 rubber` 9/9: `ALL PASS`, 0 FAIL)
Tool: `tool/audit_generalization_mujoco.py`
- **G1 Sighted 15 cm 5-Step Up-Stairs (`0.15..1.00 m/s`, 6/6 PASS)**: `gate=(0.00/0.00)` on all 6; `stall=0.00s`; `0.15–0.80 m/s` `hits=(0/0/0/0)`, `1.00 m/s` `hits=(0/0/0/4)`, `tau_sat <= 0.65%`.
- **G2 Pure Blind Up-Stairs (`mem_tok=0`, `0.30..1.00 m/s`, 4/4 PASS)**: `gate=(0.00/0.00)` on all 4; `hits=(0/0/0/0)` on all 4; `tau_sat <= 0.52%`.
- **G3 Dynamic / Down-Stairs / Boxes (9/9 PASS)**:
  - `turn_stairs wz=+0.30 / -0.30`: `hits=(0/0/0/0)`, `gate=(0.00/0.00)` / `(0.00/0.02)`, `yaw=120.5° / 116.2°`
  - `dynamic_speed_switch`: `dx=+5.20 m`, `top=True(t=7.38s)`, `gate=0.00`, `hits=(0/0/0/1)`
  - `down_stairs vx=0.25 / 0.50 / 0.75`: `dx=+2.81 / +3.57 / +4.03 m`, `gate_max=0.21 / 0.14 / 0.04`, `fell=False`
  - `boxes vx=0.20 / 0.50 / 0.80`: `hits=(0/0/0/0)`, `gate=(0.00/0.00)`
- **G4 Wide-Speed Stones (`{0.10, 0.50} m × {0.30..0.90} m/s`, 10/10 PASS)**: All `top=6/6`, `reach=True`, `flr1=0`, `flr2=0`, `hits=(0/0/0/0)`, `gate=(0.99..1.00/1.00)`, `tau_sat=0.00%`.
- **G5 Challenging Edge Cases (`rigid` 9/9 + `rubber` 9/9 ALL PASS)**:
  - `fast_stairs_1.20` (`rigid`/`rubber`): `top=True(t=3.16/3.18s)`
  - `stairs_yaw10` (`0.80 / 1.00`): `top=True`
  - `mixed_z2_updown_1.20`: `dx=+9.80 / +9.69 m`
  - **`plat10_dropoff` (`0.60 / 0.80 / 1.00 / 1.20 m/s`)**: `rigid` `final_x = 7.51 / 8.24 / 8.92 / 9.61 m`; `rubber` `final_x = 7.50 / 8.22 / 8.90 / 9.60 m` (fixed `P2J_150` `6.95/6.97 m` stall at `10 cm` drop-off).

### Gate 4 — MuJoCo Stepping-Stone Gait Integrity (`rigid`: `4/4 ALL PASS`, 0 FAIL; `rubber`: `4/4 ZERO_FLOOR`, 2 minor `3D` gap warnings)
Tool: `tool/audit_stones_gait_mujoco.py --pit_depths 0.10 0.50 --mirror` (`cmd_vx=0.65`)
- **`rigid` (`4/4 ALL PASS`, 0 FAIL)**:
  - `0.10m std`: `6/6 t=3.38s flr=0 hits=(0/0/0/0) | rel_z=0.318(0.309) pitch=-0.4(2.9) roll=1.5 diag=77.1%(40.3/36.8) L/R_gap=(0.029,0.032) 3D=(0.052,0.055) end_pitch=+1.9° q_clip=0.90%/0.29% tau_sat=0.00%` | Legs `FL=(59.7%|0.08/0.12|+0.21|-2.11|0.165)` `FR=(57.6%|0.08/0.13|+0.21|-2.09|0.160)` `RL=(54.2%|0.08/0.21|+0.18|-2.19|0.158)` `RR=(56.2%|0.09/0.21|+0.22|-2.19|0.158)`
  - `0.10m mir`: `6/6 t=3.40s flr=0 hits=(0/0/0/0) | rel_z=0.318(0.307) pitch=-0.4(2.8) roll=1.1 diag=76.4%(37.5/38.9) L/R_gap=(0.027,0.024) 3D=(0.046,0.047) end_pitch=+1.8° q_clip=0.90%/0.35% tau_sat=0.00%` | Legs `FL=(58.3%|0.08/0.12|+0.21|-2.10|0.159)` `FR=(59.7%|0.08/0.12|+0.23|-2.11|0.164)` `RL=(56.2%|0.09/0.21|+0.21|-2.19|0.156)` `RR=(54.2%|0.08/0.21|+0.17|-2.19|0.162)`
  - `0.50m std`: `6/6 t=3.28s flr=0 hits=(0/0/0/0) | rel_z=0.316(0.306) pitch=-0.8(2.4) roll=2.1 diag=78.6%(38.6/40.0) L/R_gap=(0.028,0.030) 3D=(0.064,0.050) end_pitch=+2.0° q_clip=1.00%/0.24% tau_sat=0.00%` | Legs `FL=(57.9%|0.07/0.12|+0.17|-2.14|0.173)` `FR=(57.9%|0.07/0.12|+0.22|-2.17|0.178)` `RL=(54.3%|0.09/0.22|+0.17|-2.23|0.173)` `RR=(53.6%|0.09/0.22|+0.23|-2.24|0.163)`
  - `0.50m mir`: `6/6 t=3.28s flr=0 hits=(0/0/0/0) | rel_z=0.316(0.308) pitch=-0.7(2.4) roll=1.4 diag=75.7%(38.6/37.1) L/R_gap=(0.030,0.032) 3D=(0.056,0.062) end_pitch=+2.0° q_clip=0.98%/0.24% tau_sat=0.00%` | Legs `FL=(58.6%|0.07/0.12|+0.22|-2.18|0.174)` `FR=(58.6%|0.07/0.11|+0.17|-2.14|0.177)` `RL=(53.6%|0.09/0.22|+0.23|-2.23|0.161)` `RR=(56.4%|0.09/0.23|+0.16|-2.24|0.175)`
- **`rubber` (`4/4 ROBOCON_PASS=True ZERO_FLOOR=True`, `0.50m` `0 FAIL`, `0.10m` left `3D` warning)**:
  - `0.10m std`: `6/6 t=3.36s flr=0 hits=(0/0/0/0) end_pitch=+1.8°`; `front_rear_gap` `L=0.026m(3D=0.044m < 0.045m)`, `R=0.031m(3D=0.048m)`
  - `0.10m mir`: `6/6 t=3.36s flr=0 hits=(0/0/0/0) end_pitch=+1.9°`; `front_rear_gap` `L=0.023m(3D=0.041m < 0.045m)`, `R=0.028m(3D=0.049m)`
  - `0.50m std`: `0 FAIL`, `6/6 t=3.24s flr=0 hits=(0/0/0/0) end_pitch=+2.1°`, `L/R_3D=(0.063,0.052)`
  - `0.50m mir`: `0 FAIL`, `6/6 t=3.26s flr=0 hits=(0/0/0/0) end_pitch=+2.2°`, `L/R_3D=(0.048,0.062)`

### Gate 5 — Official Robocon 16/16 Matrix (`16/16 ROBOCON_PASS=True ZERO_FLOOR=True`)
Tool: `scripts/deploy_mujoco.py --scene robocon_stones` across `Core1–Core8` (`rigid`/`rubber`, `0.10`/`0.50`, `std`/`mir`), `Speed1–Speed4` (`0.60`/`0.80`), `OpenLoop1–2`, `Perturb1–2`:
- **16/16**: `stones_top=6/6([0,1,2,3,4,5])`, `flr1=0`, `flr2=0`, `leg_flr=(0/0/0/0)`, `hits=(0/0/0/0)`, `fell=False`, `tau_sat=0.00%`, `max_pitch=2.9°–3.6°` (`0.50m` `2.9°–3.3°` vs `P2J_150`'s `5.9°–8.6°`).

### Gate 6 — Isaac Lab Exact `L9` (`20×20 cm` Stones, `N=64` Standard + `N=128` Seeded Latency Breakdown)
Tool: `tool/eval_stones_isaaclab.py --terrain robocon_stones_l9 --num_envs 64 --steps 450 --headless` (`noise=True`, `lat ∈ {0..4}` = `0..80 ms`):
| `pit_depth` | `cmd_vx` | `avg_vx` | `avg_rel_z` | `fail_rate` | `bay1` (`>2.3m`) | `bay2` (`>5.0m`) | `wm_RMSE` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.10 m` | `0.60 m/s` | `0.706` | `0.318 m` | `1.6%` | `98.4%` | `98.4%` | `2.04 cm` |
| `0.10 m` | `0.65 m/s` | `0.721` | `0.319 m` | `1.6%` | `98.4%` | `98.4%` | `2.00 cm` |
| `0.10 m` | `0.80 m/s` | `0.790` | `0.321 m` | `4.7%` | `96.9%` | `96.9%` | `2.03 cm` |
| `0.50 m` | `0.60 m/s` | `0.713` | `0.314 m` | `4.7%` | `98.4%` | `98.4%` | `8.66 cm` |
| `0.50 m` | `0.65 m/s` | `0.736` | `0.317 m` | `1.6%` | `100.0%` | `100.0%` | `8.89 cm` |
| `0.50 m` | `0.80 m/s` | `0.780` | `0.318 m` | `14.1%` | `93.8%` | `92.2%` | `8.94 cm` |

Seeded `N=128` (`seed=42`, `pit=0.50 m`, `cmd_vx=0.80 m/s`) per-latency breakdown:
- `lat=0 (0 ms)`: `34/34 (100.0%)`, `fail=0/34`, `wm_RMSE=9.47 cm`
- `lat=1 (20 ms)`: `24/25 (96.0%)`, `fail=1/25`, `wm_RMSE=8.16 cm`
- `lat=2 (40 ms)`: `19/19 (100.0%)`, `fail=0/19`, `wm_RMSE=7.66 cm`
- `lat=3 (60 ms)`: `24/26 (92.3%)`, `fail=2/26`, `wm_RMSE=8.20 cm`
- `lat=4 (80 ms)`: `18/24 (75.0%)`, `fail=5/24`, `wm_RMSE=10.54 cm`
- Aggregate `0–60 ms`: **`101/104 (97.1%)`**; total `120/128 (bay2=93.0%, fail_before_bay2=8/128=6.2%)`, `wm_RMSE=8.92 cm`.

---

## 3. Known Residual Boundaries & Lock Rationale
1. **Extreme corner (`0.50 m` pit + `0.80 m/s` + `lat=4 / 80 ms`)**: Track 2 Option A (`P2O`, `P2P`) empirically established that under the frozen Stage-1 WM (`wm_RMSE ≈ 8.9–10.5 cm` on unseen `0.50 m` pits + `6.4 cm` unobservable latency spread at `0.80 m/s`), `stone_expert`-only tuning (`P2O_120`: `96.9%` L9, `100%` at `0–60 ms`) trades away MuJoCo `0.10 m rubber` rear-leg clearance on `P1` (`2.697 -> 2.687 m`). Compared to official `arclab-hku/MGDP` (`0 ms` camera latency, `30×30 cm` stones, forward-only Stage 2), `P2N_20` already exceeds requirements at `0–60 ms` (`97.1%` at `0.80 m/s`; `98.4–100.0%` at `0.60–0.65 m/s` full `0–80 ms`). Closing the `80 ms` corner would only be pursued via cloned dual-WM (`stone_wm`) if hardware latency is measured `≥ 80 ms` or clean `0.50 m` heightmap reconstruction (`~2–3 cm`) is required.
2. **MuJoCo `0.10 m rubber` left-side `front_rear_gap 3D`**: `0.044 m` (std) / `0.041 m` (mir) vs `0.045 m` audit line (`1–4 mm` below soft warning threshold, improved vs `P2J_150`'s `0.044 / 0.040 m`), with `ROBOCON_PASS=True`, `ZERO_FLOOR=True`, `hits=(0/0/0/0)`, `tau_sat=0.00%`.

---

## 4. Verified Deployment & Audit Commands

```bash
# Official Robocon Stepping-Stones Sim2Sim verification
OMP_NUM_THREADS=4 /home/rum/env_isaaclab/bin/python /home/rum/isaac/MGDP/scripts/deploy_mujoco.py \
  --policy /home/rum/isaac/MGDP/logs/go2_mgdp_stage2/stage2_locked_baseline/policy_deploy_stage2_locked.pt \
  --scene robocon_stones --foot_contact rigid --pit_depth 0.50 --cmd_vx 0.65 --heading_hold

# Flat + Generalization + Stepping-Stone Auditors
OMP_NUM_THREADS=4 /home/rum/env_isaaclab/bin/python /home/rum/isaac/MGDP/tool/audit_gait_mujoco.py \
  --policy /home/rum/isaac/MGDP/logs/go2_mgdp_stage2/stage2_locked_baseline/policy_deploy_stage2_locked.pt \
  --profile natural --foot_contact rigid

OMP_NUM_THREADS=4 /home/rum/env_isaaclab/bin/python /home/rum/isaac/MGDP/tool/audit_generalization_mujoco.py \
  --policy /home/rum/isaac/MGDP/logs/go2_mgdp_stage2/stage2_locked_baseline/policy_deploy_stage2_locked.pt \
  --foot_contact rigid --groups G1 G2 G3 G4 G5
```
