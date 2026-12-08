"""Single-file self-contained Isaac Lab 2.3.2 EnvCfgs for Unitree Go2 + Official D435 MGDP.

Two stages following official arclab-hku/MGDP:
  - Go2MGDPStage1EnvCfg: General multi-terrain pretraining (flat, slopes, stairs, boxes, hurdles, gaps)
  - Go2MGDPStage2EnvCfg: Extreme terrains + 1:1 Robocon 2027 20x20 cm Stones-2Rows, random stones, beams, gaps, hurdles
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCameraCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from mgdp_lab.assets.go2 import (
    GO2_BASE_HEIGHT_TARGET,
    GO2_BASE_LINK_NAME,
    GO2_CFG,
    GO2_FOOT_LINK_REGEX,
    GO2_JOINT_NAMES,
)
from mgdp_lab.envs import mdp
from mgdp_lab.sensors.d435_depth import make_go2_d435_camera_cfg
from mgdp_lab.terrains.mgdp_terrains import (
    MGDP_STAGE0_TERRAIN_CFG,
    MGDP_STAGE1_TERRAIN_CFG,
    MGDP_STAGE2_TERRAIN_CFG,
)


# High-resolution 5cm ego-centric local elevation map:
#   size=(1.60, 1.00), resolution=0.05, offset_x=+0.35 -> x in [-0.45, +1.15] m (33 pts), y in [-0.50, +0.50] m (21 pts)
#   33 x 21 = 693 pts: each 20x20cm stepping stone spans a sharp 4x4 grid block (2x finer than 10cm!),
#   covering from behind rear feet (-0.45 m) to 1.15 m ahead.
# Square-pixel D435 depth (32x56 -> aspect 1.75 -> MuJoCo fovy=58 deg gives HFOV=87.9 deg vs real D435 87.0 deg!).
HEIGHT_GRID_NX = 33
HEIGHT_GRID_NY = 21
DEPTH_HEIGHT = 32
DEPTH_WIDTH = 56


@configclass
class Go2MGDPSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=MGDP_STAGE1_TERRAIN_CFG,
        max_init_terrain_level=3,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    robot: ArticulationCfg = GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # High-res 5cm ego-centric local elevation map (33x21, ordering='yx' -> exact (33, 21) image)
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.35, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=(1.60, 1.00), ordering="yx"),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    # Compact support-surface scanner around the robot footprint for base height / clearance rewards
    height_scanner_small = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.10, size=(0.50, 0.40), ordering="yx"),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    # Official Go2 Intel RealSense D435 Warp RayCasterCamera: pos=(0.34, 0, 0.07), pitch=30 deg down, 87x58 deg FOV
    d435_camera: RayCasterCameraCfg = make_go2_d435_camera_cfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        mesh_prim_paths=["/World/ground"],
        height=DEPTH_HEIGHT,
        width=DEPTH_WIDTH,
        pos=(0.34, 0.0, 0.07),
        pitch_down_deg=30.0,
        update_period=0.10,
        max_distance=3.5,
        debug_vis=False,
    )

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=750.0),
    )


@configclass
class CommandsCfg:
    base_velocity = mdp.StructuredVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(3.0, 5.0),
        rel_standing_envs=0.12,
        rel_pure_yaw_envs=0.32,
        rel_pure_straight_envs=0.24,
        pure_yaw_range=(0.40, 1.00),
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.4),
            lin_vel_y=(-0.6, 0.6),
            ang_vel_z=(-1.2, 1.2),
        ),
    )


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=GO2_JOINT_NAMES,
        scale=0.25,
        use_default_offset=True,
        preserve_order=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Deployable 45-dim pure clock-free proprioception (10-frame history feeds estimator + proprio_encoder)."""

        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            noise=Unoise(n_min=-0.06, n_max=0.06),
            clip=(-100.0, 100.0),
            scale=0.25,
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.015, n_max=0.015),
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=GO2_JOINT_NAMES, preserve_order=True)},
            noise=Unoise(n_min=-0.03, n_max=0.03),
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=GO2_JOINT_NAMES, preserve_order=True)},
            noise=Unoise(n_min=-1.5, n_max=1.5),
            clip=(-100.0, 100.0),
            scale=0.05,
        )
        actions = ObsTerm(
            func=mdp.last_action,
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 1

    @configclass
    class PrivilegedCfg(ObsGroup):
        """Privileged ground-truth targets for Critic, proprio estimator, and MGDP World Model:
        base_lin_vel (3) + foot_heights_rel (4) + rel_height_scan (693) = 700 dim.
        """

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, clip=(-5.0, 5.0), scale=1.0)
        foot_heights = ObsTerm(
            func=mdp.foot_heights_rel_base,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True
                )
            },
            clip=(-0.6, 0.6),
            scale=1.0,
        )
        height_scan = ObsTerm(
            func=mdp.rel_height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "clip_range": (-1.0, 1.0)},
            clip=(-1.0, 1.0),
            scale=1.0,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class EventCfg:
    randomize_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=GO2_BASE_LINK_NAME),
            "mass_distribution_params": (-1.6, 0.4),
            "operation": "add",
            "recompute_inertia": True,
        },
    )
    randomize_base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=GO2_BASE_LINK_NAME),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.02, 0.02), "z": (-0.02, 0.02)},
        },
    )
    randomize_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.2, 1.6),
            "dynamic_friction_range": (0.2, 1.6),
            "restitution_range": (0.0, 0.3),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    randomize_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.80, 1.15),
            "damping_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.75, 1.25), "velocity_range": (0.0, 0.0)},
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.35, 0.35), "y": (-0.35, 0.35), "z": (0.0, 0.02), "yaw": (-math.pi, math.pi)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 6.0),
        params={
            "velocity_range": {
                "x": (-0.4, 0.4),
                "y": (-0.4, 0.4),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            }
        },
    )


@configclass
class RewardsCfg:
    """Clock-free MOS-CTS-grade natural elastic Go2 locomotion + rough-terrain & stepping-stone rewards."""

    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp_terrain_aware,
        weight=3.0,
        params={
            "command_name": "base_velocity",
            "std_flat": 0.25,
            "std_rough": 0.35,
            "std_pit": 0.40,
            "asset_cfg": SceneEntityCfg("robot"),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
        },
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=1.5,
        params={"command_name": "base_velocity", "std": 0.25},
    )
    pure_yaw_lin_vel_l1 = RewTerm(
        func=mdp.pure_yaw_lin_vel_l1,
        weight=-1.0,
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot")},
    )
    lin_vel_z_l2 = RewTerm(
        func=mdp.lin_vel_z_l2_terrain_aware,
        weight=-2.5,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "rough_scale": 0.0,
        },
    )
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewTerm(
        func=mdp.flat_orientation_l2_terrain_aware,
        weight=-3.5,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "rough_pitch_scale": 0.05,
            "rough_roll_scale": 0.50,
            "pit_pitch_scale": 0.50,
            "pit_roll_scale": 0.80,
        },
    )
    base_height_l2 = RewTerm(
        func=mdp.base_height_rel_terrain_l2,
        weight=-2.5,
        params={
            "target_height": 0.330,
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("height_scanner_small"),
            "height_quantile": 0.50,
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "flat_scale": 6.0,
            "rough_target_offset": 0.010,
        },
    )
    flat_diagonal_trot = RewTerm(
        func=mdp.flat_diagonal_trot_reward,
        weight=0.9,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=GO2_FOOT_LINK_REGEX),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "contact_threshold": 1.0,
            "non_diag_penalty": 1.0,
            "flight_penalty": 1.5,
            "single_foot_penalty": 0.5,
            "all4_penalty": 0.0,
        },
    )
    flat_natural_air_time = RewTerm(
        func=mdp.flat_natural_air_time_reward,
        weight=0.8,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=GO2_FOOT_LINK_REGEX),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "target_air": 0.23,
            "air_std": 0.080,
            "min_air": 0.05,
            "short_air_thr": 0.17,
            "short_air_penalty": 0.70,
            "min_cycle": 0.39,
            "cycle_penalty": 1.2,
            "min_contact": 0.08,
            "max_contact": 0.60,
            "max_cur_air": 0.36,
            "contact_threshold": 1.0,
        },
    )
    feet_clearance = RewTerm(
        func=mdp.feet_clearance_regulation,
        weight=-0.08,
        params={
            "base_height_target": 0.330,
            "asset_cfg": SceneEntityCfg("robot", body_names=GO2_FOOT_LINK_REGEX),
            "sensor_cfg": SceneEntityCfg("height_scanner_small"),
            "height_quantile": 0.50,
        },
    )
    terrain_foot_clearance = RewTerm(
        func=mdp.terrain_foot_clearance_penalty,
        weight=-1.5,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", body_names=GO2_FOOT_LINK_REGEX),
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=GO2_FOOT_LINK_REGEX),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "clearance_margin": 0.060,
            "scan_radius": 0.24,
            "contact_threshold": 2.0,
            "pit_scale": 0.0,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide_penalty,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=GO2_FOOT_LINK_REGEX),
            "asset_cfg": SceneEntityCfg("robot", body_names=GO2_FOOT_LINK_REGEX),
        },
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble_penalty,
        weight=-1.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=GO2_FOOT_LINK_REGEX)},
    )
    hip_pos_penalty = RewTerm(
        func=mdp.hip_pos_penalty_non_yaw,
        weight=-0.25,
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint")},
    )
    x_command_hip_regular = RewTerm(
        func=mdp.x_command_hip_regular,
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
            "pit_scale": 0.15,
        },
    )
    hip_inward_adduction = RewTerm(
        func=mdp.hip_inward_adduction_penalty,
        weight=-1.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
            "target_abduction": 0.03,
            "quad_scale": 3.0,
            "pit_scale": 0.25,
        },
    )
    joint_pos_penalty = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.02,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_(thigh|calf)_joint")},
    )
    joint_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=GO2_JOINT_NAMES)},
    )
    joint_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=GO2_JOINT_NAMES)},
    )
    joint_power = RewTerm(
        func=mdp.joint_power_l1,
        weight=-2.0e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=GO2_JOINT_NAMES)},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.015)
    action_smoothness_l2 = RewTerm(func=mdp.action_smoothness_l2, weight=-0.01)
    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=GO2_JOINT_NAMES)},
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts_terrain_aware,
        weight=-4.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_hip|.*_thigh|.*_calf"),
            "threshold": 1.0,
            "down_stairs_scale": 0.35,
        },
    )
    stand_still = RewTerm(
        func=mdp.stand_still_joint_deviation,
        weight=-1.5,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=GO2_JOINT_NAMES),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "rough_scale": 0.25,
        },
    )
    stand_still_feet = RewTerm(
        func=mdp.feet_contact_without_cmd,
        weight=-1.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=GO2_FOOT_LINK_REGEX),
        },
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    illegal_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base|Head_upper|Head_lower"), "threshold": 1.0},
    )
    pit_fall = DoneTerm(
        func=mdp.base_deep_fall_termination,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("height_scanner_small"),
            "min_rel_z": -0.15,
        },
    )


@configclass
class CurriculumCfg:
    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


@configclass
class Go2MGDPStage1EnvCfg(ManagerBasedRLEnvCfg):
    """MGDP Stage 1: General Multi-Terrain Perception & Locomotion (Unitree Go2 + Official D435)."""

    scene: Go2MGDPSceneCfg = Go2MGDPSceneCfg(num_envs=1024, env_spacing=2.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 16.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 256 * 1024
        self.sim.physx.gpu_collision_stack_size = 128 * 1024 * 1024
        self.sim.physx.enable_external_forces_every_iteration = True

        self.commands.base_velocity.nonflat_forward_bias = True
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        self.scene.height_scanner_small.update_period = self.decimation * self.sim.dt
        self.scene.d435_camera.update_period = self.decimation * self.sim.dt  # 50 Hz raw fed into D435 10 Hz latency ring
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class Go2MGDPStage0EnvCfg(Go2MGDPStage1EnvCfg):
    """MGDP Stage 0: Pure Flat Clock-Free Natural Elastic Go2 Locomotion."""

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 20.0
        self.scene.terrain.terrain_generator = MGDP_STAGE0_TERRAIN_CFG
        self.scene.terrain.max_init_terrain_level = 0
        self.curriculum = None
        self.commands.base_velocity.nonflat_forward_bias = False
        self.commands.base_velocity.rel_pure_yaw_envs = 0.22
        self.commands.base_velocity.rel_pure_straight_envs = 0.28
        self.rewards.stand_still.params["rough_scale"] = 1.0
        self.rewards.terrain_foot_clearance = None
        self.rewards.base_height_l2.params["rough_target_offset"] = 0.0


@configclass
class Go2MGDPStage2EnvCfg(Go2MGDPStage1EnvCfg):
    """MGDP Stage 2: Unified Clock-Free All-Terrain + 1:1 Robocon 2027 20x20x10 cm Stepping Stones."""

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 12.0  # Faster curriculum turnover on 8m stone lanes (2 bays = 5.6m)
        self.scene.terrain.terrain_generator = MGDP_STAGE2_TERRAIN_CFG
        self.scene.terrain.max_init_terrain_level = 2

        self.rewards.base_height_l2.params["pit_height_quantile"] = 0.95
        self.rewards.feet_clearance.params["pit_height_quantile"] = 0.95

        # Stage 2 stepping-stone progress, foothold, posture guard, and pit-drop shaping (strictly pit-only)
        self.rewards.forward_progress = RewTerm(
            func=mdp.forward_progress_reward,
            weight=2.0,
            params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot"), "pit_only": True},
        )
        self.rewards.stone_foothold = RewTerm(
            func=mdp.foothold_on_top_reward,
            weight=4.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=GO2_FOOT_LINK_REGEX),
                "asset_cfg": SceneEntityCfg("robot", body_names=GO2_FOOT_LINK_REGEX),
                "min_forward_offset": 0.42,
                "max_feet": 2.0,
                "command_name": "base_velocity",
            },
        )
        # Per-stone one-time top-contact bonus (60 * dt=0.02 = +1.2 undiscounted per new stone -> strong guidance without KL shock)
        self.rewards.stone_progress = RewTerm(
            func=mdp.robocon_stone_progress_bonus,
            weight=60.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=GO2_FOOT_LINK_REGEX),
                "asset_cfg": SceneEntityCfg("robot", body_names=GO2_FOOT_LINK_REGEX),
            },
        )
        # Penalize feet plunging below stone top (z < origin_z - 0.035m)
        self.rewards.foot_gap_drop = RewTerm(
            func=mdp.foot_gap_drop_penalty,
            weight=-12.0,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=GO2_FOOT_LINK_REGEX), "foot_drop_threshold": 0.035},
        )
        self.rewards.stone_joint_posture = RewTerm(
            func=mdp.stone_joint_posture_penalty,
            weight=-1.2,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "sensor_cfg": SceneEntityCfg("height_scanner_small"),
                "max_hip_abs": 0.24,
                "min_calf": -2.30,
                "min_rear_thigh": 0.25,
                "max_front_thigh": 1.45,
                "max_foot_clear": 0.18,
                "min_ipsi_foot_dist": 0.095,
                "ipsi_sep_gain": 1.5,
            },
        )

        # Stage 2A: Non-instant-death curriculum (min_feet_failed=3 under heavy -12 foot_gap_drop + anti-cheat promotion gate)
        self.terminations.pit_fall = DoneTerm(
            func=mdp.pit_fall_termination,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=GO2_FOOT_LINK_REGEX),
                "foot_drop_threshold": 0.072,
                "base_drop_threshold": -0.05,
                "min_feet_failed": 3,
            },
        )
        # Anti-camping termination on pit envs only (2.8s grace, zero false kills on flat/stairs after resample)
        self.terminations.stagnation = DoneTerm(
            func=mdp.stagnation_termination,
            params={
                "command_name": "base_velocity",
                "asset_cfg": SceneEntityCfg("robot"),
                "grace_steps": 140,
                "min_avg_speed": 0.18,
                "pit_only": True,
            },
        )
        # Promote once Bay 1 (dx >= 2.35m -> P1) or stairs/random_stones is cleanly traversed
        self.curriculum.terrain_levels.params = {
            "require_distance_only": True,
            "distance_threshold": 2.35,
            "min_level": 0,
        }
        # Selective per-terrain commands: flat keeps Stage 1 omni/yaw/straight, stairs keeps nonflat_forward_bias,
        # robocon_stones gets 70% heading-hold + 25% open-loop forward, random_stones gets forward+omni.
        self.commands.base_velocity.nonflat_forward_bias = False
        self.commands.base_velocity.terrain_aware_stage2 = True
        self.commands.base_velocity.heading_command = True
        self.commands.base_velocity.rel_heading_envs = 0.0
        self.commands.base_velocity.ranges.heading = (-0.08, 0.08)
        self.events.reset_base.params["pose_range"] = {
            "x": (-0.12, 0.12),
            "y": (-0.10, 0.10),
            "z": (0.0, 0.02),
            "yaw": (-0.14, 0.14),
        }
