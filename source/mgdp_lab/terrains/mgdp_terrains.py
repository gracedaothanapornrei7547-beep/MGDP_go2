"""MGDP Stage 1 (general multi-terrain) and Stage 2 (Robocon 2027 stepping stones & extreme gaps) terrains.

All sub-terrains generate pure watertight trimesh meshes so both PhysX 5 collision
and NVIDIA Warp RayCaster / RayCasterCamera see exact obstacle & pit geometry.
"""

from __future__ import annotations

import numpy as np
import trimesh
import isaaclab.terrains as terrain_gen
from isaaclab.utils import configclass


# Per-tile monotonic counters guarantee diverse layouts/pit-depths across columns within the same difficulty row
_ROBOCON_TILE_COUNTER = 0
_RAND_STONES_TILE_COUNTER = 0
_PLAT_DROPOFF_TILE_COUNTER = 0


# -----------------------------------------------------------------------------
# 1. Robocon 2027 1:1 Staggered Two-Row Stepping Stones (Stones-2Rows)
#    Row 0: wide stones (46x38 cm), shallow pit -> Row 8~9: exact 20x20 cm, 10~50 cm pit
# -----------------------------------------------------------------------------
def robocon_stones_2rows_terrain(
    difficulty: float, cfg: RoboconStones2RowsTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    global _ROBOCON_TILE_COUNTER
    _ROBOCON_TILE_COUNTER += 1
    tile_seed = int(round(difficulty * 100000)) + 2027 + _ROBOCON_TILE_COUNTER * 9973
    rng = np.random.default_rng(tile_seed)

    meshes: list[trimesh.Trimesh] = []
    size_x, size_y = cfg.size
    ph = cfg.platform_height

    prog = float(np.clip((difficulty - 0.05) / 0.70, 0.0, 1.0)) if cfg.progressive_curriculum else 1.0
    if getattr(cfg, "pit_depth_choices", ()) and prog >= 0.65:
        pit_depth = float(rng.choice(cfg.pit_depth_choices))
    elif getattr(cfg, "pit_depth_choices", ()):
        pit_depth = float(cfg.pit_depth_easy)
    else:
        pit_depth = cfg.pit_depth_easy + prog * (cfg.pit_depth - cfg.pit_depth_easy)
    sx = cfg.stone_size_easy[0] + prog * (cfg.stone_size[0] - cfg.stone_size_easy[0])
    sy = cfg.stone_size_easy[1] + prog * (cfg.stone_size[1] - cfg.stone_size_easy[1])
    lip_ext = (1.0 - prog) * cfg.lip_ext_easy

    floor_z = ph - pit_depth
    pillar_h = ph - floor_z
    pillar_cz = floor_z + 0.5 * pillar_h
    oy = max(0.0, 0.5 * (size_y - 0.80))
    ox = 0.20 if cfg.num_bays >= 2 else max(0.0, 0.5 * (size_x - 3.5))

    # Pit floor slab
    gt = cfg.ground_thickness
    meshes.append(
        trimesh.creation.box(
            extents=(size_x, size_y, gt),
            transform=trimesh.transformations.translation_matrix([0.5 * size_x, 0.5 * size_y, floor_z - 0.5 * gt]),
        )
    )

    # Start / middle / end platforms
    if cfg.num_bays >= 2:
        plat_spans = [
            (0.0, ox + 0.80 + lip_ext),
            (ox + 2.70 - lip_ext, ox + 3.50 + lip_ext),
            (ox + 5.40 - lip_ext, size_x),
        ]
    else:
        plat_spans = [(ox + 0.0, ox + 0.80 + lip_ext), (ox + 2.70 - lip_ext, ox + 3.50)]

    for x0, x1 in plat_spans:
        plen = max(0.20, x1 - x0)
        meshes.append(
            trimesh.creation.box(
                extents=(plen, 0.80, pillar_h),
                transform=trimesh.transformations.translation_matrix([0.5 * (x0 + x1), oy + 0.40, pillar_cz]),
            )
        )

    # 1:1 Robocon 2027 staggered 6-stone bays (50/50 left-first vs right-first mirror to eliminate yaw bias!)
    mirror_y = bool(cfg.random_mirror and (rng.random() < 0.5))
    centers = [
        (1.0, 0.6),
        (1.3, 0.2),
        (1.6, 0.6),
        (1.9, 0.2),
        (2.2, 0.6),
        (2.5, 0.2),
    ]
    if cfg.num_bays >= 2:
        centers.extend([(3.7, 0.6), (4.0, 0.2), (4.3, 0.6), (4.6, 0.2), (4.9, 0.6), (5.2, 0.2)])
    if mirror_y:
        centers = [(cx, 0.80 - cy) for (cx, cy) in centers]

    for cx, cy in centers:
        if cfg.stone_xy_jitter[0] > 0.0 or cfg.stone_xy_jitter[1] > 0.0:
            cx += float(rng.uniform(-cfg.stone_xy_jitter[0], cfg.stone_xy_jitter[0])) * prog
            cy += float(rng.uniform(-cfg.stone_xy_jitter[1], cfg.stone_xy_jitter[1])) * prog
        dz = float(rng.uniform(-cfg.stone_height_jitter, cfg.stone_height_jitter)) * prog
        top_z = max(floor_z + 0.05, ph + dz)
        sh = top_z - floor_z
        meshes.append(
            trimesh.creation.box(
                extents=(sx, sy, sh),
                transform=trimesh.transformations.translation_matrix([ox + cx, oy + cy, floor_z + 0.5 * sh]),
            )
        )

    # Add side landing walkways outside the 0.8m lane? No: leave deep pit to enforce staying on stones.
    origin = np.array([ox + 0.40, oy + 0.40, ph], dtype=np.float64)
    return meshes, origin


@configclass
class RoboconStones2RowsTerrainCfg(terrain_gen.SubTerrainBaseCfg):
    function = robocon_stones_2rows_terrain
    platform_height: float = 0.10
    stone_size: tuple[float, float] = (0.20, 0.20)
    stone_size_easy: tuple[float, float] = (0.44, 0.36)
    pit_depth: float = 0.50
    pit_depth_easy: float = 0.12
    pit_depth_choices: tuple[float, ...] = ()
    lip_ext_easy: float = 0.16
    stone_xy_jitter: tuple[float, float] = (0.02, 0.02)
    stone_height_jitter: float = 0.015
    ground_thickness: float = 0.20
    progressive_curriculum: bool = True
    random_mirror: bool = True
    num_bays: int = 2


# -----------------------------------------------------------------------------
# 2. Randomized Stepping Stones Field (forces true visual foothold selection, anti-memorization)
# -----------------------------------------------------------------------------
def random_stepping_stones_terrain(
    difficulty: float, cfg: RandomSteppingStonesTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    global _RAND_STONES_TILE_COUNTER
    _RAND_STONES_TILE_COUNTER += 1
    rng = np.random.default_rng(int(round(difficulty * 10000)) + 99 + _RAND_STONES_TILE_COUNTER * 9973)

    meshes: list[trimesh.Trimesh] = []
    size_x, size_y = cfg.size
    ph = cfg.platform_height
    prog = float(np.clip((difficulty - 0.05) / 0.80, 0.0, 1.0))

    if getattr(cfg, "pit_depth_choices", ()) and prog >= 0.65:
        pit_depth = float(rng.choice(cfg.pit_depth_choices))
    elif getattr(cfg, "pit_depth_choices", ()):
        pit_depth = float(cfg.pit_depth_easy)
    else:
        pit_depth = cfg.pit_depth_easy + prog * (cfg.pit_depth - cfg.pit_depth_easy)
    stone_w = cfg.stone_width_easy + prog * (cfg.stone_width_hard - cfg.stone_width_easy)
    gap_w = cfg.gap_easy + prog * (cfg.gap_hard - cfg.gap_easy)
    floor_z = ph - pit_depth
    pillar_h = ph - floor_z
    gt = cfg.ground_thickness

    # Pit floor
    meshes.append(
        trimesh.creation.box(
            extents=(size_x, size_y, gt),
            transform=trimesh.transformations.translation_matrix([0.5 * size_x, 0.5 * size_y, floor_z - 0.5 * gt]),
        )
    )

    # Central spawn platform (1.6m x 1.6m)
    cx0, cy0 = 0.5 * size_x, 0.5 * size_y
    pad = cfg.spawn_pad_size
    meshes.append(
        trimesh.creation.box(
            extents=(pad, pad, pillar_h),
            transform=trimesh.transformations.translation_matrix([cx0, cy0, floor_z + 0.5 * pillar_h]),
        )
    )

    # Surrounding grid of discrete stones with random offsets
    pitch = stone_w + gap_w
    xs = np.arange(0.5 * pitch, size_x - 0.4 * pitch, pitch)
    ys = np.arange(0.5 * pitch, size_y - 0.4 * pitch, pitch)
    for gx in xs:
        for gy in ys:
            if abs(gx - cx0) < 0.5 * pad + 0.35 * stone_w and abs(gy - cy0) < 0.5 * pad + 0.35 * stone_w:
                continue
            jx = float(rng.uniform(-0.25 * gap_w, 0.25 * gap_w))
            jy = float(rng.uniform(-0.25 * gap_w, 0.25 * gap_w))
            dz = float(rng.uniform(-cfg.max_height_jitter, cfg.max_height_jitter)) * prog
            top_z = max(floor_z + 0.05, ph + dz)
            sh = top_z - floor_z
            meshes.append(
                trimesh.creation.box(
                    extents=(stone_w, stone_w, sh),
                    transform=trimesh.transformations.translation_matrix([gx + jx, gy + jy, floor_z + 0.5 * sh]),
                )
            )

    origin = np.array([cx0, cy0, ph], dtype=np.float64)
    return meshes, origin


@configclass
class RandomSteppingStonesTerrainCfg(terrain_gen.SubTerrainBaseCfg):
    function = random_stepping_stones_terrain
    platform_height: float = 0.10
    spawn_pad_size: float = 1.60
    stone_width_easy: float = 0.48
    stone_width_hard: float = 0.22
    gap_easy: float = 0.08
    gap_hard: float = 0.24
    pit_depth_easy: float = 0.12
    pit_depth: float = 0.45
    pit_depth_choices: tuple[float, ...] = ()
    max_height_jitter: float = 0.04
    ground_thickness: float = 0.20


# -----------------------------------------------------------------------------
# 3. Narrow Balance Beam / Single Bridge (MGDP single-bridge & Robocon 400mm beam)
# -----------------------------------------------------------------------------
def narrow_beam_terrain(
    difficulty: float, cfg: NarrowBeamTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    meshes: list[trimesh.Trimesh] = []
    size_x, size_y = cfg.size
    ph = cfg.platform_height
    prog = float(np.clip((difficulty - 0.05) / 0.80, 0.0, 1.0))

    beam_w = cfg.beam_width_easy + prog * (cfg.beam_width_hard - cfg.beam_width_easy)
    pit_depth = cfg.pit_depth
    floor_z = ph - pit_depth
    pillar_h = ph - floor_z
    pillar_cz = floor_z + 0.5 * pillar_h
    gt = cfg.ground_thickness

    meshes.append(
        trimesh.creation.box(
            extents=(size_x, size_y, gt),
            transform=trimesh.transformations.translation_matrix([0.5 * size_x, 0.5 * size_y, floor_z - 0.5 * gt]),
        )
    )
    # Start platform [0, 1.4], Beam [1.4, size_x - 1.4], End platform [size_x - 1.4, size_x]
    cy = 0.5 * size_y
    meshes.append(
        trimesh.creation.box(
            extents=(1.4, 1.6, pillar_h),
            transform=trimesh.transformations.translation_matrix([0.7, cy, pillar_cz]),
        )
    )
    beam_len = max(1.0, size_x - 2.8)
    meshes.append(
        trimesh.creation.box(
            extents=(beam_len, beam_w, pillar_h),
            transform=trimesh.transformations.translation_matrix([1.4 + 0.5 * beam_len, cy, pillar_cz]),
        )
    )
    meshes.append(
        trimesh.creation.box(
            extents=(1.4, 1.6, pillar_h),
            transform=trimesh.transformations.translation_matrix([size_x - 0.7, cy, pillar_cz]),
        )
    )
    origin = np.array([0.7, cy, ph], dtype=np.float64)
    return meshes, origin


@configclass
class NarrowBeamTerrainCfg(terrain_gen.SubTerrainBaseCfg):
    function = narrow_beam_terrain
    platform_height: float = 0.10
    beam_width_easy: float = 0.80
    beam_width_hard: float = 0.36
    pit_depth: float = 0.45
    ground_thickness: float = 0.20


# -----------------------------------------------------------------------------
# 4. Continuous Gaps / Ditch (MGDP continuous-gaps & Robocon 360mm ditch)
# -----------------------------------------------------------------------------
def continuous_gaps_terrain(
    difficulty: float, cfg: ContinuousGapsTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    meshes: list[trimesh.Trimesh] = []
    size_x, size_y = cfg.size
    ph = cfg.platform_height
    prog = float(np.clip((difficulty - 0.05) / 0.80, 0.0, 1.0))

    gap_len = cfg.gap_easy + prog * (cfg.gap_hard - cfg.gap_easy)
    land_len = cfg.land_len
    pit_depth = cfg.pit_depth
    floor_z = ph - pit_depth
    pillar_h = ph - floor_z
    pillar_cz = floor_z + 0.5 * pillar_h
    gt = cfg.ground_thickness

    meshes.append(
        trimesh.creation.box(
            extents=(size_x, size_y, gt),
            transform=trimesh.transformations.translation_matrix([0.5 * size_x, 0.5 * size_y, floor_z - 0.5 * gt]),
        )
    )

    lane_w = max(1.2, size_y - 0.4)
    cy = 0.5 * size_y
    x = 0.0
    # Start platform 1.6m
    meshes.append(
        trimesh.creation.box(
            extents=(1.6, lane_w, pillar_h),
            transform=trimesh.transformations.translation_matrix([0.8, cy, pillar_cz]),
        )
    )
    x = 1.6 + gap_len
    while x < size_x - 0.6:
        slab_len = min(land_len, size_x - x)
        if slab_len < 0.25:
            break
        meshes.append(
            trimesh.creation.box(
                extents=(slab_len, lane_w, pillar_h),
                transform=trimesh.transformations.translation_matrix([x + 0.5 * slab_len, cy, pillar_cz]),
            )
        )
        x += slab_len + gap_len

    origin = np.array([0.8, cy, ph], dtype=np.float64)
    return meshes, origin


@configclass
class ContinuousGapsTerrainCfg(terrain_gen.SubTerrainBaseCfg):
    function = continuous_gaps_terrain
    platform_height: float = 0.10
    gap_easy: float = 0.10
    gap_hard: float = 0.42
    land_len: float = 0.90
    pit_depth: float = 0.45
    ground_thickness: float = 0.20


# -----------------------------------------------------------------------------
# 5. Progressive Hurdle Walls (MGDP hurdle & Robocon 300mm high wall)
# -----------------------------------------------------------------------------
def hurdle_wall_terrain(
    difficulty: float, cfg: HurdleWallTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    meshes: list[trimesh.Trimesh] = []
    size_x, size_y = cfg.size
    prog = float(np.clip((difficulty - 0.05) / 0.80, 0.0, 1.0))
    wall_h = cfg.wall_height_easy + prog * (cfg.wall_height_hard - cfg.wall_height_easy)
    gt = cfg.ground_thickness

    meshes.append(
        trimesh.creation.box(
            extents=(size_x, size_y, gt),
            transform=trimesh.transformations.translation_matrix([0.5 * size_x, 0.5 * size_y, -0.5 * gt]),
        )
    )
    wall_w = max(1.0, size_y - 0.2)
    for dx in cfg.wall_offsets_x:
        wx = cfg.spawn_x + dx
        if 0.3 < wx < size_x - 0.3:
            meshes.append(
                trimesh.creation.box(
                    extents=(cfg.wall_thickness, wall_w, wall_h),
                    transform=trimesh.transformations.translation_matrix([wx, 0.5 * size_y, 0.5 * wall_h]),
                )
            )
    origin = np.array([cfg.spawn_x, 0.5 * size_y, 0.0], dtype=np.float64)
    return meshes, origin


@configclass
class HurdleWallTerrainCfg(terrain_gen.SubTerrainBaseCfg):
    function = hurdle_wall_terrain
    wall_thickness: float = 0.10
    wall_height_easy: float = 0.08
    wall_height_hard: float = 0.28
    spawn_x: float = 1.0
    wall_offsets_x: tuple[float, ...] = (1.5, 4.0)
    ground_thickness: float = 0.20


# -----------------------------------------------------------------------------
# Stage 0 Pure Flat Terrain (rl-locomotion-audit Stage 0 hard gate lock)
# -----------------------------------------------------------------------------
MGDP_STAGE0_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=15.0,
    num_rows=10,
    num_cols=10,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    curriculum=False,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0),
    },
)


# -----------------------------------------------------------------------------
# Stage 1 General Multi-Terrain (MGDP perception pretraining + general locomotion)
# -----------------------------------------------------------------------------
MGDP_STAGE1_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=15.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    curriculum=True,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.40),
        "rough_slope": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.05,
            noise_range=(0.01, 0.05),
            noise_step=0.01,
            border_width=0.25,
        ),
        "stairs_climb_up": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.30,
            step_height_range=(0.06, 0.19),
            step_width=0.30,
            platform_width=2.0,
            border_width=1.6,
            holes=False,
        ),
        "stairs_walk_down": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.06, 0.19),
            step_width=0.30,
            platform_width=2.0,
            border_width=1.6,
            holes=False,
        ),
        "discrete_boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.10,
            grid_width=0.45,
            grid_height_range=(0.02, 0.12),
            platform_width=2.0,
        ),
    },
)


# -----------------------------------------------------------------------------
# Stage 2 Extreme & Robocon 2027 Stepping-Stones Terrain (MGDP Stage 2 fine-tune)
# -----------------------------------------------------------------------------
MGDP_STAGE2_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=15.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    curriculum=True,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.20),
        "stairs_climb_up": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.06, 0.19),
            step_width=0.30,
            platform_width=2.0,
            border_width=1.6,
            holes=False,
        ),
        "robocon_stones_2rows": RoboconStones2RowsTerrainCfg(
            proportion=0.55,
            platform_height=0.10,
            stone_size=(0.20, 0.20),
            stone_size_easy=(0.56, 0.42),
            pit_depth=0.50,
            pit_depth_easy=0.10,
            pit_depth_choices=(0.10, 0.10, 0.25, 0.50),
            lip_ext_easy=0.25,
            stone_xy_jitter=(0.015, 0.015),
            stone_height_jitter=0.008,
            random_mirror=True,
            num_bays=2,
        ),
        "random_stones": RandomSteppingStonesTerrainCfg(
            proportion=0.10,
            platform_height=0.10,
            stone_width_easy=0.56,
            stone_width_hard=0.22,
            gap_easy=0.04,
            gap_hard=0.22,
            pit_depth_easy=0.10,
            pit_depth=0.50,
            pit_depth_choices=(0.10, 0.25, 0.50),
            max_height_jitter=0.015,
        ),
    },
)


# -----------------------------------------------------------------------------
# Stage 2H Generalized Multi-Terrain + Stepping Stones (Full Speed & Blind Fallback)
# -----------------------------------------------------------------------------
MGDP_STAGE2_GEN_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=15.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    curriculum=True,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.15),
        "stairs_climb_up": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.20,
            step_height_range=(0.06, 0.19),
            step_width=0.30,
            platform_width=2.0,
            border_width=1.6,
            holes=False,
        ),
        "stairs_walk_down": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.06, 0.19),
            step_width=0.30,
            platform_width=2.0,
            border_width=1.6,
            holes=False,
        ),
        "rough_slope": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.05,
            noise_range=(0.01, 0.05),
            noise_step=0.01,
            border_width=0.25,
        ),
        "discrete_boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.05,
            grid_width=0.45,
            grid_height_range=(0.02, 0.12),
            platform_width=2.0,
        ),
        "robocon_stones_2rows": RoboconStones2RowsTerrainCfg(
            proportion=0.35,
            platform_height=0.10,
            stone_size=(0.20, 0.20),
            stone_size_easy=(0.56, 0.42),
            pit_depth=0.50,
            pit_depth_easy=0.10,
            pit_depth_choices=(0.10, 0.10, 0.25, 0.50, 0.50),
            lip_ext_easy=0.25,
            stone_xy_jitter=(0.015, 0.015),
            stone_height_jitter=0.008,
            random_mirror=True,
            num_bays=2,
        ),
        "random_stones": RandomSteppingStonesTerrainCfg(
            proportion=0.05,
            platform_height=0.10,
            stone_width_easy=0.56,
            stone_width_hard=0.22,
            gap_easy=0.04,
            gap_hard=0.22,
            pit_depth_easy=0.10,
            pit_depth=0.50,
            pit_depth_choices=(0.10, 0.25, 0.50),
            max_height_jitter=0.015,
        ),
    },
)


MGDP_STAGE2_BASE_GEN_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=15.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    curriculum=True,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.20),
        "stairs_climb_up": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.35,
            step_height_range=(0.06, 0.19),
            step_width=0.30,
            platform_width=2.0,
            border_width=1.6,
            holes=False,
        ),
        "stairs_walk_down": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.25,
            step_height_range=(0.06, 0.19),
            step_width=0.30,
            platform_width=2.0,
            border_width=1.6,
            holes=False,
        ),
        "discrete_boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.10,
            grid_width=0.45,
            grid_height_range=(0.02, 0.12),
            platform_width=2.0,
        ),
        "rough_slope": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.10,
            noise_range=(0.01, 0.05),
            noise_step=0.01,
            border_width=0.25,
        ),
    },
)


MGDP_STAGE2_STONE_ONLY_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=15.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    curriculum=True,
    use_cache=False,
    sub_terrains={
        "robocon_stones_2rows": RoboconStones2RowsTerrainCfg(
            proportion=0.85,
            platform_height=0.10,
            stone_size=(0.20, 0.20),
            stone_size_easy=(0.56, 0.42),
            pit_depth=0.50,
            pit_depth_easy=0.10,
            pit_depth_choices=(0.10, 0.10, 0.25, 0.50, 0.50),
            lip_ext_easy=0.25,
            stone_xy_jitter=(0.015, 0.015),
            stone_height_jitter=0.008,
            random_mirror=True,
            num_bays=2,
        ),
        "random_stones": RandomSteppingStonesTerrainCfg(
            proportion=0.15,
            platform_height=0.10,
            stone_width_easy=0.56,
            stone_width_hard=0.22,
            gap_easy=0.04,
            gap_hard=0.22,
            pit_depth_easy=0.10,
            pit_depth=0.50,
            pit_depth_choices=(0.10, 0.25, 0.50),
            max_height_jitter=0.015,
        ),
    },
)


MGDP_STAGE2_BLIND_ONLY_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=15.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    curriculum=True,
    use_cache=False,
    sub_terrains={
        "stairs_climb_up": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.70,
            step_height_range=(0.06, 0.19),
            step_width=0.30,
            platform_width=2.0,
            border_width=1.6,
            holes=False,
        ),
        "stairs_walk_down": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.06, 0.19),
            step_width=0.30,
            platform_width=2.0,
            border_width=1.6,
            holes=False,
        ),
        "discrete_boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.15,
            grid_width=0.45,
            grid_height_range=(0.02, 0.12),
            platform_width=2.0,
        ),
    },
)


# -----------------------------------------------------------------------------
# 6. Raised Platform Drop-Off (negative calibration samples for stone_gate)
# -----------------------------------------------------------------------------
def platform_dropoff_terrain(
    difficulty: float, cfg: PlatformDropoffTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    global _PLAT_DROPOFF_TILE_COUNTER
    _PLAT_DROPOFF_TILE_COUNTER += 1
    tile_seed = int(round(difficulty * 100000)) + 3031 + _PLAT_DROPOFF_TILE_COUNTER * 9973
    rng = np.random.default_rng(tile_seed)

    meshes: list[trimesh.Trimesh] = []
    size_x, size_y = cfg.size
    gt = cfg.ground_thickness
    meshes.append(
        trimesh.creation.box(
            extents=(size_x, size_y, gt),
            transform=trimesh.transformations.translation_matrix([0.5 * size_x, 0.5 * size_y, -0.5 * gt]),
        )
    )

    plat_w = float(rng.choice(cfg.plat_width_choices))
    plat_h = float(rng.choice(cfg.plat_height_choices))
    plat_len = float(rng.uniform(*cfg.plat_len_range))
    meshes.append(
        trimesh.creation.box(
            extents=(plat_len, plat_w, plat_h),
            transform=trimesh.transformations.translation_matrix([0.5 * plat_len, 0.5 * size_y, 0.5 * plat_h]),
        )
    )

    origin = np.array([max(0.5, plat_len - 1.50), 0.5 * size_y, plat_h], dtype=np.float64)
    return meshes, origin


@configclass
class PlatformDropoffTerrainCfg(terrain_gen.SubTerrainBaseCfg):
    function = platform_dropoff_terrain
    plat_width_choices: tuple[float, ...] = (0.80, 0.80, 1.20, 2.00)
    plat_height_choices: tuple[float, ...] = (0.08, 0.10, 0.10, 0.14, 0.18)
    plat_len_range: tuple[float, float] = (2.2, 2.8)
    ground_thickness: float = 0.20


MGDP_STAGE2_GATE_CALIB_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=15.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    curriculum=True,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.10),
        "stairs_climb_up": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.06, 0.19),
            step_width=0.30,
            platform_width=2.0,
            border_width=1.6,
            holes=False,
        ),
        "stairs_walk_down": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.06, 0.19),
            step_width=0.30,
            platform_width=2.0,
            border_width=1.6,
            holes=False,
        ),
        "discrete_boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.05,
            grid_width=0.45,
            grid_height_range=(0.02, 0.12),
            platform_width=2.0,
        ),
        "platform_dropoff": PlatformDropoffTerrainCfg(proportion=0.15),
        "platform_cliff_deep": PlatformDropoffTerrainCfg(
            proportion=0.10,
            plat_width_choices=(0.80,),
            plat_height_choices=(0.40, 0.50, 0.50),
            plat_len_range=(2.2, 2.8),
        ),
        "robocon_stones_2rows": RoboconStones2RowsTerrainCfg(
            proportion=0.25,
            platform_height=0.10,
            stone_size=(0.20, 0.20),
            stone_size_easy=(0.56, 0.42),
            pit_depth=0.50,
            pit_depth_easy=0.10,
            pit_depth_choices=(0.10, 0.10, 0.25, 0.50, 0.50),
            lip_ext_easy=0.25,
            stone_xy_jitter=(0.015, 0.015),
            stone_height_jitter=0.008,
            random_mirror=True,
            num_bays=2,
        ),
        "random_stones": RandomSteppingStonesTerrainCfg(
            proportion=0.05,
            platform_height=0.10,
            stone_width_easy=0.56,
            stone_width_hard=0.22,
            gap_easy=0.04,
            gap_hard=0.22,
            pit_depth_easy=0.10,
            pit_depth=0.50,
            pit_depth_choices=(0.10, 0.25, 0.50),
            max_height_jitter=0.015,
        ),
    },
)
