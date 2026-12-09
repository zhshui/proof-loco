"""Isaac Lab collision geometry and the PROOF depth observation of each scene."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Box:
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    collision: bool


@dataclass(frozen=True)
class CourseSegment:
    name: str
    start: float
    end: float
    boxes: tuple[Box, ...]


@dataclass(frozen=True)
class Scene:
    name: str
    boxes: tuple[Box, ...] = ()
    degraded: bool = False
    physical_obstacle: bool = False
    corruption: str = "none"
    blind_feasible: bool = True
    course_end: float = 2.5
    geometry_seed: int = 0
    spawn: tuple[float, float, float] | None = None
    goal_surface_height: float | None = None
    goal_foot_height: float | None = None
    segments: tuple[CourseSegment, ...] = ()


TRAIN_SCENES = ("flat", "stairs", "fake_stairs", "grass", "occlusion")
EVAL_SCENES = (*TRAIN_SCENES, "noise", "grass_noise")
ROBOGAUGE_SCENES = ("stairs_10", "obstacle_10")
GRASS_STAIR_SCENES = ("grass_stairs", "grass_fake_stairs")
VIRTUAL_STAIR_SCENES = ("fake_stairs", "grass_fake_stairs")


def load_robogauge_scene(root: Path, name: str, seed: int) -> Scene:
    """Use the level-10 RoboGauge collision geometry for a forward traversal."""
    terrain = name.removesuffix("_10")
    path = root / "resources" / "terrains" / terrain / f"{name}.xml"
    world = ElementTree.parse(path).getroot().find("worldbody")
    if world is None:
        raise ValueError(f"Missing worldbody in {path}")
    boxes = []
    for geom in world.findall("geom[@type='box']"):
        if tuple(map(float, geom.get("quat", "1 0 0 0").split())) != (1.0, 0.0, 0.0, 0.0):
            raise ValueError(f"Expected axis-aligned terrain boxes in {path}")
        boxes.append(Box(
            tuple(map(float, geom.attrib["pos"].split())),
            tuple(2 * float(value) for value in geom.attrib["size"].split()), True,
        ))
    if not boxes:
        raise ValueError(f"No RoboGauge boxes found in {path}")
    if name == "stairs_10":
        # Level search starts on the lower stairs. Continue to its forward target.
        return Scene(name, tuple(boxes), physical_obstacle=True, course_end=4.5,
                     geometry_seed=seed, spawn=(1.15, 0.0, 1.50),
                     goal_surface_height=3.45, goal_foot_height=3.22)
    last_edge = max(box.center[0] + box.size[0] / 2 for box in boxes)
    return Scene(name, tuple(boxes), physical_obstacle=True, course_end=last_edge + 0.4,
                 geometry_seed=seed, spawn=(0.0, 0.0, 0.4))


def make_scene(name: str, seed: int, *, fake_step_height: float | None = None,
               mixed_virtual: str = "rock") -> Scene:
    if name == "mixed":
        return make_mixed_scene(seed, virtual_layout=mixed_virtual)
    if name in ("stairs", "fake_stairs", *GRASS_STAIR_SCENES):
        collision = name not in VIRTUAL_STAIR_SCENES
        grassy = name in GRASS_STAIR_SCENES
        # Paired real and fake courses share identical depth geometry.
        rng = np.random.default_rng(seed)
        start = rng.uniform(0.95, 1.15)
        rise = rng.uniform(0.07, 0.075) if grassy else rng.uniform(0.13, 0.17)
        if not collision and fake_step_height is not None:
            rise = fake_step_height
        boxes = tuple(
            Box((start + 0.31 * index, 0, rise * level / 2), (0.31, 1.5, rise * level), collision)
            for index, level in enumerate((1, 2, 3, 2, 1))
        )
        if grassy:
            crest = rise * 3
            boxes += grass_boxes(rng, end=start + 1.55, heights=(crest + 0.02, crest + 0.05))
        return Scene(name, boxes, not collision, collision, "none" if collision else "fake_stairs",
                     blind_feasible=not collision, course_end=start + 1.75, geometry_seed=seed)
    if name in ("grass", "grass_noise"):
        return Scene(name, grass_boxes(np.random.default_rng(seed)), degraded=True,
                     corruption=name, geometry_seed=seed)
    if name in ("flat", "occlusion", "noise"):
        return Scene(name, degraded=name != "flat", corruption="none" if name == "flat" else name,
                     geometry_seed=seed)
    raise ValueError(f"Unknown scene {name!r}")


def make_mixed_scene(seed: int, *, virtual_layout: str = "rock") -> Scene:
    """Shuffle four sections separated by randomized flat transitions."""
    if virtual_layout not in ("rock", "stairs"):
        raise ValueError(f"Unknown mixed virtual obstacle layout {virtual_layout!r}")
    rng = np.random.default_rng(seed)
    virtual = rng.choice(("fake_stairs", "grass_fake_stairs"))
    real = rng.choice(("stairs", "steep_stairs"))
    names = rng.permutation(("grass", "grass_stairs", virtual, real))
    sections = []
    start = 0.
    for name in names:
        geometry_seed = int(rng.integers(2**31))
        fake_rise = rng.uniform(.10, .28) if name == "fake_stairs" else None
        scene = make_scene("stairs" if name == "steep_stairs" else name, geometry_seed,
                           fake_step_height=fake_rise)
        boxes = []
        for box in scene.boxes:
            x, y, z = box.center
            length, width, height = box.size
            if name == "steep_stairs":
                height *= .23 / scene.boxes[0].size[2]
                z = height / 2
            boxes.append(Box((x + start, y, z), (length, 2.6 if box.collision else width, height),
                             box.collision))
        end = max(box.center[0] + box.size[0] / 2 for box in boxes) + .40
        if name == virtual and virtual_layout == "rock":
            rock_rng = np.random.default_rng([geometry_seed, 91])
            height = float(rock_rng.uniform(.10, .13))
            x = boxes[2].center[0]
            rock = Box((x, 0., height / 2), (.31, .55, height), False)
            # Preserve the section's length and the grass behind the virtual rock.
            boxes = [rock, *boxes[5:]]
        sections.append(CourseSegment(str(name), start, end, tuple(boxes)))
        start = end + rng.uniform(.25, .65)
    return Scene("mixed", tuple(box for section in sections for box in section.boxes),
                 physical_obstacle=True, blind_feasible=False, course_end=sections[-1].end,
                 geometry_seed=seed, segments=tuple(sections))


def grass_boxes(
    rng: np.random.Generator, *, end: float = 2.15, heights: tuple[float, float] = (0.08, 0.26),
) -> tuple[Box, ...]:
    return tuple(
        Box((x, y, height / 2), (0.023, 0.034, height), False)
        for x, y, height in zip(
            rng.uniform(0.75, end, 80), rng.uniform(-0.65, 0.65, 80),
            rng.uniform(*heights, 80), strict=True,
        )
    )


class DepthObservation:
    """Sample optical-axis depth from the ground and scene boxes at the PROOF camera pose."""

    def __init__(self, scene: Scene, camera: dict, seed: int):
        self.scene = scene
        self.rng = np.random.default_rng(seed)
        self.camera_position = np.array(camera["transform"]["position"])
        camera_rotation = Rotation.from_quat(camera["transform"]["quaternion"], scalar_first=True)
        intrinsics = camera["intrinsics"]
        width, height = intrinsics["width"], intrinsics["height"]
        yfov, xfov = np.deg2rad([intrinsics["fovy"], intrinsics["fovx"]]) / 2
        rows, cols = np.mgrid[:height, :width]
        directions = np.stack(
            ((2 * (cols + 0.5) / width - 1) * np.tan(xfov),
             (1 - 2 * (rows + 0.5) / height) * np.tan(yfov), -np.ones_like(cols)),
            axis=-1,
        )
        self.rays = camera_rotation.apply(directions.reshape(-1, 3))
        self.height, self.width = height, width
        self.config = camera["preprocessing"]
        self.near, self.far = intrinsics["near"], intrinsics["far"]
        bounds = [(np.array(box.center) - np.array(box.size) / 2,
                   np.array(box.center) + np.array(box.size) / 2) for box in scene.boxes]
        self.lower = np.array([bound[0] for bound in bounds])
        self.upper = np.array([bound[1] for bound in bounds])
        self.solid = np.array([box.collision for box in scene.boxes], dtype=bool)
        self.max_ray_length = self.far * np.linalg.norm(self.rays, axis=1).max()
        self.frames = deque(maxlen=3)
        self.degraded_frames = deque(maxlen=3)

    def capture(self, base_position: np.ndarray, base_quat_xyzw: np.ndarray) -> None:
        rotation = Rotation.from_quat(base_quat_xyzw)
        position = base_position + rotation.apply(self.camera_position)
        rays = rotation.apply(self.rays)
        axis = rays[:, 2]
        floor_depth = np.divide(
            -position[2], axis, out=np.full_like(axis, np.inf), where=axis < 0,
        )
        floor_depth = np.where(floor_depth >= self.near, floor_depth, np.inf)
        depth = floor_depth
        clean_depth = floor_depth
        lower, upper, solid = self.lower, self.upper, self.solid
        if self.scene.segments:
            bounds_distance = np.maximum(np.maximum(lower - position, position - upper), 0.)
            nearby = np.square(bounds_distance).sum(axis=1) <= self.max_ray_length ** 2
            lower, upper, solid = lower[nearby], upper[nearby], solid[nearby]
        if len(lower):
            parallel = np.abs(rays) < 1e-10
            safe_rays = np.where(parallel, 1, rays)[:, None, :]
            inside = (lower <= position) & (position <= upper)
            lower, upper = (lower - position) / safe_rays, (upper - position) / safe_rays
            entry = np.where(parallel[:, None], np.where(inside, -np.inf, np.inf),
                             np.minimum(lower, upper)).max(axis=2)
            exit_ = np.where(parallel[:, None], np.where(inside, np.inf, -np.inf),
                             np.maximum(lower, upper)).min(axis=2)
            visible = exit_ >= np.maximum(entry, self.near)
            hit = np.where(entry >= self.near, entry, exit_)
            box_depth = np.where(visible, hit, np.inf)
            depth = np.minimum(depth, box_depth.min(axis=1))
            if self.scene.segments and solid.any():
                clean_depth = np.minimum(floor_depth, box_depth[:, solid].min(axis=1))
        crop = self.config["crop"]
        region = (slice(crop["top"], self.height - crop["bottom"]),
                  slice(crop["left"], self.width - crop["right"]))
        image = np.minimum(depth, self.far).reshape(self.height, self.width)[region]
        blur = self.config["gaussian_blur"]
        image = gaussian_filter(image, blur["sigma"], mode="mirror", radius=blur["kernel_size"] // 2)
        low, high = self.config["clip_range"]
        image = (np.clip(image, low, high) - low) / (high - low)
        degraded = self.scene.corruption in ("occlusion", "noise", "grass_noise")
        if self.scene.corruption in ("fake_stairs", "grass") or self.scene.segments:
            reference = np.minimum(clean_depth, self.far).reshape(self.height, self.width)[region]
            observed = np.minimum(depth, self.far).reshape(self.height, self.width)[region]
            # Ignore isolated glancing hits that do not materially alter the depth image.
            degraded = np.count_nonzero(reference - observed > 0.08) >= 8
        if self.scene.corruption == "occlusion":
            image.fill(1.0)
        elif self.scene.corruption in ("noise", "grass_noise"):
            image = np.clip(image + self.rng.normal(0, 0.35, image.shape), 0, 1)
        self.frames.append(image.astype(np.float32))
        self.degraded_frames.append(degraded)

    def history(self) -> np.ndarray:
        return np.stack((self.frames[0], self.frames[-1]))

    def reliable(self) -> bool:
        return not (self.degraded_frames[0] or self.degraded_frames[-1])
