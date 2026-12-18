"""Isaac Lab collision geometry and the PROOF depth observation of each scene."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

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
    boxes: tuple[Box, ...]
    course_end: float
    geometry_seed: int
    segments: tuple[CourseSegment, ...]


def section_boxes(name: str, seed: int, fake_rise: float | None) -> tuple[Box, ...]:
    rng = np.random.default_rng(seed)
    if name == "grass":
        return grass_boxes(rng)
    collision = name in ("stairs", "steep_stairs", "grass_stairs")
    grassy = name in ("grass_stairs", "grass_fake_stairs")
    start = rng.uniform(0.95, 1.15)
    rise = rng.uniform(0.07, 0.075) if grassy else rng.uniform(0.13, 0.17)
    if fake_rise is not None:
        rise = fake_rise
    boxes = tuple(
        Box((start + 0.31 * index, 0, rise * level / 2), (0.31, 1.5, rise * level), collision)
        for index, level in enumerate((1, 2, 3, 2, 1))
    )
    if grassy:
        crest = rise * 3
        boxes += grass_boxes(rng, end=start + 1.55, heights=(crest + 0.02, crest + 0.05))
    return boxes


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
        local_boxes = section_boxes(name, geometry_seed, fake_rise)
        boxes = []
        for box in local_boxes:
            x, y, z = box.center
            length, width, height = box.size
            if name == "steep_stairs":
                height *= .23 / local_boxes[0].size[2]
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
    return Scene(tuple(box for section in sections for box in section.boxes),
                 course_end=sections[-1].end,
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

    def __init__(self, scene: Scene, camera: dict):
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
        self.max_ray_length = self.far * np.linalg.norm(self.rays, axis=1).max()
        self.frames = deque(maxlen=3)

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
        lower, upper = self.lower, self.upper
        bounds_distance = np.maximum(np.maximum(lower - position, position - upper), 0.)
        nearby = np.square(bounds_distance).sum(axis=1) <= self.max_ray_length ** 2
        lower, upper = lower[nearby], upper[nearby]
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
        crop = self.config["crop"]
        region = (slice(crop["top"], self.height - crop["bottom"]),
                  slice(crop["left"], self.width - crop["right"]))
        image = np.minimum(depth, self.far).reshape(self.height, self.width)[region]
        blur = self.config["gaussian_blur"]
        image = gaussian_filter(image, blur["sigma"], mode="mirror", radius=blur["kernel_size"] // 2)
        low, high = self.config["clip_range"]
        image = (np.clip(image, low, high) - low) / (high - low)
        self.frames.append(image.astype(np.float32))

    def history(self) -> np.ndarray:
        return np.stack((self.frames[0], self.frames[-1]))
