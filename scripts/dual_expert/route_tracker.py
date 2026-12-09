"""Generate body-frame velocity commands for a straight route."""

import numpy as np
from scipy.spatial.transform import Rotation


class StraightRouteTracker:
    """Track an XY line with a proportional cross-track velocity."""

    def __init__(self, speed, start=(0., 0.), end=(1., 0.), gain=.8, max_lateral=.35):
        self.start = np.asarray(start, dtype=np.float64)
        direction = np.asarray(end, dtype=np.float64) - self.start
        length = np.linalg.norm(direction)
        if length == 0:
            raise ValueError("The route start and end must differ")
        self.forward = direction / length
        self.left = np.array([-self.forward[1], self.forward[0]])
        self.speed = speed
        self.gain = gain
        self.max_lateral = max_lateral

    def command(self, position, quaternion_xyzw):
        cross_track = (position[:, :2] - self.start) @ self.left
        lateral = np.clip(-self.gain * cross_track, -self.max_lateral, self.max_lateral)
        world_velocity = self.speed * self.forward + lateral[:, None] * self.left
        body_forward = Rotation.from_quat(quaternion_xyzw).as_matrix()[:, :2, 0]
        body_forward /= np.linalg.norm(body_forward, axis=1, keepdims=True).clip(min=1e-6)
        cos_yaw, sin_yaw = body_forward.T
        vx, vy = world_velocity.T
        return np.column_stack((vx * cos_yaw + vy * sin_yaw, -vx * sin_yaw + vy * cos_yaw,
                                np.zeros_like(lateral))).astype(np.float32)
