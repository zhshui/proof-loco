"""Measure loaded robot-to-stair contacts in Isaac Lab's MuJoCo Warp solver."""

import re

import numpy as np


MIN_IMPACT_FORCE_N = 15.
STRONG_IMPACT_FORCE_N = 100.


class StairContacts:
    def __init__(self, courses):
        from isaaclab_newton.physics.newton_manager import NewtonManager
        from newton import Contacts

        model = NewtonManager.get_model()
        self.solver = NewtonManager._solver
        self.buffer = Contacts(self.solver.get_max_contact_count(), 0, device=model.device,
                               requested_attributes=("force",))
        self.stair_id = np.full(model.shape_count, -1, dtype=int)
        self.shape_env = np.full(model.shape_count, -1, dtype=int)
        self.shape_link = np.full(model.shape_count, -1, dtype=int)
        self.link_names = []
        for shape, body in enumerate(model.shape_body.numpy()):
            terrain = re.search(r"/DaggerCourse_(\d+)/box_(\d+)(?:/|$)", model.shape_label[shape])
            if terrain:
                env, box = map(int, terrain.groups())
                if courses[env].boxes[box].collision:
                    self.stair_id[shape] = box
                    self.shape_env[shape] = env
            if body < 0:
                continue
            robot = re.search(r"/env_(\d+)/Robot/(.*)", model.body_label[body])
            if robot:
                env, path = robot.groups()
                name = path.rsplit("/", 1)[-1]
                if name not in self.link_names:
                    self.link_names.append(name)
                self.shape_link[shape] = self.link_names.index(name)
                self.shape_env[shape] = int(env)
        if not self.link_names or not (self.stair_id >= 0).any():
            raise RuntimeError("Could not map the robot links and solid stair shapes in Newton")
        self.is_foot = np.array([name.endswith("_foot") for name in self.link_names])
        if self.is_foot.sum() != 4:
            raise RuntimeError(f"Expected four foot collision links, got {self.link_names}")

    def impacts(self):
        self.solver.update_contacts(self.buffer)
        count = int(self.buffer.rigid_contact_count.numpy()[0])
        shape0 = self.buffer.rigid_contact_shape0.numpy()[:count]
        shape1 = self.buffer.rigid_contact_shape1.numpy()[:count]
        valid = (shape0 >= 0) & (shape1 >= 0)
        stair_first = self.stair_id[shape0] >= 0
        stair = np.where(stair_first, shape0, shape1)
        robot = np.where(stair_first, shape1, shape0)
        valid &= (self.stair_id[stair] >= 0) & (self.shape_link[robot] >= 0)
        if not valid.any():
            return []
        normal = self.buffer.rigid_contact_normal.numpy()[:count][valid]
        force = self.buffer.force.numpy()[:count, :3][valid]
        load = np.abs((normal * force).sum(axis=1))
        result = []
        for stair_shape, robot_shape, axis, load_n in zip(stair[valid], robot[valid], normal, load, strict=True):
            link = self.shape_link[robot_shape]
            if load_n < MIN_IMPACT_FORCE_N or (self.is_foot[link] and abs(axis[2]) >= .7):
                continue
            result.append((self.shape_env[robot_shape], self.stair_id[stair_shape],
                           self.link_names[link], float(load_n)))
        return result
