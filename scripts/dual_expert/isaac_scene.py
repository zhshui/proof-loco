"""Step the Go2 articulation and visual reliability scenes in Isaac Lab."""

from __future__ import annotations

import numpy as np
import torch

from scenes import Scene


def simulation_cfg(device: str, *, visuals: bool = False):
    from isaaclab.sim import SimulationCfg
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    return SimulationCfg(
        dt=0.005, render_interval=4, device=device, use_newton_actuators=False,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                integrator="implicitfast",
                use_mujoco_contacts=True,
            ),
            use_cuda_graph=False,
            load_visual_shapes=visuals,
        ),
    )


class IsaacGo2:
    """A shared 50 Hz position-target interface for the original Go2 actuator."""

    def __init__(self, cfg, courses: list[Scene], joint_names: list[str], *, env_spacing: float = 7.0,
                 measure_impacts: bool = False, spawn_perturbations=None, visuals_enabled: bool = False):
        from go2_rl_lab.assets.go2 import GO2_CFG
        from isaaclab import cloner, sim as sim_utils
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab_tasks.utils.hydra import resolve_presets

        self.sim = sim_utils.SimulationContext(cfg)
        scene_cfg = InteractiveSceneCfg(num_envs=len(courses), env_spacing=env_spacing)
        scene_cfg.robot = resolve_presets(
            GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"), selected=("newton_mjwarp",)
        )
        scene_cfg.robot.spawn.visuals_enabled = visuals_enabled
        scene_cfg.floor = AssetBaseCfg(
            prim_path="/World/DaggerGround", collision_group=-1,
            spawn=sim_utils.CuboidCfg(
                size=(100.0, 100.0, 0.10), collision_props=sim_utils.CollisionPropertiesCfg()
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
        )
        origins, _ = cloner.grid_transforms(len(courses), scene_cfg.env_spacing)
        for env, (course, offset) in enumerate(zip(courses, origins.tolist(), strict=True)):
            for i, box in enumerate(course.boxes):
                appearance = sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.5, 0.42, 0.3) if box.collision else (0.3, 0.55, 0.25)
                )
                asset = sim_utils.CuboidCfg(
                    size=box.size, visual_material=appearance,
                    collision_props=sim_utils.CollisionPropertiesCfg() if box.collision else None,
                )
                position = tuple(a + b for a, b in zip(offset, box.center, strict=True))
                setattr(scene_cfg, f"course_{env}_box_{i}", AssetBaseCfg(
                    prim_path=f"/World/DaggerCourse_{env}/box_{i}", spawn=asset, collision_group=-1,
                    init_state=AssetBaseCfg.InitialStateCfg(pos=position),
                ))
        self.scene = InteractiveScene(scene_cfg)
        self.robot = self.scene["robot"]
        self.origins = self.scene.env_origins
        self.device = self.origins.device
        self.spawn = [course.spawn for course in courses]
        self.spawn_perturbations = spawn_perturbations
        self.render_enabled = visuals_enabled
        if not np.allclose(origins, self.origins.cpu().numpy()):
            raise RuntimeError("Course origins differ from the Isaac Lab clone origins")
        self.sim.reset()
        self.joint_ids, found = self.robot.find_joints(joint_names, preserve_order=True)
        if found != joint_names:
            raise RuntimeError(f"Go2 joint order mismatch, requested {joint_names}, found {found}")
        self.foot_ids, feet = self.robot.find_bodies(".*_foot")
        if len(feet) != 4:
            raise RuntimeError(f"Expected four Go2 foot links, found {feet}")
        self.stair_contacts = None
        if measure_impacts:
            from stair_contacts import StairContacts

            self.stair_contacts = StairContacts(courses)
        self.reset()

    def reset(self) -> None:
        data = self.robot.data
        pose = data.default_root_pose.torch.clone()
        for index, spawn in enumerate(self.spawn):
            if spawn is not None:
                pose[index, :3] = pose.new_tensor(spawn)
        if self.spawn_perturbations is not None:
            from scipy.spatial.transform import Rotation

            offset, yaw = np.asarray(self.spawn_perturbations).T
            pose[:, 1] += pose.new_tensor(offset)
            rotation = Rotation.from_rotvec(np.column_stack((np.zeros_like(yaw), np.zeros_like(yaw), yaw)))
            default = Rotation.from_quat(pose[:, 3:7].cpu().numpy())
            pose[:, 3:7] = pose.new_tensor((rotation * default).as_quat())
        pose[:, :3] += self.origins
        self.robot.write_root_pose_to_sim_index(root_pose=pose)
        self.robot.write_root_velocity_to_sim_index(root_velocity=data.default_root_vel.torch.clone())
        self.robot.write_joint_state_to_sim_index(
            position=data.default_joint_pos.torch.clone(), velocity=data.default_joint_vel.torch.clone()
        )
        self.scene.reset()
        self.robot.actuators.target_command.set_position_index(value=data.default_joint_pos.torch.clone())
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.scene.update(0.0)

    def step(self, targets: np.ndarray, on_substep=None) -> None:
        target = torch.as_tensor(targets, device=self.device, dtype=torch.float32)
        self.robot.actuators.target_command.set_position_index(value=target, joint_ids=self.joint_ids)
        for _ in range(4):
            self.scene.write_data_to_sim()
            self.sim.step(render=self.render_enabled)
            self.scene.update(0.005)
            if on_substep is not None:
                on_substep()

    def state(self) -> dict[str, np.ndarray]:
        data = self.robot.data

        def numpy(value: torch.Tensor) -> np.ndarray:
            return value.detach().cpu().numpy().copy()

        return {
            "position": numpy(data.root_pos_w.torch - self.origins),
            "quaternion": numpy(data.root_quat_w.torch),
            "velocity": numpy(data.root_lin_vel_b.torch),
            "omega": numpy(data.root_ang_vel_b.torch),
            "gravity": numpy(data.projected_gravity_b.torch),
            "joints": numpy(data.joint_pos.torch[:, self.joint_ids]),
            "joint_velocity": numpy(data.joint_vel.torch[:, self.joint_ids]),
            "feet": numpy(data.body_pos_w.torch[:, self.foot_ids] - self.origins[:, None]),
        }
