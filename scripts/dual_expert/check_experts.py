"""Run both frozen experts on the published Go2 scene with CPU MuJoCo.

Run with the Isaac Lab Python used for Go2 RL Lab, for example:
    python scripts/dual_expert/check_experts.py --go2-root ../go2_rl_lab
"""

from __future__ import annotations

import argparse
from collections import deque
import gzip
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
import torch

from experts import BlindExpert, PROOF_DEMO_REF, VisualExpert, demo_asset, demo_manifest, term_major


def load_model(manifest: dict, ref: str) -> mujoco.MjModel:
    assets = {"terrain.xml": demo_asset("src/model/terrain.xml", ref)}
    robot_xml = demo_asset("src/model/model.xml", ref)
    for mesh in manifest["robot"]["meshes"]:
        filename = mesh["file"]
        relative = f"assets/{filename}"
        if filename.endswith(".obj"):
            data = gzip.decompress(demo_asset(f"src/model/{relative}.gz", ref))
        else:
            data = demo_asset(f"src/model/{relative}", ref)
        assets[relative] = data
    robot = ET.fromstring(robot_xml)
    # Camera rays use a separate group for robot geometry. This does not affect contacts.
    for geom in robot.find(".//body[@name='base']").iter("geom"):
        geom.set("group", "5")
    return mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"), assets)


class DepthCamera:
    """Sample the published camera geometry and apply the demo's depth preprocessing."""

    def __init__(self, model: mujoco.MjModel, config: dict):
        self.camera = model.camera(config["name"]).id
        self.config = config["preprocessing"]
        intrinsics = config["intrinsics"]
        height, width = intrinsics["height"], intrinsics["width"]
        render_height = height * intrinsics["render_scale"]
        render_width = width * intrinsics["render_scale"]
        half_fovx, half_fovy = np.deg2rad([intrinsics["fovx"], intrinsics["fovy"]]) / 2
        focal = render_height / (2 * np.tan(half_fovy))
        rows, cols = np.mgrid[:render_height, :render_width]
        self.rays = np.stack(
            ((cols + 0.5 - render_width / 2) / focal,
             -(rows + 0.5 - render_height / 2) / focal, -np.ones_like(rows)),
            axis=-1,
        )
        self.ray_norm = np.linalg.norm(self.rays, axis=-1)
        self.rays /= self.ray_norm[..., None]
        rows, cols = np.mgrid[:height, :width]
        self.remap = np.stack(
            (render_height / 2 + (rows + 0.5 - height / 2) * focal * 2 * np.tan(half_fovy) / height - 0.5,
             render_width / 2 + (cols + 0.5 - width / 2) * focal * 2 * np.tan(half_fovx) / width - 0.5)
        )
        self.far = intrinsics["far"]
        self.near = intrinsics["near"]
        self.geom_ids = np.empty(self.ray_norm.size, dtype=np.int32)
        self.distances = np.empty(self.ray_norm.size)
        self.geometry_groups = np.array([1, 1, 1, 1, 1, 0], dtype=np.uint8)
        self.ground = model.geom("ground").id

    def capture(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        position = data.cam_xpos[self.camera]
        rotation = data.cam_xmat[self.camera].reshape(3, 3)
        directions = self.rays @ rotation.T
        mujoco.mj_multiRay(
            model, data, position, directions.reshape(-1), self.geometry_groups,
            True, -1, self.geom_ids, self.distances, None, self.distances.size,
            self.far * self.ray_norm.max(),
        )
        # mj_multiRay can cull the infinite terrain plane via its finite AABB.
        axis = directions[..., 2]
        plane = np.divide(
            data.geom_xpos[self.ground, 2] - position[2], axis,
            out=np.full_like(axis, np.inf), where=axis < 0,
        )
        distance = self.distances.reshape(self.ray_norm.shape)
        distance = np.minimum(np.where(distance >= 0, distance, np.inf), plane) / self.ray_norm
        raw = np.where((distance < self.near) | (distance > self.far), self.far, distance)
        image = map_coordinates(raw, self.remap, order=1, mode="nearest")
        crop = self.config["crop"]
        image = image[crop["top"]:image.shape[0] - crop["bottom"],
                      crop["left"]:image.shape[1] - crop["right"]]
        blur = self.config["gaussian_blur"]
        image = gaussian_filter(image, blur["sigma"], mode="mirror", radius=blur["kernel_size"] // 2)
        low, high = self.config["clip_range"]
        return ((np.clip(image, low, high) - low) / (high - low)).astype(np.float32)


def run_episode(go2, manifest, ref, blind, visual, controller, spawn, duration, speed):
    from deploy.deploy_mujoco.utils.mujoco import clip_torque_speed, get_gravity_orientation, pd_control

    model = load_model(manifest, ref)
    data = mujoco.MjData(model)
    robot = manifest["robot"]
    joints = robot["actionJointNames"]
    blind_order = np.array([joints.index(name) for name in go2["policy_joint_names"]])
    visual_order = np.argsort(blind_order)
    qpos = np.array([model.joint(name).qposadr.item() for name in joints])
    qvel = np.array([model.joint(name).dofadr.item() for name in joints])
    if model.nu != 12 or list(model.actuator_trnid[:, 0]) != [model.joint(n).id for n in joints]:
        raise ValueError("Demo driver expects twelve actuators in the published action order")
    visual_default = np.array(robot["defaultQpos"])
    blind_default = np.array(go2["default_angles"])
    visual_scale = np.array(robot["actionScale"])
    blind_scale = go2["action_scale"]
    kp = np.array(go2["kps"])[visual_order]
    kd = np.array(go2["kds"])[visual_order]
    if controller == "blind":
        # Use the original explicit PD and torque-speed curve on the shared robot.
        model.actuator_gainprm[:, 0] = 1
        model.actuator_biasprm[:] = 0
        model.actuator_ctrllimited[:] = False
        model.opt.timestep = go2["simulation_dt"]
    rate = 50
    substeps = round(1 / (rate * model.opt.timestep))
    assert np.isclose(substeps * model.opt.timestep, 1 / rate)
    camera = DepthCamera(model, manifest["camera"])
    # demo/config.js publishes a 20 Hz camera and depth history stride of two.
    camera_interval = round(1 / (20 * model.opt.timestep))
    assert np.isclose(camera_interval * model.opt.timestep, 1 / 20)
    gyro = model.sensor("imu_gyro")
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.qpos[:3] = spawn
    mujoco.mj_forward(model, data)
    first_depth = camera.capture(model, data)
    depth_frames = deque([first_depth] * 3, maxlen=3)
    visual_history = np.zeros((10, 45), dtype=np.float32)
    blind_history = np.zeros_like(visual_history)
    command = np.array([speed, 0, 0], dtype=np.float32)
    visual_prev = np.zeros(12)
    blind_prev = np.zeros(12)
    action_difference = []
    ranges = {"blind": [np.inf, -np.inf], "visual": [np.inf, -np.inf]}
    q_targets = {"blind": [], "visual": []}
    minimum_height = float(data.qpos[2])
    max_tilt = 0.0
    visual.reset()
    physics_step = 0
    for step in range(round(duration * rate)):
        gravity = get_gravity_orientation(data.qpos[3:7])
        omega = data.sensordata[gyro.adr[0]:gyro.adr[0] + gyro.dim[0]]
        pos, vel = data.qpos[qpos], data.qvel[qvel]
        visual_frame = np.concatenate(
            (omega, gravity, command, pos - visual_default, vel, np.clip(visual_prev, -10, 10))
        )
        blind_frame = np.concatenate(
            (omega * go2["ang_vel_scale"], gravity, command * go2["command_scale"],
             (pos[blind_order] - blind_default) * go2["dof_pos_scale"],
             vel[blind_order] * go2["dof_vel_scale"], blind_prev)
        ).astype(np.float32)
        if step == 0:
            visual_history[:] = visual_frame
        else:
            visual_history[:-1] = visual_history[1:]
            visual_history[-1] = visual_frame
        blind_history[:-1] = blind_history[1:]
        blind_history[-1] = blind_frame
        raw_visual = visual.action(np.stack((depth_frames[0], depth_frames[-1])), visual_history)
        raw_blind = blind.action(
            torch.from_numpy(term_major(blind_history))[None], torch.from_numpy(blind_frame)[None]
        )[0].numpy()
        for name, action in (("visual", raw_visual), ("blind", raw_blind)):
            if action.shape != (12,) or not np.isfinite(action).all():
                raise ValueError(f"{name} emitted invalid actions at step {step}: {action}")
            ranges[name][0] = min(ranges[name][0], float(action.min()))
            ranges[name][1] = max(ranges[name][1], float(action.max()))
        visual_target = np.clip(visual_default + raw_visual * visual_scale, -10, 10)
        raw_blind = np.clip(raw_blind, -go2["action_clip"], go2["action_clip"])
        blind_target = (blind_default + raw_blind * blind_scale)[visual_order]
        action_difference.append(np.linalg.norm(visual_target - blind_target))
        q_targets["blind"].append(blind_target)
        q_targets["visual"].append(visual_target)
        target = blind_target if controller == "blind" else visual_target
        visual_prev = raw_visual if controller == "visual" else (target - visual_default) / visual_scale
        blind_prev = raw_blind if controller == "blind" else (target[blind_order] - blind_default) / blind_scale
        for _ in range(substeps):
            if controller == "blind":
                effort = pd_control(target, data.qpos[qpos], kp, data.qvel[qvel], kd)
                data.ctrl[:] = clip_torque_speed(effort, data.qvel[qvel], go2["motor"])
            else:
                data.ctrl[:] = target
            mujoco.mj_step(model, data)
            physics_step += 1
            if physics_step % camera_interval == 0:
                mujoco.mj_forward(model, data)
                depth_frames.append(camera.capture(model, data))
        minimum_height = min(minimum_height, float(data.qpos[2]))
        max_tilt = max(max_tilt, float(np.degrees(np.arccos(np.clip(-gravity[2], -1, 1)))))
        if data.qpos[2] < 0.16 or max_tilt > 70:
            break
    return {
        "controller": controller, "start_xyz_m": list(spawn), "end_xyz_m": data.qpos[:3].tolist(),
        "policy_hz": rate, "physics_hz": round(1 / model.opt.timestep),
        "command_mps": speed, "seconds": round(float(data.time), 4),
        "completed": len(action_difference) == round(duration * rate) and minimum_height >= 0.16 and max_tilt <= 70,
        "minimum_base_height_m": minimum_height, "max_base_tilt_deg": max_tilt,
        "raw_action_range": ranges, "position_target_range_rad": {
            name: [float(np.min(targets)), float(np.max(targets))] for name, targets in q_targets.items()
        },
        "first_target_rad": {name: targets[0].tolist() for name, targets in q_targets.items()},
        "mean_target_l2_difference_rad": float(np.mean(action_difference)),
        "initial_depth_range": [float(first_depth.min()), float(first_depth.max())],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go2-root", type=Path, required=True)
    parser.add_argument("--blind-checkpoint", type=Path)
    parser.add_argument("--export-blind", type=Path)
    parser.add_argument("--ref", default=PROOF_DEMO_REF)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--speed", type=float, default=0.6)
    parser.add_argument("--scene", choices=("flat", "stairs"), default="flat")
    args = parser.parse_args()
    if args.duration < 0.02 or not -0.5 <= args.speed <= 1.0:
        parser.error("Duration must be at least 0.02 s and speed must be within the demo's range")
    root = args.go2_root.resolve()
    sys.path[:0] = [str(root / "source" / name) for name in ("rsl_rl", "go2_rl_lab")]
    sys.path.insert(0, str(root))
    from deploy.deploy_mujoco.utils.mujoco import load_config

    torch.set_num_threads(1)
    checkpoint = args.blind_checkpoint or root / "model_82500.pt"
    go2 = load_config(root / "deploy/deploy_mujoco/config.yaml")
    blind = BlindExpert(checkpoint)
    if args.export_blind is not None:
        blind.export_torchscript(args.export_blind)
    visual = VisualExpert(args.ref)
    manifest = demo_manifest(args.ref)
    spawn = (-6.0, -6.0, 0.4) if args.scene == "flat" else (0.0, 3.0, 0.4)
    results = [
        run_episode(go2, manifest, args.ref, blind, visual, controller, spawn, args.duration, args.speed)
        for controller in ("blind", "visual")
    ]
    print(json.dumps({
        "simulator": "MuJoCo CPU", "scene": args.scene, "demo_ref": args.ref,
        "blind_checkpoint": str(checkpoint), "joint_order": manifest["robot"]["actionJointNames"],
        "episodes": results,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
