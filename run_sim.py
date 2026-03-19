from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional

import mujoco
import mujoco.viewer
import numpy as np

DEFAULT_XML_PATH = Path(__file__).resolve().parents[1] / "assets" / "gripper.xml"


class GripperSimulation:
    """MuJoCo simulation wrapper for adaptive two-finger grasp trials."""

    def __init__(self, xml_path: Path | str = DEFAULT_XML_PATH) -> None:
        self.xml_path = Path(xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)

        self.left_joint_id = self._require_id(mujoco.mjtObj.mjOBJ_JOINT, "left_slide")
        self.right_joint_id = self._require_id(mujoco.mjtObj.mjOBJ_JOINT, "right_slide")
        self.lift_joint_id = self._require_id(mujoco.mjtObj.mjOBJ_JOINT, "lift")
        self.object_joint_id = self._require_id(mujoco.mjtObj.mjOBJ_JOINT, "object_free")

        self.left_actuator_id = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "left_finger_act")
        self.right_actuator_id = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "right_finger_act")
        self.lift_actuator_id = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "lift_act")

        self.object_body_id = self._require_id(mujoco.mjtObj.mjOBJ_BODY, "object")
        self.object_geom_id = self._require_id(mujoco.mjtObj.mjOBJ_GEOM, "object_geom")

        self.object_qpos_adr = int(self.model.jnt_qposadr[self.object_joint_id])
        self.object_qvel_adr = int(self.model.jnt_dofadr[self.object_joint_id])

    def _require_id(self, obj_type: mujoco._enums.mjtObj, name: str) -> int:
        idx = mujoco.mj_name2id(self.model, obj_type, name)
        if idx == -1:
            raise ValueError(f"Could not find required MuJoCo object: {name}")
        return int(idx)

    def reset_trial(
        self,
        object_mass: float,
        object_height: float,
        object_friction: float,
        object_lateral_offset: float,
        object_half_size: float,
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)

        self.model.body_mass[self.object_body_id] = object_mass
        self.model.geom_friction[self.object_geom_id, 0] = object_friction
        self.model.geom_size[self.object_geom_id, :3] = np.array([object_half_size, object_half_size, object_half_size])

        stable_object_height = max(object_height, object_half_size + 0.001)

        self.data.qpos[self.object_qpos_adr : self.object_qpos_adr + 7] = np.array(
            [object_lateral_offset, 0.0, stable_object_height, 1.0, 0.0, 0.0, 0.0],
            dtype=float,
        )
        self.data.qvel[self.object_qvel_adr : self.object_qvel_adr + 6] = 0.0

        self.data.ctrl[self.left_actuator_id] = 0.0
        self.data.ctrl[self.right_actuator_id] = 0.0
        self.data.ctrl[self.lift_actuator_id] = 0.0

        mujoco.mj_forward(self.model, self.data)

    def _run_phase(
        self,
        finger_target: float,
        lift_target: float,
        steps: int,
        external_force_x: float = 0.0,
        viewer: Optional[mujoco.viewer.Handle] = None,
        realtime: bool = False,
    ) -> Dict[str, List[float]]:
        contacts: List[float] = []
        object_contacts: List[float] = []
        x_values: List[float] = []
        z_values: List[float] = []
        obj_speed: List[float] = []

        for _ in range(steps):
            self.data.ctrl[self.left_actuator_id] = finger_target
            self.data.ctrl[self.right_actuator_id] = finger_target
            self.data.ctrl[self.lift_actuator_id] = lift_target
            self.data.xfrc_applied[self.object_body_id, :] = 0.0
            self.data.xfrc_applied[self.object_body_id, 0] = external_force_x

            mujoco.mj_step(self.model, self.data)

            contacts.append(float(self.data.ncon))
            object_contact_count = 0
            for contact_idx in range(self.data.ncon):
                contact = self.data.contact[contact_idx]
                if contact.geom1 == self.object_geom_id or contact.geom2 == self.object_geom_id:
                    object_contact_count += 1
            object_contacts.append(float(object_contact_count))
            x_values.append(float(self.data.qpos[self.object_qpos_adr + 0]))
            z_values.append(float(self.data.qpos[self.object_qpos_adr + 2]))

            lin_vel = self.data.qvel[self.object_qvel_adr : self.object_qvel_adr + 3]
            obj_speed.append(float(np.linalg.norm(lin_vel)))

            if viewer is not None:
                viewer.sync()
                if realtime:
                    time.sleep(self.model.opt.timestep)

        self.data.xfrc_applied[self.object_body_id, :] = 0.0

        return {
            "contact_count": contacts,
            "object_contact_count": object_contacts,
            "object_x": x_values,
            "object_z": z_values,
            "object_speed": obj_speed,
        }

    def run_grasp_trial(
        self,
        finger_target: float,
        object_mass: float,
        object_height: float,
        object_friction: float,
        object_lateral_offset: float,
        object_half_size: float,
        perturb_force: float = 0.35,
        settle_steps: int = 90,
        close_steps: int = 160,
        perturb_steps: int = 140,
        recovery_steps: int = 100,
        viewer: Optional[mujoco.viewer.Handle] = None,
        realtime: bool = False,
    ) -> Dict[str, float]:
        self.reset_trial(
            object_mass=object_mass,
            object_height=object_height,
            object_friction=object_friction,
            object_lateral_offset=object_lateral_offset,
            object_half_size=object_half_size,
        )

        settle_metrics = self._run_phase(
            finger_target=0.0,
            lift_target=0.0,
            steps=settle_steps,
            viewer=viewer,
            realtime=realtime,
        )
        close_metrics = self._run_phase(
            finger_target=finger_target,
            lift_target=0.0,
            steps=close_steps,
            viewer=viewer,
            realtime=realtime,
        )
        perturb_metrics = self._run_phase(
            finger_target=finger_target,
            lift_target=0.0,
            steps=perturb_steps,
            external_force_x=perturb_force,
            viewer=viewer,
            realtime=realtime,
        )
        recovery_metrics = self._run_phase(
            finger_target=finger_target,
            lift_target=0.0,
            steps=recovery_steps,
            viewer=viewer,
            realtime=realtime,
        )

        all_contacts = (
            settle_metrics["contact_count"]
            + close_metrics["contact_count"]
            + perturb_metrics["contact_count"]
            + recovery_metrics["contact_count"]
        )
        object_contacts = (
            settle_metrics["object_contact_count"]
            + close_metrics["object_contact_count"]
            + perturb_metrics["object_contact_count"]
            + recovery_metrics["object_contact_count"]
        )
        all_x = settle_metrics["object_x"] + close_metrics["object_x"] + perturb_metrics["object_x"] + recovery_metrics["object_x"]
        all_z = settle_metrics["object_z"] + close_metrics["object_z"] + perturb_metrics["object_z"] + recovery_metrics["object_z"]
        all_speed = (
            settle_metrics["object_speed"]
            + close_metrics["object_speed"]
            + perturb_metrics["object_speed"]
            + recovery_metrics["object_speed"]
        )

        final_finger_pos = float(
            0.5
            * (
                self.data.qpos[self.model.jnt_qposadr[self.left_joint_id]]
                + self.data.qpos[self.model.jnt_qposadr[self.right_joint_id]]
            )
        )

        close_reference_x = float(np.mean(close_metrics["object_x"][-20:]))
        close_reference_z = float(np.mean(close_metrics["object_z"][-20:]))
        perturb_and_recovery_x = perturb_metrics["object_x"] + recovery_metrics["object_x"]

        max_slip = float(max(abs(x - close_reference_x) for x in perturb_and_recovery_x))
        final_slip = float(abs(perturb_and_recovery_x[-1] - close_reference_x))

        peak_z = max(all_z)
        final_z = all_z[-1]
        lift_delta = final_z - close_reference_z

        slip_threshold = object_half_size * 0.25 + 0.0025
        acceptable_slip = max_slip < slip_threshold and final_slip < slip_threshold * 0.8
        strong_contact = max(object_contacts) >= 2.0 and float(np.mean(close_metrics["object_contact_count"][-40:])) >= 1.2
        low_final_speed = all_speed[-1] < 0.30
        closure_engaged = final_finger_pos > object_half_size * 0.22

        success = int(acceptable_slip and strong_contact and low_final_speed and closure_engaged)

        return {
            "finger_target": finger_target,
            "finger_position_final": final_finger_pos,
            "object_mass": object_mass,
            "object_height": object_height,
            "object_half_size": object_half_size,
            "object_friction": object_friction,
            "disturbance_force": perturb_force,
            "object_lateral_offset": object_lateral_offset,
            "contact_count_mean": float(np.mean(object_contacts)),
            "contact_count_max": float(np.max(object_contacts)),
            "total_contact_count_mean": float(np.mean(all_contacts)),
            "object_speed_mean": float(np.mean(all_speed)),
            "object_speed_final": float(all_speed[-1]),
            "object_peak_height": float(peak_z),
            "object_reference_height": float(close_reference_z),
            "object_lift_delta": float(lift_delta),
            "object_slip_max": max_slip,
            "object_slip_final": final_slip,
            "success": success,
        }

    def run_viewer_trials(
        self,
        finger_targets: List[float],
        object_mass: float,
        object_height: float,
        object_half_size: float,
        object_friction: float,
        perturb_force: float,
        object_lateral_offset: float,
        pause_seconds: float = 0.5,
    ) -> None:
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            for target in finger_targets:
                if not viewer.is_running():
                    break

                metrics = self.run_grasp_trial(
                    finger_target=target,
                    object_mass=object_mass,
                    object_height=object_height,
                    object_half_size=object_half_size,
                    object_friction=object_friction,
                    perturb_force=perturb_force,
                    object_lateral_offset=object_lateral_offset,
                    viewer=viewer,
                    realtime=True,
                )
                print(
                    "trial",
                    {
                        "finger_target": round(metrics["finger_target"], 4),
                        "success": int(metrics["success"]),
                        "slip_max": round(metrics["object_slip_max"], 4),
                        "contact_count_mean": round(metrics["contact_count_mean"], 3),
                    },
                )
                time.sleep(pause_seconds)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MuJoCo two-finger gripper simulation.")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML_PATH, help="Path to MJCF XML file")
    parser.add_argument("--trials", type=int, default=4, help="Number of non-viewer trials to run")
    parser.add_argument("--finger-target", type=float, default=0.014, help="Finger position target")
    parser.add_argument("--object-mass", type=float, default=0.08, help="Object mass (kg)")
    parser.add_argument("--object-height", type=float, default=0.03, help="Object center height (m)")
    parser.add_argument("--object-half-size", type=float, default=0.01, help="Half-size of cubic object (m)")
    parser.add_argument("--object-friction", type=float, default=0.9, help="Object tangential friction")
    parser.add_argument("--perturb-force", type=float, default=0.35, help="Lateral disturbance force (N)")
    parser.add_argument("--object-offset", type=float, default=0.0, help="Object x-axis offset (m)")
    parser.add_argument("--viewer", action="store_true", help="Run real-time viewer demonstration")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sim = GripperSimulation(args.xml)

    if args.viewer:
        targets = list(np.linspace(0.004, 0.028, num=6))
        sim.run_viewer_trials(
            finger_targets=targets,
            object_mass=args.object_mass,
            object_height=args.object_height,
            object_half_size=args.object_half_size,
            object_friction=args.object_friction,
            perturb_force=args.perturb_force,
            object_lateral_offset=args.object_offset,
        )
        return

    rng = np.random.default_rng(7)
    for trial_idx in range(args.trials):
        target = float(np.clip(args.finger_target + rng.normal(0.0, 0.003), 0.0, 0.032))
        result = sim.run_grasp_trial(
            finger_target=target,
            object_mass=args.object_mass,
            object_height=args.object_height,
            object_half_size=args.object_half_size,
            object_friction=args.object_friction,
            perturb_force=args.perturb_force,
            object_lateral_offset=args.object_offset,
        )
        print(
            f"trial={trial_idx:03d} target={result['finger_target']:.4f} "
            f"success={result['success']} slip={result['object_slip_max']:.4f} "
            f"lift_delta={result['object_lift_delta']:.4f} contacts={result['contact_count_mean']:.2f}"
        )


if __name__ == "__main__":
    main()
