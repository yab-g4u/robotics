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

        self.left_joint_id = self._require_id(mujoco.mjtObj.mjOBJ_JOINT, "left_finger_hinge")
        self.right_joint_id = self._require_id(mujoco.mjtObj.mjOBJ_JOINT, "right_finger_hinge")
        self.left_pivot_joint_id = self._require_id(mujoco.mjtObj.mjOBJ_JOINT, "left_pivot_joint")
        self.right_pivot_joint_id = self._require_id(mujoco.mjtObj.mjOBJ_JOINT, "right_pivot_joint")
        self.lift_joint_id = self._optional_id(mujoco.mjtObj.mjOBJ_JOINT, "lift")
        self.object_joint_id = self._require_id(mujoco.mjtObj.mjOBJ_JOINT, "object_free")

        self.left_pivot_actuator_id = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "left_pivot_act")
        self.right_pivot_actuator_id = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "right_pivot_act")
        self.left_actuator_id = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "left_finger_act")
        self.right_actuator_id = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "right_finger_act")
        self.lift_actuator_id = self._optional_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "lift_act")
        self.servo_actuator_id = self._optional_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "servo_drive")

        self.object_body_id = self._require_id(mujoco.mjtObj.mjOBJ_BODY, "object")
        self.left_pivot_body_id = self._require_id(mujoco.mjtObj.mjOBJ_BODY, "left_pivot_body")
        self.right_pivot_body_id = self._require_id(mujoco.mjtObj.mjOBJ_BODY, "right_pivot_body")
        self.left_finger_body_id = self._require_id(mujoco.mjtObj.mjOBJ_BODY, "left_finger")
        self.right_finger_body_id = self._require_id(mujoco.mjtObj.mjOBJ_BODY, "right_finger")
        self.object_geom_id = self._require_id(mujoco.mjtObj.mjOBJ_GEOM, "object_geom")
        self.left_pad_geom_id = self._require_id(mujoco.mjtObj.mjOBJ_GEOM, "left_contact_pad")
        self.right_pad_geom_id = self._require_id(mujoco.mjtObj.mjOBJ_GEOM, "right_contact_pad")

        geom_body = self.model.geom_bodyid
        self.pivot_geom_ids = set(
            np.where(np.isin(geom_body, [self.left_pivot_body_id, self.right_pivot_body_id]))[0].tolist()
        )
        self.finger_geom_ids = set(
            np.where(np.isin(geom_body, [self.left_finger_body_id, self.right_finger_body_id]))[0].tolist()
        )

        self.object_qpos_adr = int(self.model.jnt_qposadr[self.object_joint_id])
        self.object_qvel_adr = int(self.model.jnt_dofadr[self.object_joint_id])

    def _require_id(self, obj_type: mujoco._enums.mjtObj, name: str) -> int:
        idx = mujoco.mj_name2id(self.model, obj_type, name)
        if idx == -1:
            raise ValueError(f"Could not find required MuJoCo object: {name}")
        return int(idx)

    def _optional_id(self, obj_type: mujoco._enums.mjtObj, name: str) -> Optional[int]:
        idx = mujoco.mj_name2id(self.model, obj_type, name)
        if idx == -1:
            return None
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

        # Compute spawn center from the actual finger-pad midpoint so the box starts centered between both arms.
        mujoco.mj_forward(self.model, self.data)
        left_pad_pos = self.data.geom_xpos[self.left_pad_geom_id].copy()
        right_pad_pos = self.data.geom_xpos[self.right_pad_geom_id].copy()
        jaw_center = 0.5 * (left_pad_pos + right_pad_pos)

        pad_centerline_y = float(0.5 * (left_pad_pos[1] + right_pad_pos[1]))
        spawn_x = float(jaw_center[0] + object_lateral_offset)
        spawn_y = pad_centerline_y
        # Keep the object in the grasp workspace and prevent high drop-induced bounce.
        max_grasp_height = float(jaw_center[2] - 0.006)
        requested_height = max(object_height, object_half_size + 0.001)
        stable_object_height = min(requested_height, max_grasp_height)

        self.data.qpos[self.object_qpos_adr : self.object_qpos_adr + 7] = np.array(
            [spawn_x, spawn_y, stable_object_height, 1.0, 0.0, 0.0, 0.0],
            dtype=float,
        )
        self.data.qvel[self.object_qvel_adr : self.object_qvel_adr + 6] = 0.0

        self.data.ctrl[self.left_actuator_id] = 0.0
        self.data.ctrl[self.right_actuator_id] = 0.0
        self.data.ctrl[self.left_pivot_actuator_id] = 0.0
        self.data.ctrl[self.right_pivot_actuator_id] = 0.0
        if self.lift_actuator_id is not None:
            self.data.ctrl[self.lift_actuator_id] = 0.0

        mujoco.mj_forward(self.model, self.data)

    def _run_phase(
        self,
        finger_target: float,
        pivot_target: float,
        lift_target: float,
        steps: int,
        external_force_x: float = 0.0,
        viewer: Optional[mujoco.viewer.Handle] = None,
        realtime: bool = False,
    ) -> Dict[str, List[float]]:
        contacts: List[float] = []
        object_contacts: List[float] = []
        pivot_object_contacts: List[float] = []
        finger_object_contacts: List[float] = []
        pad_object_contacts: List[float] = []
        object_contact_force: List[float] = []
        pivot_object_force: List[float] = []
        finger_object_force: List[float] = []
        pad_object_force: List[float] = []
        x_values: List[float] = []
        z_values: List[float] = []
        obj_speed: List[float] = []
        left_pivot_values: List[float] = []
        right_pivot_values: List[float] = []

        left_pivot_cmd = float(self.data.ctrl[self.left_pivot_actuator_id])
        right_pivot_cmd = float(self.data.ctrl[self.right_pivot_actuator_id])
        left_cmd = float(self.data.ctrl[self.left_actuator_id])
        right_cmd = float(self.data.ctrl[self.right_actuator_id])

        for _ in range(steps):
            # Pivot target is the lead command. Finger closure follows achieved pivot motion.
            left_pivot_cmd += 0.11 * (pivot_target - left_pivot_cmd)
            right_pivot_cmd += 0.11 * (pivot_target - right_pivot_cmd)
            self.data.ctrl[self.left_pivot_actuator_id] = left_pivot_cmd
            self.data.ctrl[self.right_pivot_actuator_id] = right_pivot_cmd

            left_pivot_pos = float(self.data.qpos[self.model.jnt_qposadr[self.left_pivot_joint_id]])
            right_pivot_pos = float(self.data.qpos[self.model.jnt_qposadr[self.right_pivot_joint_id]])
            pivot_progress = np.clip(
                0.5 * (abs(left_pivot_pos) + abs(right_pivot_pos)) / (abs(pivot_target) + 1e-6),
                0.0,
                1.0,
            )
            follower_target = float(finger_target * (0.30 + 0.70 * pivot_progress))

            left_cmd += 0.06 * (finger_target - left_cmd)
            right_cmd += 0.06 * (finger_target - right_cmd)
            close_cmd = min(left_cmd, right_cmd, follower_target)
            self.data.ctrl[self.left_actuator_id] = -close_cmd
            self.data.ctrl[self.right_actuator_id] = close_cmd
            if self.lift_actuator_id is not None:
                self.data.ctrl[self.lift_actuator_id] = lift_target
            self.data.xfrc_applied[self.object_body_id, :] = 0.0
            self.data.xfrc_applied[self.object_body_id, 0] = external_force_x

            mujoco.mj_step(self.model, self.data)

            contacts.append(float(self.data.ncon))
            object_contact_count = 0
            pivot_object_count = 0
            finger_object_count = 0
            pad_object_count = 0
            object_force_total = 0.0
            pivot_force_total = 0.0
            finger_force_total = 0.0
            pad_force_total = 0.0
            for contact_idx in range(self.data.ncon):
                contact = self.data.contact[contact_idx]
                if contact.geom1 == self.object_geom_id or contact.geom2 == self.object_geom_id:
                    object_contact_count += 1
                    other_geom = int(contact.geom2 if contact.geom1 == self.object_geom_id else contact.geom1)

                    contact_force = np.zeros(6, dtype=float)
                    mujoco.mj_contactForce(self.model, self.data, contact_idx, contact_force)
                    normal_force = abs(float(contact_force[0]))
                    object_force_total += normal_force

                    if other_geom in self.pivot_geom_ids:
                        pivot_object_count += 1
                        pivot_force_total += normal_force
                    if other_geom in self.finger_geom_ids:
                        finger_object_count += 1
                        finger_force_total += normal_force
                    if other_geom in (self.left_pad_geom_id, self.right_pad_geom_id):
                        pad_object_count += 1
                        pad_force_total += normal_force

            object_contacts.append(float(object_contact_count))
            pivot_object_contacts.append(float(pivot_object_count))
            finger_object_contacts.append(float(finger_object_count))
            pad_object_contacts.append(float(pad_object_count))
            object_contact_force.append(float(object_force_total))
            pivot_object_force.append(float(pivot_force_total))
            finger_object_force.append(float(finger_force_total))
            pad_object_force.append(float(pad_force_total))
            x_values.append(float(self.data.qpos[self.object_qpos_adr + 0]))
            z_values.append(float(self.data.qpos[self.object_qpos_adr + 2]))
            left_pivot_values.append(float(self.data.qpos[self.model.jnt_qposadr[self.left_pivot_joint_id]]))
            right_pivot_values.append(float(self.data.qpos[self.model.jnt_qposadr[self.right_pivot_joint_id]]))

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
            "pivot_object_contact_count": pivot_object_contacts,
            "finger_object_contact_count": finger_object_contacts,
            "pad_object_contact_count": pad_object_contacts,
            "object_contact_force": object_contact_force,
            "pivot_object_force": pivot_object_force,
            "finger_object_force": finger_object_force,
            "pad_object_force": pad_object_force,
            "object_x": x_values,
            "object_z": z_values,
            "object_speed": obj_speed,
            "left_pivot_qpos": left_pivot_values,
            "right_pivot_qpos": right_pivot_values,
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
            finger_target=max(0.02, finger_target * 0.35),
            pivot_target=max(0.06, finger_target * 0.90),
            lift_target=0.0,
            steps=settle_steps,
            viewer=viewer,
            realtime=realtime,
        )
        close_metrics = self._run_phase(
            finger_target=finger_target,
            pivot_target=max(0.08, finger_target * 1.25),
            lift_target=0.0,
            steps=close_steps,
            viewer=viewer,
            realtime=realtime,
        )
        perturb_metrics = self._run_phase(
            finger_target=finger_target,
            pivot_target=max(0.08, finger_target * 1.25),
            lift_target=0.0,
            steps=perturb_steps,
            external_force_x=perturb_force,
            viewer=viewer,
            realtime=realtime,
        )
        recovery_metrics = self._run_phase(
            finger_target=finger_target,
            pivot_target=max(0.08, finger_target * 1.25),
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
        pivot_object_contacts = (
            settle_metrics["pivot_object_contact_count"]
            + close_metrics["pivot_object_contact_count"]
            + perturb_metrics["pivot_object_contact_count"]
            + recovery_metrics["pivot_object_contact_count"]
        )
        finger_object_contacts = (
            settle_metrics["finger_object_contact_count"]
            + close_metrics["finger_object_contact_count"]
            + perturb_metrics["finger_object_contact_count"]
            + recovery_metrics["finger_object_contact_count"]
        )
        pad_object_contacts = (
            settle_metrics["pad_object_contact_count"]
            + close_metrics["pad_object_contact_count"]
            + perturb_metrics["pad_object_contact_count"]
            + recovery_metrics["pad_object_contact_count"]
        )
        object_force_trace = (
            settle_metrics["object_contact_force"]
            + close_metrics["object_contact_force"]
            + perturb_metrics["object_contact_force"]
            + recovery_metrics["object_contact_force"]
        )
        pivot_force_trace = (
            settle_metrics["pivot_object_force"]
            + close_metrics["pivot_object_force"]
            + perturb_metrics["pivot_object_force"]
            + recovery_metrics["pivot_object_force"]
        )
        finger_force_trace = (
            settle_metrics["finger_object_force"]
            + close_metrics["finger_object_force"]
            + perturb_metrics["finger_object_force"]
            + recovery_metrics["finger_object_force"]
        )
        pad_force_trace = (
            settle_metrics["pad_object_force"]
            + close_metrics["pad_object_force"]
            + perturb_metrics["pad_object_force"]
            + recovery_metrics["pad_object_force"]
        )
        all_x = settle_metrics["object_x"] + close_metrics["object_x"] + perturb_metrics["object_x"] + recovery_metrics["object_x"]
        all_z = settle_metrics["object_z"] + close_metrics["object_z"] + perturb_metrics["object_z"] + recovery_metrics["object_z"]
        all_speed = (
            settle_metrics["object_speed"]
            + close_metrics["object_speed"]
            + perturb_metrics["object_speed"]
            + recovery_metrics["object_speed"]
        )
        all_left_pivot = (
            settle_metrics["left_pivot_qpos"]
            + close_metrics["left_pivot_qpos"]
            + perturb_metrics["left_pivot_qpos"]
            + recovery_metrics["left_pivot_qpos"]
        )
        all_right_pivot = (
            settle_metrics["right_pivot_qpos"]
            + close_metrics["right_pivot_qpos"]
            + perturb_metrics["right_pivot_qpos"]
            + recovery_metrics["right_pivot_qpos"]
        )

        left_hinge = float(self.data.qpos[self.model.jnt_qposadr[self.left_joint_id]])
        right_hinge = float(self.data.qpos[self.model.jnt_qposadr[self.right_joint_id]])
        final_finger_pos = float(0.5 * (abs(left_hinge) + abs(right_hinge)))

        close_reference_x = float(np.mean(close_metrics["object_x"][-20:]))
        close_reference_z = float(np.mean(close_metrics["object_z"][-20:]))
        perturb_and_recovery_x = perturb_metrics["object_x"] + recovery_metrics["object_x"]

        max_slip = float(max(abs(x - close_reference_x) for x in perturb_and_recovery_x))
        final_slip = float(abs(perturb_and_recovery_x[-1] - close_reference_x))

        peak_z = max(all_z)
        final_z = all_z[-1]
        lift_delta = final_z - close_reference_z

        slip_threshold = object_half_size * 0.35 + 0.004
        acceptable_slip = max_slip < slip_threshold and final_slip < slip_threshold
        strong_contact = max(object_contacts) >= 2.0 and float(np.mean(close_metrics["object_contact_count"][-40:])) >= 1.4
        strong_finger_contact = float(np.mean(close_metrics["finger_object_contact_count"][-40:])) >= 0.8
        strong_pad_contact = float(np.mean(close_metrics["pad_object_contact_count"][-40:])) >= 0.35
        low_pivot_holding_ratio = float(np.mean(close_metrics["pivot_object_force"][-40:])) < 0.04
        pivot_motion_engaged = (
            float(max(abs(v) for v in all_left_pivot)) > 0.05 and float(max(abs(v) for v in all_right_pivot)) > 0.05
        )
        low_final_speed = all_speed[-1] < 0.30
        closure_engaged = final_finger_pos > 0.10

        success = int(
            acceptable_slip
            and strong_contact
            and strong_finger_contact
            and strong_pad_contact
            and low_pivot_holding_ratio
            and pivot_motion_engaged
            and low_final_speed
            and closure_engaged
        )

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
            "finger_object_contact_count_mean": float(np.mean(finger_object_contacts)),
            "pad_object_contact_count_mean": float(np.mean(pad_object_contacts)),
            "pivot_object_contact_count_mean": float(np.mean(pivot_object_contacts)),
            "total_contact_count_mean": float(np.mean(all_contacts)),
            "object_contact_force_mean": float(np.mean(object_force_trace)),
            "object_contact_force_max": float(np.max(object_force_trace)),
            "finger_object_force_mean": float(np.mean(finger_force_trace)),
            "pad_object_force_mean": float(np.mean(pad_force_trace)),
            "pivot_object_force_mean": float(np.mean(pivot_force_trace)),
            "pivot_holding_ratio": float(np.mean(pivot_force_trace) / (np.mean(finger_force_trace) + 1e-6)),
            "pivot_motion_peak": float(
                max(
                    max(abs(v) for v in all_left_pivot),
                    max(abs(v) for v in all_right_pivot),
                )
            ),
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

    def run_showcase(
        self,
        duration_seconds: float = 30.0,
        object_mass: float = 0.08,
        object_height: float = 0.021,
        object_half_size: float = 0.01,
        object_friction: float = 0.9,
        object_lateral_offset: float = 0.0,
        debug: bool = False,
    ) -> None:
        """Run a single smooth grasp/lift demo without reset loops."""
        self.reset_trial(
            object_mass=object_mass,
            object_height=object_height,
            object_friction=object_friction,
            object_lateral_offset=object_lateral_offset,
            object_half_size=object_half_size,
        )

        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            viewer.cam.azimuth = 0
            viewer.cam.elevation = -16
            viewer.cam.distance = 0.21
            viewer.cam.lookat[:] = np.array([-0.05, 0.0, 0.03], dtype=float)

            start_time = time.time()
            sequence_seconds = 7.5
            debug_last_print = -1.0
            while viewer.is_running() and (time.time() - start_time) < duration_seconds:
                elapsed = time.time() - start_time
                phase = min(elapsed, sequence_seconds)

                # One-shot phase timeline:
                # 0.0-1.0: settle open
                # 1.0-3.0: close fingers smoothly
                # 3.0-5.4: hold grasp
                # 5.4-7.5: release and settle
                if phase < 1.0:
                    finger_target = 0.0
                    pivot_target = 0.0
                    lift_target = 0.0
                elif phase < 3.0:
                    alpha = (phase - 1.0) / 2.0
                    finger_target = float(alpha * 0.24)
                    pivot_target = float(alpha * 0.30)
                    lift_target = 0.0
                elif phase < 5.4:
                    finger_target = 0.24
                    pivot_target = 0.30
                    lift_target = 0.0
                else:
                    alpha = min((phase - 5.4) / 2.1, 1.0)
                    finger_target = float(0.24 * (1.0 - alpha))
                    pivot_target = float(0.30 * (1.0 - alpha))
                    lift_target = 0.0

                self.data.ctrl[self.left_pivot_actuator_id] = pivot_target
                self.data.ctrl[self.right_pivot_actuator_id] = pivot_target

                left_pivot_pos = float(self.data.qpos[self.model.jnt_qposadr[self.left_pivot_joint_id]])
                right_pivot_pos = float(self.data.qpos[self.model.jnt_qposadr[self.right_pivot_joint_id]])
                pivot_progress = np.clip(
                    0.5 * (abs(left_pivot_pos) + abs(right_pivot_pos)) / (abs(pivot_target) + 1e-6),
                    0.0,
                    1.0,
                )
                follower_target = float(finger_target * (0.30 + 0.70 * pivot_progress))

                self.data.ctrl[self.left_actuator_id] = -follower_target
                self.data.ctrl[self.right_actuator_id] = follower_target
                if self.lift_actuator_id is not None:
                    self.data.ctrl[self.lift_actuator_id] = lift_target
                if self.servo_actuator_id is not None:
                    self.data.ctrl[self.servo_actuator_id] = 0.0

                self.data.xfrc_applied[self.object_body_id, :] = 0.0

                mujoco.mj_step(self.model, self.data)

                if debug and (elapsed - debug_last_print) >= 0.25:
                    debug_last_print = elapsed
                    left_pos = float(self.data.qpos[self.model.jnt_qposadr[self.left_joint_id]])
                    right_pos = float(self.data.qpos[self.model.jnt_qposadr[self.right_joint_id]])
                    obj_pos = self.data.qpos[self.object_qpos_adr : self.object_qpos_adr + 3]
                    print(
                        "showcase",
                        {
                            "phase": round(float(phase), 2),
                            "finger_target": round(float(finger_target), 4),
                            "pivot_target": round(float(pivot_target), 4),
                            "pivot_progress": round(float(pivot_progress), 4),
                            "left_qpos": round(left_pos, 4),
                            "right_qpos": round(right_pos, 4),
                            "contacts": int(self.data.ncon),
                            "obj_xyz": [round(float(v), 4) for v in obj_pos],
                        },
                    )

                viewer.sync()
                time.sleep(self.model.opt.timestep)

            self.data.xfrc_applied[self.object_body_id, :] = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MuJoCo two-finger gripper simulation.")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML_PATH, help="Path to MJCF XML file")
    parser.add_argument("--trials", type=int, default=4, help="Number of non-viewer trials to run")
    parser.add_argument("--finger-target", type=float, default=0.24, help="Finger hinge target (runtime units)")
    parser.add_argument("--object-mass", type=float, default=0.08, help="Object mass (kg)")
    parser.add_argument("--object-height", type=float, default=0.03, help="Object center height (m)")
    parser.add_argument("--object-half-size", type=float, default=0.01, help="Half-size of cubic object (m)")
    parser.add_argument("--object-friction", type=float, default=0.9, help="Object tangential friction")
    parser.add_argument("--perturb-force", type=float, default=0.35, help="Lateral disturbance force (N)")
    parser.add_argument("--object-offset", type=float, default=0.0, help="Object x-axis offset (m)")
    parser.add_argument("--viewer", action="store_true", help="Run viewer trial demo mode")
    parser.add_argument("--headless", action="store_true", help="Run numeric trial output mode")
    parser.add_argument("--debug", action="store_true", help="Print live grasp debug data in viewer/showcase")
    parser.add_argument("--duration", type=float, default=30.0, help="Showcase run duration in seconds")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sim = GripperSimulation(args.xml)

    if not args.headless and not args.viewer:
        sim.run_showcase(
            duration_seconds=args.duration,
            object_mass=args.object_mass,
            object_height=args.object_height,
            object_half_size=args.object_half_size,
            object_friction=args.object_friction,
            object_lateral_offset=args.object_offset,
            debug=args.debug,
        )
        return

    if args.viewer:
        targets = list(np.linspace(0.08, 0.30, num=6))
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
        target = float(np.clip(args.finger_target + rng.normal(0.0, 0.03), 0.0, 0.40))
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
