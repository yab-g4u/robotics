from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XML = PROJECT_ROOT / "assets" / "gripper.xml"


@dataclass
class TrialResult:
    finger_position: float
    contact_count: int
    object_height: float
    target_position: float
    success: int


class GripperEnv:
    """
    Gripper from assets/gripper.xml driven by `servo_gear` position control.
    Preferred finger motion is single-DOF slides (`left_slide`, `right_slide`).
    """

    def __init__(self, xml_path: Path | str = DEFAULT_XML) -> None:
        self.xml_path = Path(xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)

        self.servo_motor_id = self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, "servo_motor")

        self.left_slide_jids = [
            jid
            for jid in (
                self._optional_id(mujoco.mjtObj.mjOBJ_JOINT, "left_slide"),
                self._optional_id(mujoco.mjtObj.mjOBJ_JOINT, "left_slide_x"),
                self._optional_id(mujoco.mjtObj.mjOBJ_JOINT, "left_slide_y"),
                self._optional_id(mujoco.mjtObj.mjOBJ_JOINT, "left_slide_z"),
            )
            if jid is not None
        ]
        self.right_slide_jids = [
            jid
            for jid in (
                self._optional_id(mujoco.mjtObj.mjOBJ_JOINT, "right_slide"),
                self._optional_id(mujoco.mjtObj.mjOBJ_JOINT, "right_slide_x"),
                self._optional_id(mujoco.mjtObj.mjOBJ_JOINT, "right_slide_y"),
                self._optional_id(mujoco.mjtObj.mjOBJ_JOINT, "right_slide_z"),
            )
            if jid is not None
        ]

        self.object_jid = self._id(mujoco.mjtObj.mjOBJ_JOINT, "object_free")
        self.object_gid = self._id(mujoco.mjtObj.mjOBJ_GEOM, "object_geom")
        self.left_pad_gid = self._optional_id(mujoco.mjtObj.mjOBJ_GEOM, "left_pad")
        self.right_pad_gid = self._optional_id(mujoco.mjtObj.mjOBJ_GEOM, "right_pad")
        self.left_core_gid = self._optional_id(mujoco.mjtObj.mjOBJ_GEOM, "left_finger_core")
        self.right_core_gid = self._optional_id(mujoco.mjtObj.mjOBJ_GEOM, "right_finger_core")
        self.left_finger_bid = self._optional_id(mujoco.mjtObj.mjOBJ_BODY, "left_gripper_body")
        self.right_finger_bid = self._optional_id(mujoco.mjtObj.mjOBJ_BODY, "right_gripper_body")
        self.object_bid = self._id(mujoco.mjtObj.mjOBJ_BODY, "object")
        self.object_qpos_adr = int(self.model.jnt_qposadr[self.object_jid])

    def _id(self, obj_type: mujoco.mjtObj, name: str) -> int:
        idx = mujoco.mj_name2id(self.model, obj_type, name)
        if idx == -1:
            raise ValueError(f"Missing object in XML: {name}")
        return int(idx)

    def _optional_id(self, obj_type: mujoco.mjtObj, name: str) -> int | None:
        idx = mujoco.mj_name2id(self.model, obj_type, name)
        if idx == -1:
            return None
        return int(idx)

    def reset(self, object_mass: float = 0.16, object_friction: float = 1.25, object_size: float = 0.005) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.model.body_mass[self.object_bid] = float(object_mass)
        self.model.geom_friction[self.object_gid, 0] = float(object_friction)
        sz = float(object_size)
        self.model.geom_size[self.object_gid, :3] = np.array([sz, sz, sz], dtype=float)

        # Spawn at the current jaw midpoint to avoid side-impact ejection during closure.
        mujoco.mj_forward(self.model, self.data)
        if self.left_pad_gid is not None and self.right_pad_gid is not None:
            left_pos = self.data.geom_xpos[self.left_pad_gid]
            right_pos = self.data.geom_xpos[self.right_pad_gid]
            spawn_x = float(0.5 * (left_pos[0] + right_pos[0]))
            spawn_y = float(0.5 * (left_pos[1] + right_pos[1]))
        else:
            spawn_x, spawn_y = 0.0, 0.055

        z_center = float(max(sz + 0.0005, 0.005))
        self.data.qpos[self.object_qpos_adr : self.object_qpos_adr + 7] = np.array(
            [spawn_x, spawn_y, z_center, 1.0, 0.0, 0.0, 0.0],
            dtype=float,
        )
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _finger_feature(self) -> float:
        vals: list[float] = []
        for jid in self.left_slide_jids + self.right_slide_jids:
            adr = int(self.model.jnt_qposadr[jid])
            vals.append(float(abs(self.data.qpos[adr])))
        return float(np.mean(vals)) if vals else 0.0

    def close_gripper(self, motor_cmd: float, steps: int = 800) -> TrialResult:
        """
        `servo_motor` is a position actuator on `servo_gear`.
        motor_cmd ∈ [-1, 1] maps linearly to the actuator ctrl range.
        """
        motor_cmd = float(np.clip(motor_cmd, -1.0, 1.0))
        ctrl_lo = float(self.model.actuator_ctrlrange[self.servo_motor_id, 0])
        ctrl_hi = float(self.model.actuator_ctrlrange[self.servo_motor_id, 1])
        ctrl_mid = 0.5 * (ctrl_lo + ctrl_hi)
        ctrl_amp = 0.5 * (ctrl_hi - ctrl_lo)
        target = float(ctrl_mid + ctrl_amp * motor_cmd)
        cmd = 0.0
        alpha = 0.12
        touching_streak = 0
        hold_cmd: float | None = None
        for _ in range(steps):
            if hold_cmd is None:
                cmd += alpha * (target - cmd)
            else:
                cmd = hold_cmd
            self.data.ctrl[self.servo_motor_id] = cmd
            mujoco.mj_step(self.model, self.data)

            left_side_contacts = 0
            right_side_contacts = 0
            object_contacts = 0
            for i in range(self.data.ncon):
                contact = self.data.contact[i]
                if contact.geom1 == self.object_gid or contact.geom2 == self.object_gid:
                    object_contacts += 1
                    other_geom = int(contact.geom2 if contact.geom1 == self.object_gid else contact.geom1)
                    other_body = int(self.model.geom_bodyid[other_geom])
                    if (
                        (self.left_pad_gid is not None and other_geom == self.left_pad_gid)
                        or (self.left_core_gid is not None and other_geom == self.left_core_gid)
                        or (self.left_finger_bid is not None and other_body == self.left_finger_bid)
                    ):
                        left_side_contacts += 1
                    if (
                        (self.right_pad_gid is not None and other_geom == self.right_pad_gid)
                        or (self.right_core_gid is not None and other_geom == self.right_core_gid)
                        or (self.right_finger_bid is not None and other_body == self.right_finger_bid)
                    ):
                        right_side_contacts += 1

            # Hold only once both pads have made sustained contact with the box.
            if left_side_contacts > 0 and right_side_contacts > 0:
                touching_streak += 1
                if touching_streak >= 4 and hold_cmd is None:
                    hold_cmd = float(cmd)
            else:
                touching_streak = 0

        finger_position = self._finger_feature()
        object_height = float(self.data.qpos[self.object_qpos_adr + 2])
        contact_count = int(
            sum(
                1
                for i in range(self.data.ncon)
                if (self.data.contact[i].geom1 == self.object_gid or self.data.contact[i].geom2 == self.object_gid)
            )
        )
        half = float(self.model.geom_size[self.object_gid, 2])
        # Stable grasp: pinch contacts on sides, even if the cube is not “lifted”
        lifted = object_height > half + 0.003
        pinched = contact_count >= 2 and object_height >= half * 0.65
        success = int(lifted or pinched)

        return TrialResult(
            finger_position=finger_position,
            contact_count=contact_count,
            object_height=object_height,
            target_position=motor_cmd,
            success=success,
        )
