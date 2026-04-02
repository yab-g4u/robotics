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
    Gripper from assets/gripper.xml: site-based equality + `servo_gear` motor.
    Finger motion uses three slide joints per finger (left_slide_*, right_slide_*).
    """

    def __init__(self, xml_path: Path | str = DEFAULT_XML) -> None:
        self.xml_path = Path(xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)

        self.servo_motor_id = self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, "servo_motor")

        # Slide joints are optional in newer linkage-only XML variants.
        self.left_slide_jids = [
            jid
            for jid in (
                self._optional_id(mujoco.mjtObj.mjOBJ_JOINT, "left_slide_x"),
                self._optional_id(mujoco.mjtObj.mjOBJ_JOINT, "left_slide_y"),
                self._optional_id(mujoco.mjtObj.mjOBJ_JOINT, "left_slide_z"),
            )
            if jid is not None
        ]
        self.right_slide_jids = [
            jid
            for jid in (
                self._optional_id(mujoco.mjtObj.mjOBJ_JOINT, "right_slide_x"),
                self._optional_id(mujoco.mjtObj.mjOBJ_JOINT, "right_slide_y"),
                self._optional_id(mujoco.mjtObj.mjOBJ_JOINT, "right_slide_z"),
            )
            if jid is not None
        ]

        self.object_jid = self._id(mujoco.mjtObj.mjOBJ_JOINT, "object_free")
        self.object_gid = self._id(mujoco.mjtObj.mjOBJ_GEOM, "object_geom")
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

    def reset(self, object_mass: float = 0.1, object_friction: float = 1.5, object_size: float = 0.005) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.model.body_mass[self.object_bid] = float(object_mass)
        self.model.geom_friction[self.object_gid, 0] = float(object_friction)
        sz = float(object_size)
        self.model.geom_size[self.object_gid, :3] = np.array([sz, sz, sz], dtype=float)

        # Matches assets/gripper.xml: cube in front along +Y, sitting on the floor
        z_center = float(max(sz + 0.0005, 0.005))
        self.data.qpos[self.object_qpos_adr : self.object_qpos_adr + 7] = np.array(
            [0.0, 0.078, z_center, 1.0, 0.0, 0.0, 0.0],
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
        `servo_motor` is a position actuator on `servo_gear` (hinge, radians).
        motor_cmd ∈ [-1, 1] maps linearly to the actuator's ctrl range (~±65°).
        """
        motor_cmd = float(np.clip(motor_cmd, -1.0, 1.0))
        target = float(1.18 * motor_cmd)
        cmd = 0.0
        alpha = 0.12
        for _ in range(steps):
            cmd += alpha * (target - cmd)
            self.data.ctrl[self.servo_motor_id] = cmd
            mujoco.mj_step(self.model, self.data)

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
