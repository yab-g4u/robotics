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
    Updated gripper environment for the redesigned physically stable gripper.
    Uses direct hinge joint control for symmetric finger closing.
    """

    def __init__(self, xml_path: Path | str = DEFAULT_XML) -> None:
        self.xml_path = Path(xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)

        # Get actuator and joint IDs for new design
        self.left_motor_id = self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, "left_motor")
        self.right_motor_id = self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, "right_motor")
        
        self.left_joint_id = self._id(mujoco.mjtObj.mjOBJ_JOINT, "left_hinge")
        self.right_joint_id = self._id(mujoco.mjtObj.mjOBJ_JOINT, "right_hinge")

        # Object IDs
        self.object_jid = self._id(mujoco.mjtObj.mjOBJ_JOINT, "object_free")
        self.object_gid = self._id(mujoco.mjtObj.mjOBJ_GEOM, "object_geom")
        self.object_bid = self._id(mujoco.mjtObj.mjOBJ_BODY, "object")
        self.object_qpos_adr = int(self.model.jnt_qposadr[self.object_jid])

        # Finger pad IDs for contact detection
        self.left_pad_gid = self._optional_id(mujoco.mjtObj.mjOBJ_GEOM, "left_pad")
        self.right_pad_gid = self._optional_id(mujoco.mjtObj.mjOBJ_GEOM, "right_pad")
        self.left_finger_gid = self._optional_id(mujoco.mjtObj.mjOBJ_GEOM, "left_finger_geom")
        self.right_finger_gid = self._optional_id(mujoco.mjtObj.mjOBJ_GEOM, "right_finger_geom")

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

    def reset(self, object_mass: float = 0.03, object_friction: float = 1.5, object_size: float = 0.006) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.model.body_mass[self.object_bid] = float(object_mass)
        self.model.geom_friction[self.object_gid, 0] = float(object_friction)
        sz = float(object_size)
        self.model.geom_size[self.object_gid, :3] = np.array([sz, sz, sz], dtype=float)

        # Position object between fingers
        mujoco.mj_forward(self.model, self.data)
        if self.left_pad_gid is not None and self.right_pad_gid is not None:
            left_pos = self.data.geom_xpos[self.left_pad_gid]
            right_pos = self.data.geom_xpos[self.right_pad_gid]
            spawn_x = float(0.5 * (left_pos[0] + right_pos[0]))
            spawn_y = float(0.5 * (left_pos[1] + right_pos[1]))
        else:
            spawn_x, spawn_y = 0.0, 0.035

        z_center = float(max(sz + 0.001, 0.020))
        self.data.qpos[self.object_qpos_adr : self.object_qpos_adr + 7] = np.array(
            [spawn_x, spawn_y, z_center, 1.0, 0.0, 0.0, 0.0],
            dtype=float,
        )
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _finger_feature(self) -> float:
        """Average absolute finger angle for monitoring"""
        left_angle = abs(self.data.qpos[self.model.jnt_qposadr[self.left_joint_id]])
        right_angle = abs(self.data.qpos[self.model.jnt_qposadr[self.right_joint_id]])
        return float(np.mean([left_angle, right_angle]))

    def close_gripper(self, motor_cmd: float, steps: int = 400) -> TrialResult:
        """
        Close gripper using symmetric hinge control.
        motor_cmd: -1 to 1 (negative = close, positive = open)
        """
        motor_cmd = float(np.clip(motor_cmd, -1.0, 1.0))
        
        # Convert command to target angles
        if motor_cmd < 0:  # Closing
            left_target = motor_cmd * 12.0  # Max -12 degrees
            right_target = -motor_cmd * 12.0  # Max +12 degrees
        else:  # Opening
            left_target = 0.0
            right_target = 0.0
        
        # Smooth control
        cmd_left = 0.0
        cmd_right = 0.0
        alpha = 0.08
        
        touching_streak = 0
        hold_cmd: float | None = None
        
        for _ in range(steps):
            if hold_cmd is None:
                cmd_left += alpha * (left_target - cmd_left)
                cmd_right += alpha * (right_target - cmd_right)
            else:
                cmd_left = hold_cmd
                cmd_right = -hold_cmd
                
            self.data.ctrl[self.left_motor_id] = cmd_left
            self.data.ctrl[self.right_motor_id] = cmd_right
            mujoco.mj_step(self.model, self.data)

            # Contact detection
            left_contacts = 0
            right_contacts = 0
            object_contacts = 0
            
            for i in range(self.data.ncon):
                contact = self.data.contact[i]
                if contact.geom1 == self.object_gid or contact.geom2 == self.object_gid:
                    object_contacts += 1
                    other_geom = int(contact.geom2 if contact.geom1 == self.object_gid else contact.geom1)
                    
                    # Check if contact is with left finger
                    if (self.left_pad_gid is not None and other_geom == self.left_pad_gid) or \
                       (self.left_finger_gid is not None and other_geom == self.left_finger_gid):
                        left_contacts += 1
                    
                    # Check if contact is with right finger
                    if (self.right_pad_gid is not None and other_geom == self.right_pad_gid) or \
                       (self.right_finger_gid is not None and other_geom == self.right_finger_gid):
                        right_contacts += 1

            # Hold when both fingers contact object
            if left_contacts > 0 and right_contacts > 0:
                touching_streak += 1
                if touching_streak >= 4 and hold_cmd is None:
                    hold_cmd = float(cmd_left)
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
        # Success criteria: lifted or pinched
        lifted = object_height > half + 0.002
        pinched = contact_count >= 2 and object_height >= half * 0.8
        success = int(lifted or pinched)

        return TrialResult(
            finger_position=finger_position,
            contact_count=contact_count,
            object_height=object_height,
            target_position=motor_cmd,
            success=success,
        )
