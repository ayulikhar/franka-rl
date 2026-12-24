"""Gymnasium environment for a Franka Panda pushing a red cube onto a green target pad.

Scene:  panda_pick_place_scene.xml (loaded from the same directory as this file).
Task:   with the gripper closed, drive the arm in the XY plane so the left
        finger nudges the red cube onto the green ``target_pad``.

"""

from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces


# ---------------------------------------------------------------------------
# Constants tuned for the panda_pick_place_scene.xml layout
# ---------------------------------------------------------------------------
SCENE_XML = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "xml", "panda_pick_place_scene.xml")

# Table top is at world z = 0 in this scene.
TABLE_Z = 0.0
# Height above the table the closed fingers are servoed to while pushing.
PUSH_HEIGHT = 0.025
# Cube rest z (half-size 0.02 above table).
CUBE_REST_Z = 0.02
# Maximum lift above rest before we declare the cube "lifted" (failure).
MAX_CUBE_LIFT = 0.04

# v2: the cube must stay on the pad this many consecutive steps to succeed.
HOLD_STEPS = 10

# Control point between the closed fingertips, in the hand body frame.
TCP_OFFSET = np.array([0.0, 0.0, 0.1034])
# Hand orientation held by IK: pointing straight down (w, x, y, z).
HAND_DOWN_QUAT = np.array([0.0, 1.0, 0.0, 0.0])

# Workspace box in world XY for cube + target sampling and IK clipping.
WORKSPACE_X = (0.40, 0.60)
WORKSPACE_Y = (-0.15, 0.15)
CLIP_X = (0.30, 0.70)
CLIP_Y = (-0.25, 0.25)

# How far behind the cube (along cube->target) the fingers start at reset.
APPROACH_OFFSET = 0.07

# Seed joint configuration for IK: a reasonable "push ready" pose.
# joint1..7 — arm slightly forward and down, elbow up.
PUSH_HOME_Q = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 1.9, 0.785],
                       dtype=np.float64)


class PandaPushEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        xml_path: str = SCENE_XML,
        max_episode_steps: int = 200,
        action_scale: float = 0.01,
        success_radius: float = 0.03,
        push_height: float = PUSH_HEIGHT,
        substeps: int = 10,
        seed: Optional[int] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.max_episode_steps = int(max_episode_steps)
        self.action_scale = float(action_scale)
        self.success_radius = float(success_radius)
        self.push_height = float(push_height)
        self.substeps = int(substeps)
        self.render_mode = render_mode
        self._viewer = None

        # ---- resolve MJCF names -------------------------------------------------
        self.arm_joint_ids = [self._joint_id(f"joint{i}") for i in range(1, 8)]
        self.arm_qpos_adr = [self.model.jnt_qposadr[j] for j in self.arm_joint_ids]
        self.arm_qvel_adr = [self.model.jnt_dofadr[j] for j in self.arm_joint_ids]
        self.arm_act_ids = [self._actuator_id(f"actuator{i}") for i in range(1, 8)]
        self.gripper_act_id = self._actuator_id("actuator8")

        self.hand_body_id = self._body_id("hand")
        self.left_finger_id = self._body_id("left_finger")
        self.cube_body_id = self._body_id("cube")
        self.cube_qpos_adr = self._free_joint_qpos_adr(self.cube_body_id)
        self.cube_qvel_adr = self._free_joint_qvel_adr(self.cube_body_id)

        # Extras: park them off-table if present.
        self._extra_cubes = []
        for name in ("cube2", "cube3"):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                self._extra_cubes.append((
                    bid,
                    self._free_joint_qpos_adr(bid),
                    self._free_joint_qvel_adr(bid),
                ))

        # target_pad is the green disc. body_pos is written directly.
        self.target_body_id = self._body_id("target_pad")

        # ---- spaces ----------------------------------------------------------
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32,
        )
        # obs = ee_xyz(3) cube_xyz(3) target_xy(2) (cube-target)_xy(2)
        #       (ee-cube)_xy(2) arm_qpos(7) cube_vel_xy(2) ee_vel_xy(2) hold(1) = 24
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(24,), dtype=np.float32,
        )

        # ---- rng ---------------------------------------------------------
        self._np_random, _ = gym.utils.seeding.np_random(seed)

        self._step_count = 0
        self._prev_cube_target_dist = 0.0
        self._approach_xy = np.zeros(2, dtype=np.float64)
        self._hold = self._best_hold = 0
        self._prev_ee_xy = np.zeros(2)
        self._prev_cube_xy = np.zeros(2)

    # ------------------------------------------------------------------
    # Small MJCF lookup helpers
    # ------------------------------------------------------------------
    def _joint_id(self, name: str) -> int:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"joint '{name}' not found in scene")
        return jid

    def _actuator_id(self, name: str) -> int:
        aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if aid < 0:
            raise ValueError(f"actuator '{name}' not found in scene")
        return aid

    def _body_id(self, name: str) -> int:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise ValueError(f"body '{name}' not found in scene")
        return bid

    def _free_joint_qpos_adr(self, body_id: int) -> int:
        # First joint on a free-jointed body is the freejoint (7 qpos, 6 qvel).
        jnt_adr = self.model.body_jntadr[body_id]
        if jnt_adr < 0:
            raise ValueError(f"body {body_id} has no joint (expected free joint)")
        return int(self.model.jnt_qposadr[jnt_adr])

    def _free_joint_qvel_adr(self, body_id: int) -> int:
        jnt_adr = self.model.body_jntadr[body_id]
        return int(self.model.jnt_dofadr[jnt_adr])

    # ------------------------------------------------------------------
    # Damped least-squares IK: fingertip position + hand pointing down
    # ------------------------------------------------------------------
    def _tcp_pos(self) -> np.ndarray:
        R = self.data.xmat[self.hand_body_id].reshape(3, 3)
        return self.data.xpos[self.hand_body_id] + R @ TCP_OFFSET

    def _ik_arm_to_xyz(self, target_xyz: np.ndarray,
                       seed_q: Optional[np.ndarray] = None,
                       iters: int = 80,
                       damping: float = 0.08,
                       tol: float = 1e-3) -> np.ndarray:
        """Solve for arm qpos that puts the TCP at target_xyz, hand down.

        Returns the joint configuration. self.data is restored afterwards,
        so solving never teleports the simulated arm.
        """
        saved_q = self.data.qpos.copy()
        if seed_q is not None:
            self.data.qpos[self.arm_qpos_adr] = seed_q

        jac_pos = np.zeros((3, self.model.nv))
        jac_rot = np.zeros((3, self.model.nv))
        conj, q_err, rot_err = np.zeros(4), np.zeros(4), np.zeros(3)
        lo, hi = self.model.jnt_range[self.arm_joint_ids].T

        for _ in range(iters):
            mujoco.mj_forward(self.model, self.data)
            tcp = self._tcp_pos()
            pos_err = target_xyz - tcp
            mujoco.mju_negQuat(conj, self.data.xquat[self.hand_body_id])
            mujoco.mju_mulQuat(q_err, HAND_DOWN_QUAT, conj)
            mujoco.mju_quat2Vel(rot_err, q_err, 1.0)
            if np.linalg.norm(pos_err) < tol and np.linalg.norm(rot_err) < 0.01:
                break
            mujoco.mj_jac(self.model, self.data, jac_pos, jac_rot,
                          tcp, self.hand_body_id)
            J = np.vstack([jac_pos, jac_rot])[:, self.arm_qvel_adr]  # 6 x 7
            err = np.concatenate([pos_err, rot_err])
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), err)
            self.data.qpos[self.arm_qpos_adr] = np.clip(
                self.data.qpos[self.arm_qpos_adr] + dq, lo, hi)

        solved = self.data.qpos[self.arm_qpos_adr].copy()
        self.data.qpos[:] = saved_q
        mujoco.mj_forward(self.model, self.data)
        return solved

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def _get_obs(self) -> np.ndarray:
        ee = self._tcp_pos()
        cube = self.data.xpos[self.cube_body_id]
        target = self.model.body_pos[self.target_body_id]
        cube_to_target = target[:2] - cube[:2]
        ee_to_cube = cube[:2] - ee[:2]
        arm_q = np.array([self.data.qpos[adr] for adr in self.arm_qpos_adr])
        obs = np.concatenate([
            ee.astype(np.float32),
            cube.astype(np.float32),
            target[:2].astype(np.float32),
            cube_to_target.astype(np.float32),
            ee_to_cube.astype(np.float32),
            arm_q.astype(np.float32),
            # movement since the last step, in units of the largest action
            (cube[:2] - self._prev_cube_xy) / self.action_scale,
            (ee[:2] - self._prev_ee_xy) / self.action_scale,
            [self._hold / HOLD_STEPS],
        ])
        return obs.astype(np.float32)

    def _get_info(self) -> dict:
        ee = self._tcp_pos()
        cube = self.data.xpos[self.cube_body_id]
        target = self.model.body_pos[self.target_body_id]
        cube_target = float(np.linalg.norm(cube[:2] - target[:2]))
        ee_cube = float(np.linalg.norm(ee[:2] - cube[:2]))
        cube_lift = float(cube[2] - CUBE_REST_Z)
        return {
            "cube_target_dist": cube_target,
            "ee_cube_dist": ee_cube,
            "cube_lift": cube_lift,
            "is_success": self._hold >= HOLD_STEPS,
            "cube_fell": bool(cube[2] < TABLE_Z - 0.05),
            "cube_lifted": bool(cube_lift > MAX_CUBE_LIFT),
        }

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None,
              options: Optional[dict] = None):
        if seed is not None:
            self._np_random, _ = gym.utils.seeding.np_random(seed)

        mujoco.mj_resetData(self.model, self.data)

        # Park extra cubes far below the table.
        for _bid, qadr, vadr in self._extra_cubes:
            self.data.qpos[qadr + 0] = 0.0
            self.data.qpos[qadr + 1] = 0.0
            self.data.qpos[qadr + 2] = -1.0
            # Quaternion = identity.
            self.data.qpos[qadr + 3] = 1.0
            self.data.qpos[qadr + 4] = 0.0
            self.data.qpos[qadr + 5] = 0.0
            self.data.qpos[qadr + 6] = 0.0
            self.data.qvel[vadr:vadr + 6] = 0.0

        rng = self._np_random

        # Sample cube xy.
        cube_xy = np.array([
            rng.uniform(*WORKSPACE_X),
            rng.uniform(*WORKSPACE_Y),
        ])

        # Sample target xy, keep at least 0.10 m from the cube.
        target_xy = None
        for _ in range(30):
            cand = np.array([
                rng.uniform(*WORKSPACE_X),
                rng.uniform(*WORKSPACE_Y),
            ])
            if np.linalg.norm(cand - cube_xy) >= 0.10:
                target_xy = cand
                break
        if target_xy is None:
            target_xy = cube_xy + np.array([0.12, 0.0])

        # Place cube on the table.
        self.data.qpos[self.cube_qpos_adr + 0] = cube_xy[0]
        self.data.qpos[self.cube_qpos_adr + 1] = cube_xy[1]
        self.data.qpos[self.cube_qpos_adr + 2] = CUBE_REST_Z + 0.005
        self.data.qpos[self.cube_qpos_adr + 3] = 1.0
        self.data.qpos[self.cube_qpos_adr + 4] = 0.0
        self.data.qpos[self.cube_qpos_adr + 5] = 0.0
        self.data.qpos[self.cube_qpos_adr + 6] = 0.0
        self.data.qvel[self.cube_qvel_adr:self.cube_qvel_adr + 6] = 0.0

        # Move the green target pad by writing body_pos directly.
        self.model.body_pos[self.target_body_id, 0] = target_xy[0]
        self.model.body_pos[self.target_body_id, 1] = target_xy[1]
        self.model.body_pos[self.target_body_id, 2] = 0.001

        # Compute approach point: APPROACH_OFFSET behind cube along cube->target.
        direction = target_xy - cube_xy
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            direction = np.array([1.0, 0.0])
        else:
            direction = direction / norm
        approach_xy = cube_xy - APPROACH_OFFSET * direction
        approach_xy[0] = np.clip(approach_xy[0], *CLIP_X)
        approach_xy[1] = np.clip(approach_xy[1], *CLIP_Y)
        self._approach_xy = approach_xy.copy()

        # Seed arm with PUSH_HOME_Q, then IK the left finger to the approach
        # point at PUSH_HEIGHT.
        for adr, q in zip(self.arm_qpos_adr, PUSH_HOME_Q):
            self.data.qpos[adr] = q
        # Fingers closed.
        self.data.ctrl[self.gripper_act_id] = 0.0

        target_xyz = np.array([approach_xy[0], approach_xy[1], self.push_height])
        self.data.qpos[self.arm_qpos_adr] = self._ik_arm_to_xyz(
            target_xyz, seed_q=PUSH_HOME_Q, iters=200)

        # Sync actuator setpoints to solved qpos.
        for aid, adr in zip(self.arm_act_ids, self.arm_qpos_adr):
            self.data.ctrl[aid] = self.data.qpos[adr]
        self.data.ctrl[self.gripper_act_id] = 0.0

        mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        self._hold = self._best_hold = 0
        self._prev_ee_xy = self._tcp_pos()[:2].copy()
        self._prev_cube_xy = self.data.xpos[self.cube_body_id][:2].copy()
        cube_pos = self.data.xpos[self.cube_body_id]
        self._prev_cube_target_dist = float(
            np.linalg.norm(cube_pos[:2] - target_xy)
        )

        return self._get_obs(), self._get_info()

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64).reshape(2)
        action = np.clip(action, -1.0, 1.0)

        # Current EE position -> desired planar position after this step.
        ee = self._tcp_pos()
        self._prev_ee_xy = ee[:2].copy()
        self._prev_cube_xy = self.data.xpos[self.cube_body_id][:2].copy()
        desired = np.array([
            ee[0] + action[0] * self.action_scale,
            ee[1] + action[1] * self.action_scale,
            self.push_height,
        ])
        desired[0] = np.clip(desired[0], *CLIP_X)
        desired[1] = np.clip(desired[1], *CLIP_Y)

        # Snapshot current arm qpos as IK seed so IK doesn't jump.
        seed_q = np.array([self.data.qpos[adr] for adr in self.arm_qpos_adr])
        solved_q = self._ik_arm_to_xyz(desired, seed_q=seed_q,
                                       iters=20, damping=0.1)

        # Drive actuators toward solved_q; gripper closed each substep.
        for aid, q in zip(self.arm_act_ids, solved_q):
            self.data.ctrl[aid] = q
        self.data.ctrl[self.gripper_act_id] = 0.0

        for _ in range(self.substeps):
            self.data.ctrl[self.gripper_act_id] = 0.0
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1

        # ---- reward ------------------------------------------------------
        cube_pos = self.data.xpos[self.cube_body_id]
        target = self.model.body_pos[self.target_body_id]
        cube_target_dist = float(np.linalg.norm(cube_pos[:2] - target[:2]))

        # Update approach_xy to track current cube -> target line.
        direction = target[:2] - cube_pos[:2]
        n = np.linalg.norm(direction)
        if n > 1e-6:
            self._approach_xy = cube_pos[:2] - 0.04 * direction / n

        ee_now = self._tcp_pos()
        on_pad = (cube_target_dist < self.success_radius
                  and cube_pos[2] - CUBE_REST_Z < 0.02)
        self._hold = self._hold + 1 if on_pad else 0

        r_progress = 30.0 * (self._prev_cube_target_dist - cube_target_dist)
        r_stay_behind = 0.0 if on_pad else -0.1 * float(
            np.linalg.norm(ee_now[:2] - self._approach_xy))
        r_action = -0.01 * float(np.sum(action * action))
        # Paid once per new longest hold, so hopping on and off earns nothing.
        r_hold = 0.5 * max(0, self._hold - self._best_hold)
        self._best_hold = max(self._best_hold, self._hold)

        info = self._get_info()
        terminated = False
        bonus = 0.0
        if info["is_success"]:
            bonus = 12.0
            terminated = True
        elif info["cube_fell"] or info["cube_lifted"]:
            bonus = -20.0   # worse than any amount of accumulated step cost
            terminated = True

        reward = r_progress + r_stay_behind + r_action + r_hold + bonus

        self._prev_cube_target_dist = cube_target_dist

        truncated = self._step_count >= self.max_episode_steps

        return self._get_obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------
    # Rendering / cleanup
    # ------------------------------------------------------------------
    def render(self):
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer as _v
                self._viewer = _v.launch_passive(self.model, self.data)
            self._viewer.sync()
        elif self.render_mode == "rgb_array":
            renderer = mujoco.Renderer(self.model)
            renderer.update_scene(self.data)
            return renderer.render()

    def close(self):
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None


# ---------------------------------------------------------------------------
# Gym registration
# ---------------------------------------------------------------------------
_ENV_ID = "PandaPush-v0"
if _ENV_ID in gym.envs.registry:
    del gym.envs.registry[_ENV_ID]

gym.register(
    id=_ENV_ID,
    entry_point="panda_push_env:PandaPushEnv",
    max_episode_steps=200,
)
