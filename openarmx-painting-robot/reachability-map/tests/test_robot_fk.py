"""
Tests for the FK math that underpins Phase 2B (RobotModel.tsx reactive FK).

These tests implement the same joint-chain forward kinematics as
computeLinkMatrices() in RobotModel.tsx and verify that:
  1. The Panda home pose produces the expected end-effector position.
  2. Changing joint angles produces a different end-effector position.
  3. The FK chain is self-consistent (each link is reachable from its parent).
  4. The revolute joint override only affects revolute joints (not fixed/prismatic).

The FK convention exactly mirrors RobotModel.tsx:
  - jointTransform(xyz, rpy, motion) builds a 4×4 homogeneous matrix using
    intrinsic XYZ Euler angles then applies the joint displacement.
  - World frame = F * fk_robot * Rx(+π/2) where F swaps Y↔Z axes.
"""
from __future__ import annotations

import math
import numpy as np
import pytest


PI = math.pi


# ── FK primitives (mirror of RobotModel.tsx) ─────────────────────────────────

def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1,0,0,0],[0,c,-s,0],[0,s,c,0],[0,0,0,1]], dtype=float)

def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1]], dtype=float)

def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]], dtype=float)

def _translate(x: float, y: float, z: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T

def joint_transform(xyz, rpy, motion=None) -> np.ndarray:
    """Mirror of jointTransform() in RobotModel.tsx.

    Applies intrinsic XYZ Euler rotation followed by translation, then
    optional joint motion (revolute or prismatic).
    """
    # Intrinsic XYZ = Rx * Ry * Rz applied in that order
    origin = _rx(rpy[0]) @ _ry(rpy[1]) @ _rz(rpy[2])
    origin[:3, 3] = xyz

    if motion is None or motion.get('value', 0) == 0:
        return origin

    if motion['type'] == 'revolute':
        ax = np.asarray(motion['axis'], dtype=float)
        ax = ax / np.linalg.norm(ax)
        v = motion['value']
        c, s = math.cos(v), math.sin(v)
        # Rodrigues formula for rotation matrix
        K = np.array([[0, -ax[2], ax[1]],
                      [ax[2], 0, -ax[0]],
                      [-ax[1], ax[0], 0]])
        R = np.eye(3) + s * K + (1 - c) * K @ K
        Rm = np.eye(4)
        Rm[:3, :3] = R
        return origin @ Rm

    # prismatic
    ax = motion['axis']
    v = motion['value']
    return origin @ _translate(ax[0]*v, ax[1]*v, ax[2]*v)


def compute_fk(joints: list[dict], q_revolute: list[float] | None = None) -> list[np.ndarray]:
    """Compute per-joint world-frame transforms in robot coordinates.

    q_revolute: joint angles for revolute joints in order of appearance.
    """
    q_idx = 0
    fk = []
    for jnt in joints:
        motion = dict(jnt['motion']) if 'motion' in jnt else None
        if motion and motion['type'] == 'revolute' and q_revolute is not None:
            motion['value'] = q_revolute[q_idx] if q_idx < len(q_revolute) else motion['value']
            q_idx += 1
        T = joint_transform(jnt['xyz'], jnt['rpy'], motion)
        if jnt['parent'] == -1:
            fk.append(T)
        else:
            fk.append(fk[jnt['parent']] @ T)
    return fk


# ── Panda definition (copied from RobotModel.tsx) ────────────────────────────

HOME_Q = [0, -0.3, 0, -2.2, 0, 2.0, PI / 4]
FINGER_OPEN = 0.04

PANDA_JOINTS = [
    {'xyz': [0,0,0],             'rpy': [0,0,0],           'parent': -1},
    {'xyz': [0,0,0.333],         'rpy': [0,0,0],           'parent': 0,  'motion': {'type':'revolute','axis':[0,0,1],'value':HOME_Q[0]}},
    {'xyz': [0,0,0],             'rpy': [-PI/2,0,0],       'parent': 1,  'motion': {'type':'revolute','axis':[0,0,1],'value':HOME_Q[1]}},
    {'xyz': [0,-0.316,0],        'rpy': [PI/2,0,0],        'parent': 2,  'motion': {'type':'revolute','axis':[0,0,1],'value':HOME_Q[2]}},
    {'xyz': [0.0825,0,0],        'rpy': [PI/2,0,0],        'parent': 3,  'motion': {'type':'revolute','axis':[0,0,1],'value':HOME_Q[3]}},
    {'xyz': [-0.0825,0.384,0],   'rpy': [-PI/2,0,0],       'parent': 4,  'motion': {'type':'revolute','axis':[0,0,1],'value':HOME_Q[4]}},
    {'xyz': [0,0,0],             'rpy': [PI/2,0,0],        'parent': 5,  'motion': {'type':'revolute','axis':[0,0,1],'value':HOME_Q[5]}},
    {'xyz': [0.088,0,0],         'rpy': [PI/2,0,0],        'parent': 6,  'motion': {'type':'revolute','axis':[0,0,1],'value':HOME_Q[6]}},
    {'xyz': [0,0,0.107],         'rpy': [0,0,0],           'parent': 7},
    {'xyz': [0,0,0],             'rpy': [0,0,-PI/4],       'parent': 8},
    {'xyz': [0,0,0.0584],        'rpy': [0,0,0],           'parent': 9,  'motion': {'type':'prismatic','axis':[0,1,0],'value':FINGER_OPEN}},
    {'xyz': [0,0,0.0584],        'rpy': [0,0,0],           'parent': 9,  'motion': {'type':'prismatic','axis':[0,-1,0],'value':FINGER_OPEN}},
    {'xyz': [0,0,0.105],         'rpy': [0,0,0],           'parent': 9},  # 12: panda_grasptarget (TCP)
]

# panda_grasptarget (TCP midpoint between fingertips) at joint index 12
EE_JOINT_IDX = 12


def ee_pos_robot(q: list[float] | None = None) -> np.ndarray:
    """Return end-effector XYZ in robot frame for given joint angles."""
    fk = compute_fk(PANDA_JOINTS, q)
    return fk[EE_JOINT_IDX][:3, 3]


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_home_pose_ee_position():
    """Panda home pose TCP (panda_grasptarget) must be near the known value from RTB.

    At q = [0, -0.3, 0, -2.2, 0, 2.0, π/4] the grasptarget is
    approximately [0.484, 0, 0.411] in robot base frame.
    """
    pos = ee_pos_robot(HOME_Q)
    assert abs(pos[0] - 0.484) < 0.01, f"x={pos[0]:.4f}, expected ~0.484"
    assert abs(pos[1] - 0.000) < 0.01, f"y={pos[1]:.4f}, expected ~0.000"
    assert abs(pos[2] - 0.411) < 0.01, f"z={pos[2]:.4f}, expected ~0.411"


def test_different_joint_angles_give_different_ee():
    """Changing q must change the end-effector position."""
    pos_home = ee_pos_robot(HOME_Q)
    pos_other = ee_pos_robot([0.5, -0.5, 0.3, -1.5, 0.2, 1.5, PI / 6])
    assert not np.allclose(pos_home, pos_other, atol=1e-3), \
        "Different joint angles must produce different FK result"


def test_zero_angles_ee_position():
    """At all-zero joint angles the end-effector is in the xz plane, high above base."""
    pos = ee_pos_robot([0.0] * 7)
    # At q=0: x≈0.088 (from joint7 xyz offset), y≈0, z≈0.926
    assert abs(pos[1]) < 0.01, f"y should be ~0 at zero config, got {pos[1]:.4f}"
    assert pos[2] > 0.7,       f"z should be well above base, got {pos[2]:.4f}"


def test_revolute_override_does_not_affect_fixed_joints():
    """Fixed joints (no motion) must be unaffected by q overrides."""
    fk_home = compute_fk(PANDA_JOINTS, HOME_Q)
    fk_other = compute_fk(PANDA_JOINTS, [0.5] * 7)
    # Joint 0 is fixed root — identical in both configurations
    np.testing.assert_array_almost_equal(fk_home[0], fk_other[0])
    # Joint 8 (link8 fixed) depends on revolute chain, so should differ
    assert not np.allclose(fk_home[8], fk_other[8])


def test_prismatic_fingers_unaffected_by_revolute_q():
    """Prismatic finger joints must not consume revolute q values.

    Joint 10 has xyz=[0,0,0.0584] + prismatic [0,+1,0]*FINGER_OPEN relative to joint 9.
    The lateral (y-axis in joint-9 frame) displacement must equal FINGER_OPEN.
    """
    fk = compute_fk(PANDA_JOINTS, HOME_Q)
    pos9  = fk[9][:3, 3]
    pos10 = fk[10][:3, 3]
    # The offset from joint 9 to 10 in world space: prismatic contributes FINGER_OPEN
    # along the joint-9 y-axis.  Check total displacement is sqrt(0.0584^2 + 0.04^2).
    expected_offset = math.sqrt(0.0584**2 + FINGER_OPEN**2)
    actual_offset = np.linalg.norm(pos10 - pos9)
    assert abs(actual_offset - expected_offset) < 1e-4, \
        f"Finger offset {actual_offset:.5f} should be {expected_offset:.5f}"


def test_parent_chain_consistency():
    """Each link's position must lie on a continuous chain from its parent."""
    fk = compute_fk(PANDA_JOINTS, HOME_Q)
    # The distance from each joint to its parent must be ≥ 0 (trivially true)
    # and ≤ the kinematic link length (sanity upper bound of 1 m for Panda).
    for i, jnt in enumerate(PANDA_JOINTS):
        if jnt['parent'] == -1:
            continue
        dist = np.linalg.norm(fk[i][:3, 3] - fk[jnt['parent']][:3, 3])
        assert dist < 1.0, f"Joint {i}: implausibly large step {dist:.3f} m from parent"


def test_joint_angles_passed_as_float16_still_work():
    """Joint angles stored as float16 (IK outputs) must give correct FK."""
    q_f16 = np.array(HOME_Q, dtype=np.float16)
    pos_f32 = ee_pos_robot(HOME_Q)
    pos_f16 = ee_pos_robot(q_f16.tolist())
    # float16 precision is ~0.001 rad, FK error should be < 1 mm
    np.testing.assert_allclose(pos_f32, pos_f16, atol=1e-3)
