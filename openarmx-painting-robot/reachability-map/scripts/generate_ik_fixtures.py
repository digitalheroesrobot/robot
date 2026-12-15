#!/usr/bin/env python3
"""Generate FK golden fixtures for Vitest tests using roboticstoolbox.

Run with: .venv/bin/python scripts/generate_ik_fixtures.py

Outputs:
  js/src/web/lib/__tests__/fixtures/panda_fk.json
  js/src/web/lib/__tests__/fixtures/ur10_fk.json
"""
import json
import numpy as np
from pathlib import Path
from spatialmath import SE3
import roboticstoolbox as rtb

# Joint limits (must match robotKinematics.ts PANDA_JOINT_LIMITS / UR10_JOINT_LIMITS)
PANDA_LIMITS = [
    (-2.8973, 2.8973), (-1.7628, 1.7628), (-2.8973, 2.8973),
    (-3.0718, -0.0698), (-2.8973, 2.8973), (-0.0175, 3.7525), (-2.8973, 2.8973),
]
UR10_LIMITS = [(-2 * np.pi, 2 * np.pi)] * 6

# Home poses (must match PANDA_HOME_Q / UR10_HOME_Q in robotKinematics.ts)
PANDA_HOME_Q = [0, -0.3, 0, -2.2, 0, 2.0, np.pi / 4]
UR10_HOME_Q = [0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0]


def panda_fk(robot, q):
    """FK to panda_grasptarget (joint 12, our TCP).

    Use end='panda_link8' to get the raw link8 frame without rtb's gripper
    tool offset (the Panda gripper model adds an extra 0.1034 m in local z
    to the default fkine result). From link8, our joint chain adds:
      joint 9  (hand):        rpy=[0,0,-pi/4]  => Rz(-pi/4)
      joint 12 (grasptarget): xyz=[0,0,0.105]  => Tz(0.105)
    """
    T = robot.fkine(q, end='panda_link8') * SE3.Rz(-np.pi / 4) * SE3.Tz(0.105)
    return T.t.tolist(), T.R.tolist()


def ur10_fk(robot, q):
    """FK to wrist_3_link (joint 6, our TCP)."""
    T = robot.fkine(q, end='wrist_3_link')
    return T.t.tolist(), T.R.tolist()


def random_configs(limits, n, seed):
    rng = np.random.default_rng(seed)
    return [
        [float(rng.uniform(lo, hi)) for lo, hi in limits]
        for _ in range(n)
    ]


def build_fixtures(robot, fk_fn, home_q, limits):
    fixtures = []

    pos, rot = fk_fn(robot, home_q)
    fixtures.append({'label': 'home', 'q': home_q, 'pos': pos, 'rot': rot})

    q_zero = [0.0] * len(home_q)
    pos, rot = fk_fn(robot, q_zero)
    fixtures.append({'label': 'zero', 'q': q_zero, 'pos': pos, 'rot': rot})

    for i, q in enumerate(random_configs(limits, 8, seed=42)):
        pos, rot = fk_fn(robot, q)
        fixtures.append({'label': f'random_{i}', 'q': q, 'pos': pos, 'rot': rot})

    return fixtures


def main():
    out_dir = Path(__file__).parent.parent / 'js/src/web/lib/__tests__/fixtures'
    out_dir.mkdir(parents=True, exist_ok=True)

    panda = rtb.models.Panda()
    ur10 = rtb.models.UR10()

    panda_fixtures = build_fixtures(panda, panda_fk, PANDA_HOME_Q, PANDA_LIMITS)
    ur10_fixtures = build_fixtures(ur10, ur10_fk, UR10_HOME_Q, UR10_LIMITS)

    with open(out_dir / 'panda_fk.json', 'w') as f:
        json.dump(panda_fixtures, f, indent=2)
    print(f'Wrote {len(panda_fixtures)} Panda fixtures → {out_dir / "panda_fk.json"}')

    with open(out_dir / 'ur10_fk.json', 'w') as f:
        json.dump(ur10_fixtures, f, indent=2)
    print(f'Wrote {len(ur10_fixtures)} UR10 fixtures  → {out_dir / "ur10_fk.json"}')


if __name__ == '__main__':
    main()
