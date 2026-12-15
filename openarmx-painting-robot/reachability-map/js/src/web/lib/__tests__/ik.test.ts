import { describe, it, expect } from 'vitest'
import { solveIK } from '../ik'
import {
  computeRobotFrameFK,
  getDefaultAngles,
  ROBOT_DEFINITIONS,
  ROBOT_TCP_JOINT_INDEX,
  ROBOT_JOINT_LIMITS,
} from '../robotKinematics'

// ── Helpers ───────────────────────────────────────────────────────────────────

function vec3Dist(a: [number, number, number], b: [number, number, number]): number {
  return Math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2)
}

// Angle between two rotation matrices (geodesic distance, radians).
function rotAngle(R1: number[][], R2: number[][]): number {
  // R_err = R1 * R2^T; then theta = acos((trace - 1) / 2)
  let trace = 0
  for (let i = 0; i < 3; i++)
    for (let k = 0; k < 3; k++)
      trace += R1[i][k] * R2[i][k]   // dot of rows = trace of R1 R2^T
  return Math.acos(Math.max(-1, Math.min(1, (trace - 1) / 2)))
}

// ── Shared test runner ────────────────────────────────────────────────────────

function runRoundTripTests(
  robotKey: 'panda' | 'ur10',
  configs: { label: string; q: number[] }[],
) {
  const definition = ROBOT_DEFINITIONS[robotKey]
  const limits = ROBOT_JOINT_LIMITS[robotKey]
  const tcpIdx = ROBOT_TCP_JOINT_INDEX[robotKey]
  const homeQ = getDefaultAngles(definition)

  for (const { label, q: qRef } of configs) {
    it(`${label}: solver converges and FK matches target`, () => {
      const { eePose: target } = computeRobotFrameFK(definition, qRef, tcpIdx)

      const qSol = solveIK(definition, limits, tcpIdx, target.position, target.rotation, homeQ)

      expect(qSol).not.toBeNull()

      const { eePose: check } = computeRobotFrameFK(definition, qSol!, tcpIdx)
      expect(vec3Dist(check.position, target.position)).toBeLessThan(0.001)
      expect(rotAngle(check.rotation, target.rotation)).toBeLessThan(0.01)
    })

    it(`${label}: result is within joint limits`, () => {
      const { eePose: target } = computeRobotFrameFK(definition, qRef, tcpIdx)
      const qSol = solveIK(definition, limits, tcpIdx, target.position, target.rotation, homeQ)
      if (qSol === null) return  // convergence is checked separately

      for (let i = 0; i < qSol.length; i++) {
        expect(qSol[i]).toBeGreaterThanOrEqual(limits[i][0])
        expect(qSol[i]).toBeLessThanOrEqual(limits[i][1])
      }
    })
  }
}

// ── Panda round-trip tests ────────────────────────────────────────────────────
// All joint 4 values (index 3) must lie in [-3.0718, -0.0698].

const PI = Math.PI

describe('Panda IK round-trip', () => {
  runRoundTripTests('panda', [
    { label: 'home',  q: [0, -0.3, 0, -2.2, 0, 2.0, PI/4] },
    { label: 'pose A', q: [0.5,  -0.5,  0.3, -1.5, 0.2, 1.8,  0.5] },
    { label: 'pose B', q: [-0.3, -1.0,  0.5, -2.0,-0.4, 2.5,  1.0] },
    { label: 'pose C', q: [0.8,  -0.8, -0.5, -1.8, 0.6, 1.5, -0.5] },
  ])
})

// ── UR10 round-trip tests ─────────────────────────────────────────────────────

describe('UR10 IK round-trip', () => {
  runRoundTripTests('ur10', [
    { label: 'home',  q: [0, -PI/2,  PI/2, -PI/2, -PI/2, 0] },
    { label: 'zeros', q: [0, 0, 0, 0, 0, 0] },
    { label: 'pose A', q: [0.5,  -1.0,  1.2, -0.8,  0.3, 0.5] },
    { label: 'pose B', q: [-0.5, -0.8,  1.5, -1.2, -0.5, 1.0] },
  ])
})

// ── Edge cases ────────────────────────────────────────────────────────────────

describe('solveIK edge cases', () => {
  const pandaDef = ROBOT_DEFINITIONS['panda']
  const pandaLimits = ROBOT_JOINT_LIMITS['panda']
  const pandaTcp = ROBOT_TCP_JOINT_INDEX['panda']
  const pandaHome = getDefaultAngles(pandaDef)

  const ur10Def = ROBOT_DEFINITIONS['ur10']
  const ur10Limits = ROBOT_JOINT_LIMITS['ur10']
  const ur10Tcp = ROBOT_TCP_JOINT_INDEX['ur10']
  const ur10Home = getDefaultAngles(ur10Def)

  const identity3x3 = [[1,0,0],[0,1,0],[0,0,1]]

  it('unreachable target (10 m away) returns null', () => {
    const result = solveIK(
      pandaDef, pandaLimits, pandaTcp,
      [10, 0, 0], identity3x3, pandaHome,
    )
    expect(result).toBeNull()
  })

  it('Panda: home target converges immediately (warm start)', () => {
    const { eePose } = computeRobotFrameFK(pandaDef, pandaHome, pandaTcp)
    const qSol = solveIK(
      pandaDef, pandaLimits, pandaTcp,
      eePose.position, eePose.rotation, pandaHome,
    )
    expect(qSol).not.toBeNull()
    const { eePose: check } = computeRobotFrameFK(pandaDef, qSol!, pandaTcp)
    expect(vec3Dist(check.position, eePose.position)).toBeLessThan(1e-6)
    expect(rotAngle(check.rotation, eePose.rotation)).toBeLessThan(1e-5)
  })

  it('UR10: home target converges immediately (warm start)', () => {
    const { eePose } = computeRobotFrameFK(ur10Def, ur10Home, ur10Tcp)
    const qSol = solveIK(
      ur10Def, ur10Limits, ur10Tcp,
      eePose.position, eePose.rotation, ur10Home,
    )
    expect(qSol).not.toBeNull()
    const { eePose: check } = computeRobotFrameFK(ur10Def, qSol!, ur10Tcp)
    expect(vec3Dist(check.position, eePose.position)).toBeLessThan(1e-6)
    expect(rotAngle(check.rotation, eePose.rotation)).toBeLessThan(1e-5)
  })
})
