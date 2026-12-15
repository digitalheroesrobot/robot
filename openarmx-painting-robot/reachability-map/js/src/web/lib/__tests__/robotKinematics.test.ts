import { describe, it, expect } from 'vitest'
import {
  computeRobotFrameFK,
  quaternionToMatrix,
  ROBOT_DEFINITIONS,
  ROBOT_TCP_JOINT_INDEX,
} from '../robotKinematics'
import pandaFixtures from './fixtures/panda_fk.json'
import ur10Fixtures from './fixtures/ur10_fk.json'

type Fixture = { label: string; q: number[]; pos: number[]; rot: number[][] }

function vec3Dist(a: number[], b: number[]): number {
  return Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0))
}

function matFrobNorm(A: number[][], B: number[][]): number {
  let sum = 0
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++)
      sum += (A[i][j] - B[i][j]) ** 2
  return Math.sqrt(sum)
}

// ── quaternionToMatrix ────────────────────────────────────────────────────────

describe('quaternionToMatrix', () => {
  it('identity quaternion → identity matrix', () => {
    const R = quaternionToMatrix([0, 0, 0, 1])
    expect(matFrobNorm(R, [[1,0,0],[0,1,0],[0,0,1]])).toBeLessThan(1e-10)
  })

  it('90° about Z → known matrix', () => {
    const s = Math.sin(Math.PI / 4)
    const R = quaternionToMatrix([0, 0, s, s]) // [0,0,sin(45°),cos(45°)]
    const expected = [[0,-1,0],[1,0,0],[0,0,1]]
    expect(matFrobNorm(R, expected)).toBeLessThan(1e-10)
  })

  it('result is orthogonal: R·Rᵀ ≈ I', () => {
    const quats: [number, number, number, number][] = [
      [0.5, 0.5, 0.5, 0.5],
      [0.1, 0.2, 0.3, Math.sqrt(1 - 0.01 - 0.04 - 0.09)],
      [0, 0, 0, 1],
      [0, Math.sin(Math.PI/6), 0, Math.cos(Math.PI/6)],
    ]
    for (const q of quats) {
      const R = quaternionToMatrix(q)
      // compute R·Rᵀ
      const RRt: number[][] = [[0,0,0],[0,0,0],[0,0,0]]
      for (let i = 0; i < 3; i++)
        for (let j = 0; j < 3; j++)
          for (let k = 0; k < 3; k++)
            RRt[i][j] += R[i][k] * R[j][k]
      expect(matFrobNorm(RRt, [[1,0,0],[0,1,0],[0,0,1]])).toBeLessThan(1e-10)
    }
  })

  it('determinant ≈ +1', () => {
    const quats: [number, number, number, number][] = [
      [0.5, 0.5, 0.5, 0.5],
      [0, 0, Math.sin(Math.PI/3), Math.cos(Math.PI/3)],
      [0.1, 0.2, 0.3, Math.sqrt(1 - 0.01 - 0.04 - 0.09)],
    ]
    for (const q of quats) {
      const [r0, r1, r2] = quaternionToMatrix(q)
      const det = r0[0]*(r1[1]*r2[2] - r1[2]*r2[1])
                - r0[1]*(r1[0]*r2[2] - r1[2]*r2[0])
                + r0[2]*(r1[0]*r2[1] - r1[1]*r2[0])
      expect(Math.abs(det - 1)).toBeLessThan(1e-10)
    }
  })
})

// ── FK golden tests ───────────────────────────────────────────────────────────

describe('Panda FK matches rtb reference', () => {
  const def = ROBOT_DEFINITIONS['panda']
  const tcpIdx = ROBOT_TCP_JOINT_INDEX['panda']

  for (const { label, q, pos, rot } of pandaFixtures as Fixture[]) {
    it(label, () => {
      const { eePose } = computeRobotFrameFK(def, q, tcpIdx)
      expect(vec3Dist(Array.from(eePose.position), pos)).toBeLessThan(0.0005)
      expect(matFrobNorm(eePose.rotation, rot)).toBeLessThan(0.001)
    })
  }
})

describe('UR10 FK matches rtb reference', () => {
  const def = ROBOT_DEFINITIONS['ur10']
  const tcpIdx = ROBOT_TCP_JOINT_INDEX['ur10']

  for (const { label, q, pos, rot } of ur10Fixtures as Fixture[]) {
    it(label, () => {
      const { eePose } = computeRobotFrameFK(def, q, tcpIdx)
      expect(vec3Dist(Array.from(eePose.position), pos)).toBeLessThan(0.0005)
      expect(matFrobNorm(eePose.rotation, rot)).toBeLessThan(0.001)
    })
  }
})
