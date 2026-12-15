import { RobotDefinition, computeRobotFrameFK } from './robotKinematics'

// ── Helpers ───────────────────────────────────────────────────────────────────

function cross(
  a: [number, number, number],
  b: [number, number, number],
): [number, number, number] {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ]
}

function vecNorm(v: number[]): number {
  let s = 0
  for (const x of v) s += x * x
  return Math.sqrt(s)
}

// ── 6×6 Gaussian elimination with partial pivoting ────────────────────────────

// Solves A·x = b. Returns x, or null if the system is singular.
function solve6x6(A: number[][], b: number[]): number[] | null {
  const n = 6
  const M: number[][] = A.map((row, i) => [...row, b[i]])

  for (let col = 0; col < n; col++) {
    // Partial pivot
    let maxRow = col
    let maxVal = Math.abs(M[col][col])
    for (let row = col + 1; row < n; row++) {
      const v = Math.abs(M[row][col])
      if (v > maxVal) { maxVal = v; maxRow = row }
    }
    if (maxVal < 1e-12) return null  // singular
    if (maxRow !== col) [M[col], M[maxRow]] = [M[maxRow], M[col]]

    // Eliminate below
    for (let row = col + 1; row < n; row++) {
      const f = M[row][col] / M[col][col]
      for (let j = col; j <= n; j++) M[row][j] -= f * M[col][j]
    }
  }

  // Back substitution
  const x = new Array<number>(n).fill(0)
  for (let i = n - 1; i >= 0; i--) {
    x[i] = M[i][n]
    for (let j = i + 1; j < n; j++) x[i] -= M[i][j] * x[j]
    x[i] /= M[i][i]
  }
  return x
}

// ── DLS IK Solver ─────────────────────────────────────────────────────────────

export function solveIK(
  definition: RobotDefinition,
  limits: [number, number][],
  tcpJointIndex: number,
  targetPosition: [number, number, number],
  targetRotation: number[][],   // 3×3
  initialQ: number[],
  options?: { lambda?: number; maxIter?: number; posTol?: number; rotTol?: number },
): number[] | null {
  const lambda = options?.lambda ?? 0.05
  const maxIter = options?.maxIter ?? 100
  const posTol = options?.posTol ?? 0.001
  const rotTol = options?.rotTol ?? 0.01

  const n = initialQ.length
  const q = [...initialQ]

  // Map Jacobian column → joint array index (revolute joints only, in order)
  const revoluteJointIndices: number[] = []
  for (let i = 0; i < definition.joints.length; i++) {
    if (definition.joints[i].motion?.type === 'revolute') {
      revoluteJointIndices.push(i)
    }
  }

  const lam2 = lambda * lambda

  for (let iter = 0; iter < maxIter; iter++) {
    const { links, eePose } = computeRobotFrameFK(definition, q, tcpJointIndex)

    // ── Position error ──────────────────────────────────────────────────────
    const pErr: [number, number, number] = [
      targetPosition[0] - eePose.position[0],
      targetPosition[1] - eePose.position[1],
      targetPosition[2] - eePose.position[2],
    ]

    // ── Orientation error (axis-angle from R_err = R_target * R_current^T) ──
    const R = eePose.rotation   // 3×3 current
    const Rt = targetRotation   // 3×3 target
    const Rerr: number[][] = [[0,0,0],[0,0,0],[0,0,0]]
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++)
        for (let k = 0; k < 3; k++)
          Rerr[i][j] += Rt[i][k] * R[j][k]   // R_target * R_current^T

    const trace = Rerr[0][0] + Rerr[1][1] + Rerr[2][2]
    const theta = Math.acos(Math.max(-1, Math.min(1, (trace - 1) / 2)))
    let wErr: [number, number, number]
    if (Math.abs(theta) < 1e-9) {
      wErr = [0, 0, 0]
    } else {
      const s = theta / (2 * Math.sin(theta))
      wErr = [
        s * (Rerr[2][1] - Rerr[1][2]),
        s * (Rerr[0][2] - Rerr[2][0]),
        s * (Rerr[1][0] - Rerr[0][1]),
      ]
    }

    if (vecNorm(pErr) < posTol && vecNorm(wErr) < rotTol) return q

    // ── Geometric Jacobian (6 × n) ──────────────────────────────────────────
    const pEE = eePose.position
    const J: number[][] = Array.from({ length: 6 }, () => new Array<number>(n).fill(0))

    for (let col = 0; col < n; col++) {
      const { position: pJ, zAxis } = links[revoluteJointIndices[col]]
      const dp: [number, number, number] = [pEE[0]-pJ[0], pEE[1]-pJ[1], pEE[2]-pJ[2]]
      const Jv = cross(zAxis as [number,number,number], dp)
      J[0][col] = Jv[0];  J[1][col] = Jv[1];  J[2][col] = Jv[2]
      J[3][col] = zAxis[0]; J[4][col] = zAxis[1]; J[5][col] = zAxis[2]
    }

    // ── DLS step: Δq = Jᵀ (J Jᵀ + λ²I)⁻¹ e ────────────────────────────────
    // Build A = J Jᵀ + λ²I₆
    const A: number[][] = Array.from({ length: 6 }, (_, i) =>
      Array.from({ length: 6 }, (_, j) => {
        let s = i === j ? lam2 : 0
        for (let k = 0; k < n; k++) s += J[i][k] * J[j][k]
        return s
      })
    )

    const e6 = [pErr[0], pErr[1], pErr[2], wErr[0], wErr[1], wErr[2]]
    const x = solve6x6(A, e6)
    if (!x) return null  // degenerate configuration

    // dq = Jᵀ x, then clamp to limits
    for (let col = 0; col < n; col++) {
      let dq = 0
      for (let row = 0; row < 6; row++) dq += J[row][col] * x[row]
      const [lo, hi] = limits[col]
      q[col] = Math.max(lo, Math.min(hi, q[col] + dq))
    }
  }

  return null  // did not converge within maxIter
}
