import * as THREE from 'three'

const PI = Math.PI
type n = number

export type RobotKey = 'panda' | 'ur10'

// Franka Panda ready/home joint angles from Robotics Toolbox's URDF model:
// q = [0, -0.3, 0, -2.2, 0, 2.0, pi/4]
export const PANDA_HOME_Q: [n, n, n, n, n, n, n] = [0, -0.3, 0, -2.2, 0, 2.0, PI / 4]
export const PANDA_FINGER_OPENING = 0.04

// UR10 home joint angles used by the web viewer:
// [0, -pi/2, pi/2, -pi/2, -pi/2, 0]
export const UR10_HOME_Q: [n, n, n, n, n, n] = [0, -PI / 2, PI / 2, -PI / 2, -PI / 2, 0]

export type JointMotion =
  | { type: 'revolute'; axis: [n, n, n]; value: n }
  | { type: 'prismatic'; axis: [n, n, n]; value: n }

export interface JointDef {
  xyz: [n, n, n]
  rpy: [n, n, n]
  parent: number
  motion?: JointMotion
}

export interface MeshDef {
  jointIndex: number
  url: string
  visualXyz?: [n, n, n]
  visualRpy?: [n, n, n]
}

export interface RobotDefinition {
  joints: JointDef[]
  meshDefs: MeshDef[]
}

const BASE = import.meta.env.BASE_URL

// Joint data extracted from assets/panda.urdf plus franka_description's
// hand.xacro for the finger visuals. Each entry: { xyz, rpy, parent, motion }
// where parent is the index of the parent joint (-1 = world root).
// Indices:
//   0: link0 root
//   1-7: panda_link1..panda_link7 revolute joints
//   8: panda_link8 fixed joint
//   9: panda_hand fixed joint
//   10-11: left/right finger prismatic joints
//   12: panda_grasptarget fixed joint (TCP midpoint between fingertips, z=0.105 above hand)
export const PANDA_JOINTS: JointDef[] = [
  { xyz: [0, 0, 0],           rpy: [0, 0, 0],           parent: -1 }, // 0: link0
  { xyz: [0, 0, 0.333],       rpy: [0, 0, 0],           parent: 0, motion: { type: 'revolute', axis: [0, 0, 1], value: PANDA_HOME_Q[0] } }, // 1
  { xyz: [0, 0, 0],           rpy: [-PI/2, 0, 0],       parent: 1, motion: { type: 'revolute', axis: [0, 0, 1], value: PANDA_HOME_Q[1] } }, // 2
  { xyz: [0, -0.316, 0],      rpy: [PI/2, 0, 0],        parent: 2, motion: { type: 'revolute', axis: [0, 0, 1], value: PANDA_HOME_Q[2] } }, // 3
  { xyz: [0.0825, 0, 0],      rpy: [PI/2, 0, 0],        parent: 3, motion: { type: 'revolute', axis: [0, 0, 1], value: PANDA_HOME_Q[3] } }, // 4
  { xyz: [-0.0825, 0.384, 0], rpy: [-PI/2, 0, 0],       parent: 4, motion: { type: 'revolute', axis: [0, 0, 1], value: PANDA_HOME_Q[4] } }, // 5
  { xyz: [0, 0, 0],           rpy: [PI/2, 0, 0],        parent: 5, motion: { type: 'revolute', axis: [0, 0, 1], value: PANDA_HOME_Q[5] } }, // 6
  { xyz: [0.088, 0, 0],       rpy: [PI/2, 0, 0],        parent: 6, motion: { type: 'revolute', axis: [0, 0, 1], value: PANDA_HOME_Q[6] } }, // 7
  { xyz: [0, 0, 0.107],       rpy: [0, 0, 0],           parent: 7 }, // 8: link8
  { xyz: [0, 0, 0],           rpy: [0, 0, -PI/4],       parent: 8 }, // 9: hand
  { xyz: [0, 0, 0.0584],      rpy: [0, 0, 0],           parent: 9, motion: { type: 'prismatic', axis: [0, 1, 0], value: PANDA_FINGER_OPENING } }, // 10: left finger
  { xyz: [0, 0, 0.0584],      rpy: [0, 0, 0],           parent: 9, motion: { type: 'prismatic', axis: [0, -1, 0], value: PANDA_FINGER_OPENING } }, // 11: right finger
  { xyz: [0, 0, 0.105],       rpy: [0, 0, 0],           parent: 9 }, // 12: panda_grasptarget (TCP)
]

export const PANDA_MESH_DEFS: MeshDef[] = [
  { jointIndex: 0, url: `${BASE}panda_meshes/link0.dae` },
  { jointIndex: 1, url: `${BASE}panda_meshes/link1.dae` },
  { jointIndex: 2, url: `${BASE}panda_meshes/link2.dae` },
  { jointIndex: 3, url: `${BASE}panda_meshes/link3.dae` },
  { jointIndex: 4, url: `${BASE}panda_meshes/link4.dae` },
  { jointIndex: 5, url: `${BASE}panda_meshes/link5.dae` },
  { jointIndex: 6, url: `${BASE}panda_meshes/link6.dae` },
  { jointIndex: 7, url: `${BASE}panda_meshes/link7.dae` },
  { jointIndex: 9, url: `${BASE}panda_meshes/hand.dae` },
  { jointIndex: 10, url: `${BASE}panda_meshes/finger.dae` },
  { jointIndex: 11, url: `${BASE}panda_meshes/finger.dae`, visualRpy: [0, 0, PI] },
]

// Joint data extracted from ur10.urdf. Indices:
//   0: base_link root
//   1-6: shoulder..wrist_3 revolute joints
//   7: tool0 fixed joint (flange face, 92.2 mm along wrist_3 local Y, Rx(-π/2))
export const UR10_JOINTS: JointDef[] = [
  { xyz: [0, 0, 0],          rpy: [0, 0, 0],        parent: -1 }, // 0: base_link
  { xyz: [0, 0, 0.1273],     rpy: [0, 0, 0],        parent: 0, motion: { type: 'revolute', axis: [0, 0, 1], value: UR10_HOME_Q[0] } }, // 1
  { xyz: [0, 0.220941, 0],   rpy: [0, PI / 2, 0],   parent: 1, motion: { type: 'revolute', axis: [0, 1, 0], value: UR10_HOME_Q[1] } }, // 2
  { xyz: [0, -0.1719, 0.612], rpy: [0, 0, 0],       parent: 2, motion: { type: 'revolute', axis: [0, 1, 0], value: UR10_HOME_Q[2] } }, // 3
  { xyz: [0, 0, 0.5723],     rpy: [0, PI / 2, 0],   parent: 3, motion: { type: 'revolute', axis: [0, 1, 0], value: UR10_HOME_Q[3] } }, // 4
  { xyz: [0, 0.1149, 0],     rpy: [0, 0, 0],        parent: 4, motion: { type: 'revolute', axis: [0, 0, 1], value: UR10_HOME_Q[4] } }, // 5
  { xyz: [0, 0, 0.1157],     rpy: [0, 0, 0],        parent: 5, motion: { type: 'revolute', axis: [0, 1, 0], value: UR10_HOME_Q[5] } }, // 6: wrist_3
  { xyz: [0, 0.0922, 0],     rpy: [-PI / 2, 0, 0],  parent: 6 },                                                                       // 7: tool0 (TCP)
]

export const UR10_MESH_DEFS: MeshDef[] = [
  { jointIndex: 0, url: `${BASE}ur10_meshes/base.dae` },
  { jointIndex: 1, url: `${BASE}ur10_meshes/shoulder.dae` },
  { jointIndex: 2, url: `${BASE}ur10_meshes/upperarm.dae` },
  { jointIndex: 3, url: `${BASE}ur10_meshes/forearm.dae` },
  { jointIndex: 4, url: `${BASE}ur10_meshes/wrist1.dae` },
  { jointIndex: 5, url: `${BASE}ur10_meshes/wrist2.dae` },
  { jointIndex: 6, url: `${BASE}ur10_meshes/wrist3.dae` },
]

export const ROBOT_DEFINITIONS: Record<RobotKey, RobotDefinition> = {
  panda: {
    joints: PANDA_JOINTS,
    meshDefs: PANDA_MESH_DEFS,
  },
  ur10: {
    joints: UR10_JOINTS,
    meshDefs: UR10_MESH_DEFS,
  },
}

// Build a 4x4 transform from URDF <origin xyz rpy>, followed by optional joint
// motion in the joint frame.
export function jointTransform(
  xyz: [n, n, n],
  rpy: [n, n, n],
  motion?: JointMotion
): THREE.Matrix4 {
  const origin = new THREE.Matrix4()
  origin.makeRotationFromEuler(new THREE.Euler(rpy[0], rpy[1], rpy[2], 'XYZ'))
  origin.setPosition(xyz[0], xyz[1], xyz[2])
  if (!motion || motion.value === 0) return origin

  if (motion.type === 'revolute') {
    const axis = new THREE.Vector3(...motion.axis).normalize()
    return origin.multiply(new THREE.Matrix4().makeRotationAxis(axis, motion.value))
  }

  return origin.multiply(
    new THREE.Matrix4().makeTranslation(
      motion.axis[0] * motion.value,
      motion.axis[1] * motion.value,
      motion.axis[2] * motion.value,
    )
  )
}

// Coordinate reflection: robot(x,y,z) → three(x,z,y)
// Swaps Y and Z axes to go from robot frame to Three.js world frame.
export const F = new THREE.Matrix4().set(
  1, 0, 0, 0,
  0, 0, 1, 0,   // three.y = robot.z
  0, 1, 0, 0,   // three.z = robot.y
  0, 0, 0, 1,
)

// ColladaLoader applies Rx(-π/2) to every loaded scene to convert Z-up → Y-up.
// To counteract this and get the correct final pose, we right-multiply by Rx(+π/2).
export const RxHalfPi = new THREE.Matrix4().makeRotationX(Math.PI / 2)

const ZERO_XYZ: [n, n, n] = [0, 0, 0]
const ZERO_RPY: [n, n, n] = [0, 0, 0]

// Compute world-space FK matrices for each link (robot frame), then convert to
// Three.js frame.
//
// qValues overrides the revolute joints in order of appearance in `joints`.
// Prismatic and fixed joints are unaffected.  When qValues is undefined the
// robot's hardcoded home pose is used.
export function computeLinkMatrices(
  { joints, meshDefs }: RobotDefinition,
  qValues?: number[]
): THREE.Matrix4[] {
  let qIdx = 0
  const fkRobot: THREE.Matrix4[] = []
  for (const { xyz, rpy, parent, motion } of joints) {
    let resolvedMotion = motion
    if (motion?.type === 'revolute' && qValues !== undefined) {
      resolvedMotion = { ...motion, value: qValues[qIdx] ?? motion.value }
      qIdx++
    }
    const T = jointTransform(xyz, rpy, resolvedMotion)
    if (parent === -1) {
      fkRobot.push(T)
    } else {
      fkRobot.push(fkRobot[parent].clone().multiply(T))
    }
  }
  // Final group matrix: M = F * T_fk * Rx(+π/2)
  return meshDefs.map(({ jointIndex, visualXyz = ZERO_XYZ, visualRpy = ZERO_RPY }) =>
    F.clone()
      .multiply(fkRobot[jointIndex])
      .multiply(jointTransform(visualXyz, visualRpy))
      .multiply(RxHalfPi)
  )
}

// Extract the revolute joint home angles from the joint definitions.
export function getDefaultAngles(definition: RobotDefinition): number[] {
  return definition.joints
    .filter(j => j.motion?.type === 'revolute')
    .map(j => j.motion!.value)
}

// ── Joint limits ───────────────────────────────────────────────────────────────

export const PANDA_JOINT_LIMITS: [number, number][] = [
  [-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973],
  [-3.0718, -0.0698], [-2.8973, 2.8973], [-0.0175, 3.7525], [-2.8973, 2.8973],
]

export const UR10_JOINT_LIMITS: [number, number][] = Array(6).fill([-2 * Math.PI, 2 * Math.PI])

export const ROBOT_JOINT_LIMITS: Record<RobotKey, [number, number][]> = {
  panda: PANDA_JOINT_LIMITS,
  ur10: UR10_JOINT_LIMITS,
}

// Index of the TCP joint in each robot's JOINTS array
export const ROBOT_TCP_JOINT_INDEX: Record<RobotKey, number> = {
  panda: 12,  // panda_grasptarget
  ur10: 7,    // tool0 (flange face, matches --gripper-link tool0 in Python/cuRobo)
}

// ── Robot-frame FK (no Three.js) ─────────────────────────────────────────────

function mat4Identity(): number[][] {
  return [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
}

function mat4Mul(A: number[][], B: number[][]): number[][] {
  const C: number[][] = [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]]
  for (let i = 0; i < 4; i++)
    for (let j = 0; j < 4; j++)
      for (let k = 0; k < 4; k++)
        C[i][j] += A[i][k] * B[k][j]
  return C
}

// Build a plain 4×4 transform from URDF <origin xyz rpy> plus optional joint
// motion. Rotation convention matches Three.js Euler 'XYZ': R = Rx·Ry·Rz.
// No Three.js dependency.
function rfJointTransform(xyz: [n,n,n], rpy: [n,n,n], motion?: JointMotion): number[][] {
  const ca = Math.cos(rpy[0]), sa = Math.sin(rpy[0])
  const cb = Math.cos(rpy[1]), sb = Math.sin(rpy[1])
  const cg = Math.cos(rpy[2]), sg = Math.sin(rpy[2])
  // Rx(rpy[0]) · Ry(rpy[1]) · Rz(rpy[2])
  const mat: number[][] = [
    [ cb*cg,             -cb*sg,             sb,    xyz[0]],
    [ ca*sg + sa*sb*cg,   ca*cg - sa*sb*sg, -sa*cb, xyz[1]],
    [ sa*sg - ca*sb*cg,   sa*cg + ca*sb*sg,  ca*cb, xyz[2]],
    [ 0,                  0,                 0,     1     ],
  ]
  if (!motion || motion.value === 0) return mat

  if (motion.type === 'revolute') {
    // Rodrigues' rotation formula
    const [nx, ny, nz] = motion.axis
    const c = Math.cos(motion.value), s = Math.sin(motion.value), t = 1 - c
    const rot: number[][] = [
      [t*nx*nx+c,    t*nx*ny-s*nz, t*nx*nz+s*ny, 0],
      [t*nx*ny+s*nz, t*ny*ny+c,    t*ny*nz-s*nx, 0],
      [t*nx*nz-s*ny, t*ny*nz+s*nx, t*nz*nz+c,    0],
      [0,            0,            0,             1],
    ]
    return mat4Mul(mat, rot)
  }

  // prismatic: translate along axis
  const T = mat4Identity()
  T[0][3] = motion.axis[0] * motion.value
  T[1][3] = motion.axis[1] * motion.value
  T[2][3] = motion.axis[2] * motion.value
  return mat4Mul(mat, T)
}

export interface LinkFK {
  position: [number, number, number]  // joint origin in robot world frame
  zAxis: [number, number, number]     // joint rotation axis in robot world frame
}

// Robot-frame FK using plain number[][] matrices. No Three.js dependency.
// Returns per-joint data for building a geometric Jacobian, plus the TCP pose.
export function computeRobotFrameFK(
  definition: RobotDefinition,
  qValues: number[],
  tcpJointIndex: number,
): { links: LinkFK[]; eePose: { position: [number, number, number]; rotation: number[][] } } {
  let qIdx = 0
  const worldMats: number[][][] = []

  for (const { xyz, rpy, parent, motion } of definition.joints) {
    let resolvedMotion = motion
    if (motion?.type === 'revolute') {
      resolvedMotion = { ...motion, value: qValues[qIdx] ?? motion.value }
      qIdx++
    }
    const local = rfJointTransform(xyz, rpy, resolvedMotion)
    worldMats.push(parent === -1 ? local : mat4Mul(worldMats[parent], local))
  }

  const links: LinkFK[] = definition.joints.map((joint, i) => {
    const m = worldMats[i]
    const position: [number, number, number] = [m[0][3], m[1][3], m[2][3]]

    // World-frame rotation axis: R_world * local_axis.
    // Rotation about an axis leaves the axis invariant, so using the full world
    // matrix (which includes the joint's own motion) is equivalent and correct.
    let zAxis: [number, number, number] = [m[0][2], m[1][2], m[2][2]] // z column fallback
    if (joint.motion?.type === 'revolute') {
      const ax = joint.motion.axis
      zAxis = [
        m[0][0]*ax[0] + m[0][1]*ax[1] + m[0][2]*ax[2],
        m[1][0]*ax[0] + m[1][1]*ax[1] + m[1][2]*ax[2],
        m[2][0]*ax[0] + m[2][1]*ax[1] + m[2][2]*ax[2],
      ]
    }
    return { position, zAxis }
  })

  const tcp = worldMats[tcpJointIndex]
  return {
    links,
    eePose: {
      position: [tcp[0][3], tcp[1][3], tcp[2][3]],
      rotation: [
        [tcp[0][0], tcp[0][1], tcp[0][2]],
        [tcp[1][0], tcp[1][1], tcp[1][2]],
        [tcp[2][0], tcp[2][1], tcp[2][2]],
      ],
    },
  }
}

// Normalize a robot name string to a RobotKey. Defaults to 'panda'.
export function normalizeRobotName(robotName?: string | number): RobotKey {
  const value = typeof robotName === 'string' ? robotName.toLowerCase() : String(robotName ?? '').toLowerCase()
  if (value.includes('ur10')) return 'ur10'
  return 'panda'
}

// Convert a scalar-last quaternion [qx, qy, qz, qw] to a 3×3 rotation matrix.
export function quaternionToMatrix(q: [number, number, number, number]): number[][] {
  const [qx, qy, qz, qw] = q
  return [
    [1 - 2*(qy*qy + qz*qz),  2*(qx*qy - qz*qw),      2*(qx*qz + qy*qw)     ],
    [2*(qx*qy + qz*qw),      1 - 2*(qx*qx + qz*qz),  2*(qy*qz - qx*qw)     ],
    [2*(qx*qz - qy*qw),      2*(qy*qz + qx*qw),       1 - 2*(qx*qx + qy*qy) ],
  ]
}
