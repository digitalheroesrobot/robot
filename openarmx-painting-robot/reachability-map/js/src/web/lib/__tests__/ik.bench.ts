import { bench, describe } from 'vitest'
import { solveIK } from '../ik'
import {
  computeRobotFrameFK,
  getDefaultAngles,
  ROBOT_DEFINITIONS,
  ROBOT_JOINT_LIMITS,
  ROBOT_TCP_JOINT_INDEX,
} from '../robotKinematics'

const PI = Math.PI

// Pre-compute reachable targets by running FK on known configs.
// Bench loop cycles through these, solving from homeQ each time —
// measures cold-start IK cost, not warm-start.

function makeTargets(
  robotKey: 'panda' | 'ur10',
  configs: number[][],
): { position: [number, number, number]; rotation: number[][] }[] {
  const def = ROBOT_DEFINITIONS[robotKey]
  const tcpIdx = ROBOT_TCP_JOINT_INDEX[robotKey]
  return configs.map(q => computeRobotFrameFK(def, q, tcpIdx).eePose)
}

const pandaTargets = makeTargets('panda', [
  [0,    -0.3,  0,   -2.2,  0,   2.0, PI / 4],
  [0.5,  -0.5,  0.3, -1.5,  0.2, 1.8, 0.5],
  [-0.3, -1.0,  0.5, -2.0, -0.4, 2.5, 1.0],
  [0.8,  -0.8, -0.5, -1.8,  0.6, 1.5, -0.5],
  [0.3,  -0.6,  0.8, -1.2,  0.5, 2.2, 0.0],
  [-0.6, -0.4, -0.3, -2.5, -0.3, 1.2, 1.2],
])

const ur10Targets = makeTargets('ur10', [
  [0,    -PI / 2,  PI / 2, -PI / 2, -PI / 2, 0],
  [0,     0,       0,       0,       0,       0],
  [0.5,  -1.0,     1.2,    -0.8,     0.3,     0.5],
  [-0.5, -0.8,     1.5,    -1.2,    -0.5,     1.0],
  [1.0,  -1.2,     0.8,    -0.6,     0.8,    -0.5],
  [-1.0, -0.5,     2.0,    -1.5,    -1.0,     0.8],
])

// Helpers to cycle targets without allocating on each iteration
let pandaIdx = 0
let ur10Idx = 0

const pandaDef = ROBOT_DEFINITIONS['panda']
const pandaLimits = ROBOT_JOINT_LIMITS['panda']
const pandaTcp = ROBOT_TCP_JOINT_INDEX['panda']
const pandaHome = getDefaultAngles(pandaDef)

const ur10Def = ROBOT_DEFINITIONS['ur10']
const ur10Limits = ROBOT_JOINT_LIMITS['ur10']
const ur10Tcp = ROBOT_TCP_JOINT_INDEX['ur10']
const ur10Home = getDefaultAngles(ur10Def)

describe('IK throughput (solves / second)', () => {
  bench('Panda 7-DOF', () => {
    const t = pandaTargets[pandaIdx++ % pandaTargets.length]
    solveIK(pandaDef, pandaLimits, pandaTcp, t.position, t.rotation, pandaHome)
  })

  bench('UR10 6-DOF', () => {
    const t = ur10Targets[ur10Idx++ % ur10Targets.length]
    solveIK(ur10Def, ur10Limits, ur10Tcp, t.position, t.rotation, ur10Home)
  })
})
