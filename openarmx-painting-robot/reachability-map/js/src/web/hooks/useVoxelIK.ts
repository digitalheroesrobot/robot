import { useState, useEffect } from 'react'
import { solveIK } from '../lib/ik'
import {
  normalizeRobotName,
  quaternionToMatrix,
  getDefaultAngles,
  ROBOT_DEFINITIONS,
  ROBOT_JOINT_LIMITS,
  ROBOT_TCP_JOINT_INDEX,
} from '../lib/robotKinematics'
import type { ReachabilityData } from '../lib/hdf5Reader'

export interface VoxelIKResult {
  poses: Float32Array[]
  computing: boolean
}

export function useVoxelIK(
  flatIdx: number | null,
  data: ReachabilityData | null,
  robotName: string | number | undefined,
): VoxelIKResult {
  const [poses, setPoses] = useState<Float32Array[]>([])
  const [computing, setComputing] = useState(false)

  useEffect(() => {
    // Always reset first — clears stale poses when data or flatIdx changes.
    setPoses([])
    setComputing(false)

    if (flatIdx === null || data === null) return

    let cancelled = false
    setComputing(true)

    const robotKey = normalizeRobotName(robotName)
    const definition = ROBOT_DEFINITIONS[robotKey]
    const limits = ROBOT_JOINT_LIMITS[robotKey]
    const tcpIdx = ROBOT_TCP_JOINT_INDEX[robotKey]
    const homeQ = getDefaultAngles(definition)

    const voxelCenter: [number, number, number] = [
      data.voxelCenters[flatIdx * 3],
      data.voxelCenters[flatIdx * 3 + 1],
      data.voxelCenters[flatIdx * 3 + 2],
    ]

    const N = data.orientations.length / 4
    const result: Float32Array[] = []
    let seedQ = homeQ
    for (let i = 0; i < N; i++) {
      const q: [number, number, number, number] = [
        data.orientations[i * 4],
        data.orientations[i * 4 + 1],
        data.orientations[i * 4 + 2],
        data.orientations[i * 4 + 3],
      ]
      const R = quaternionToMatrix(q)
      const sol = solveIK(definition, limits, tcpIdx, voxelCenter, R, seedQ)
      if (sol !== null) {
        result.push(Float32Array.from(sol))
        seedQ = sol  // warm-start: next orientation seeds from this solution
      }
    }

    if (!cancelled) {
      setPoses(result)
      setComputing(false)
    }

    return () => { cancelled = true }
  }, [flatIdx, data, robotName])

  return { poses, computing }
}
