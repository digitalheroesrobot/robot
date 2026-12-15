import { Suspense, useMemo, useEffect, useRef, forwardRef } from 'react'
import * as THREE from 'three'
import { useLoader, useFrame } from '@react-three/fiber'
import { ColladaLoader } from 'three-stdlib'
import {
  type RobotKey,
  PANDA_MESH_DEFS,
  UR10_MESH_DEFS,
  ROBOT_DEFINITIONS,
  computeLinkMatrices,
  getDefaultAngles,
  normalizeRobotName,
} from '../lib/robotKinematics'

// ── Animation utilities ────────────────────────────────────────────────────────

const ANIM_DURATION_MS = 300

// Wrap angle to [-π, π].
function normalizeAngle(a: number): number {
  const twoPi = 2 * Math.PI
  return a - twoPi * Math.floor((a + Math.PI) / twoPi)
}

// Per-joint shortest-arc delta: normalizes (to - from) to [-π, π].
function shortestPath(from: number[], to: number[]): number[] {
  return from.map((f, i) => normalizeAngle((to[i] ?? f) - f))
}

// Cubic ease-in-out.
function easeInOut(t: number): number {
  return t < 0.5 ? 2 * t * t : -1 + (4 - 2 * t) * t
}

// ──────────────────────────────────────────────────────────────────────────────

const ROBOT_MESH_URLS: Record<RobotKey, string[]> = {
  panda: PANDA_MESH_DEFS.map(({ url }) => url),
  ur10: UR10_MESH_DEFS.map(({ url }) => url),
}

// ──────────────────────────────────────────────────────────────────────────────

interface LinkMeshProps {
  url: string
  opacity: number
}

function cloneMaterial(material: THREE.Material): THREE.Material {
  const clone = material.clone()
  clone.userData = {
    ...clone.userData,
    baseOpacity: material.opacity,
    baseTransparent: material.transparent,
    baseDepthWrite: material.depthWrite,
  }
  return clone
}

function cloneMeshMaterials(material: THREE.Material | THREE.Material[]) {
  return Array.isArray(material)
    ? material.map((entry) => cloneMaterial(entry))
    : cloneMaterial(material)
}

function updateMeshMaterials(
  material: THREE.Material | THREE.Material[],
  opacity: number
): void {
  const materials = Array.isArray(material) ? material : [material]
  for (const mat of materials) {
    const baseOpacity =
      typeof mat.userData.baseOpacity === 'number' ? mat.userData.baseOpacity : 1
    const baseTransparent = mat.userData.baseTransparent === true
    const baseDepthWrite =
      typeof mat.userData.baseDepthWrite === 'boolean' ? mat.userData.baseDepthWrite : true
    const effectiveOpacity = baseOpacity * opacity

    mat.opacity = effectiveOpacity
    mat.transparent = baseTransparent || effectiveOpacity < 0.999
    mat.depthWrite = baseDepthWrite && effectiveOpacity >= 0.999
    mat.needsUpdate = true
  }
}

// LinkMesh exposes its THREE.Group via ref so RobotModel can update the matrix
// directly during animation without going through React props.
const LinkMesh = forwardRef<THREE.Group, LinkMeshProps>(
  function LinkMesh({ url, opacity }, ref) {
    const collada = useLoader(ColladaLoader, url)

    // Clone mesh scene once per loaded file and preserve the embedded COLLADA
    // materials so the Panda's source colors survive in the web view.
    const scene = useMemo(() => {
      const clone = collada.scene.clone(true)
      clone.traverse((obj) => {
        const mesh = obj as THREE.Mesh
        if (!mesh.isMesh) return
        mesh.material = cloneMeshMaterials(mesh.material)
      })
      return clone
    }, [collada])

    // Update opacity in-place to avoid re-cloning on every slider drag.
    useEffect(() => {
      scene.traverse((obj) => {
        const mesh = obj as THREE.Mesh
        if (!mesh.isMesh) return
        updateMeshMaterials(mesh.material, opacity)
      })
    }, [scene, opacity])

    return (
      <group ref={ref} matrixAutoUpdate={false}>
        <primitive object={scene} />
      </group>
    )
  }
)

// ──────────────────────────────────────────────────────────────────────────────

interface RobotModelProps {
  visible: boolean
  opacity: number
  robotName?: string | number
  baseTransformMatrix?: THREE.Matrix4 | null
  /** Joint angles to use for FK. Defaults to the robot's home pose when omitted. */
  jointAngles?: number[]
}

export default function RobotModel({ visible, opacity, robotName, baseTransformMatrix, jointAngles }: RobotModelProps) {
  const robotKey = normalizeRobotName(robotName)
  const definition = ROBOT_DEFINITIONS[robotKey]
  const meshUrls = ROBOT_MESH_URLS[robotKey]

  const homeAngles = useMemo(() => getDefaultAngles(definition), [definition])

  // Animation state — all refs to avoid triggering re-renders each frame.
  const currentAnglesRef = useRef<number[]>([...homeAngles])
  const animFromRef = useRef<number[]>([...homeAngles])
  const animToRef = useRef<number[]>([...(jointAngles ?? homeAngles)])
  const animProgressRef = useRef<number>(1) // 1 = no animation in progress
  const groupRefs = useRef<(THREE.Group | null)[]>([])

  // When jointAngles changes, start a smooth animation from the currently
  // displayed pose to the new target.
  useEffect(() => {
    animFromRef.current = [...currentAnglesRef.current]
    animToRef.current = [...(jointAngles ?? homeAngles)]
    animProgressRef.current = 0
  }, [jointAngles, homeAngles])

  // Per-frame animation: interpolate joint angles and push matrices directly
  // to the Three.js group objects (bypassing React prop updates).
  useFrame((_, delta) => {
    if (animProgressRef.current >= 1) return
    animProgressRef.current = Math.min(1, animProgressRef.current + (delta * 1000) / ANIM_DURATION_MS)
    const t = easeInOut(animProgressRef.current)
    const deltas = shortestPath(animFromRef.current, animToRef.current)
    const interpolated = animFromRef.current.map((from, i) => from + deltas[i] * t)
    currentAnglesRef.current = interpolated
    const matrices = computeLinkMatrices(definition, interpolated)
    groupRefs.current.forEach((group, i) => {
      if (group && matrices[i]) group.matrix.copy(matrices[i])
    })
  })

  // Stable callback refs (one per mesh slot, recreated only on robot change).
  // Called by React when a LinkMesh group mounts (e.g. after Suspense resolves),
  // immediately stamping the correct matrix so the first rendered frame is right.
  const refCallbacks = useMemo(
    () => meshUrls.map((_, i) => (el: THREE.Group | null) => {
      groupRefs.current[i] = el
      if (el) {
        const angles = animProgressRef.current < 1
          ? currentAnglesRef.current
          : animToRef.current
        const matrices = computeLinkMatrices(definition, angles)
        if (matrices[i]) el.matrix.copy(matrices[i])
      }
    }),
    // meshUrls and definition are both stable per robotKey; recreate only on robot switch.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [robotKey],
  )

  if (!visible) return null
  const groupProps = baseTransformMatrix
    ? { matrixAutoUpdate: false as const, matrix: baseTransformMatrix }
    : {}
  return (
    <group {...groupProps}>
      <Suspense fallback={null}>
        {meshUrls.map((url, i) => (
          <LinkMesh
            key={`${robotKey}:${url}:${i}`}
            ref={refCallbacks[i]}
            url={url}
            opacity={opacity}
          />
        ))}
      </Suspense>
    </group>
  )
}
