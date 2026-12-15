import { useRef, useMemo, useEffect, useCallback } from 'react'
import { useThree, type ThreeEvent } from '@react-three/fiber'
import * as THREE from 'three'
import type { ReachabilityData } from '../lib/hdf5Reader'
import { sampleColormap, type ColormapName } from '../lib/colormaps'

export type VoxelMetric = 'reachability' | 'manipulability' | 'isotropy' | 'asada' | 'asada_isotropy' | 'gravity_margin' | 'gravity_asada'

interface Props {
  data: ReachabilityData
  metric: VoxelMetric
  threshold: number
  colormap: ColormapName
  opacity: number
  showZeroVoxels: boolean
  clipPlanes: THREE.Plane[]
  baseTransformMatrix?: THREE.Matrix4 | null
  /** Called with the flat voxel index when a voxel is clicked. Only fires when clipPlanes.length > 0. */
  onVoxelClick?: (flatIdx: number) => void
  /** Registers a canvas-level miss handler for tolerant near-click selection. */
  registerPointerMissedHandler?: (handler: ((event: MouseEvent) => void) | null) => void
  /** Flat voxel index to highlight with an outline box. */
  selectedFlatIdx?: number | null
}

// Scratch objects — reused across renders to avoid GC pressure
const _mat = new THREE.Matrix4()
const _col = new THREE.Color()
const _pickPos = new THREE.Vector3()
const _projectedPos = new THREE.Vector3()
const _cameraPos = new THREE.Vector3()

export default function ReachabilityVoxels({
  data,
  metric,
  threshold,
  colormap,
  opacity,
  showZeroVoxels,
  clipPlanes,
  baseTransformMatrix,
  onVoxelClick,
  registerPointerMissedHandler,
  selectedFlatIdx,
}: Props) {
  const meshRef = useRef<THREE.InstancedMesh>(null!)
  const { reachabilityIndex, manipulabilityIndex, isotropyIndex, asadaIndex, asadaIsotropyIndex, gravityMarginIndex, gravityAsadaIndex, voxelCenters, gridAttrs } = data
  const { gl, raycaster, camera, size } = useThree()
  const scalarValues =
    metric === 'manipulability'
      ? manipulabilityIndex
      : metric === 'isotropy'
        ? isotropyIndex
        : metric === 'asada'
          ? asadaIndex
          : metric === 'asada_isotropy'
            ? asadaIsotropyIndex
            : metric === 'gravity_margin'
              ? gravityMarginIndex
              : metric === 'gravity_asada'
                ? gravityAsadaIndex
                : reachabilityIndex

  // Three.js requires this flag on the renderer for per-material clipping planes
  useEffect(() => { gl.localClippingEnabled = true }, [gl])

  // ── Build sorted index arrays once per dataset / filter mode ─────────────
  // Indices of all visible candidate voxels, sorted by the selected metric descending.
  // This lets us control the visible set with a single mesh.count update:
  //   mesh.count = K  →  shows the K voxels with highest metric value (≥ threshold)
  const { sortedIndices, sortedValues, colorScaleMax } = useMemo(() => {
    const indices: number[] = []
    for (let i = 0; i < scalarValues.length; i++) {
      if (showZeroVoxels || scalarValues[i] > 0) indices.push(i)
    }
    indices.sort((a, b) => scalarValues[b] - scalarValues[a])
    const sortedValues = Float32Array.from(indices, (i) => scalarValues[i])
    return {
      sortedIndices: indices,
      sortedValues,
      colorScaleMax: sortedValues.length > 0 ? Math.max(sortedValues[0], 1e-9) : 1.0,
    }
  }, [scalarValues, showZeroVoxels])

  const maxCount = sortedIndices.length

  // ── Visible count for current threshold (binary search, O(log N)) ────────
  const visibleCount = useMemo(() => {
    // sortedValues is descending; find the first position where value drops below threshold
    let lo = 0, hi = sortedValues.length
    while (lo < hi) {
      const mid = (lo + hi) >> 1
      if (sortedValues[mid] >= threshold) lo = mid + 1
      else hi = mid
    }
    return lo
  }, [sortedValues, threshold])

  // ── Set instance matrices once per dataset ───────────────────────────────
  // Coordinate mapping: robot frame is Z-up; Three.js is Y-up.
  //   three(x, y, z) = robot(x, z, y)  [−90° rotation about X]
  useEffect(() => {
    const mesh = meshRef.current
    if (!mesh) return
    for (let j = 0; j < sortedIndices.length; j++) {
      const i = sortedIndices[j]
      _mat.setPosition(
        voxelCenters[i * 3 + 0],   // robot x → three x
        voxelCenters[i * 3 + 2],   // robot z → three y (up)
        voxelCenters[i * 3 + 1],   // robot y → three z
      )
      mesh.setMatrixAt(j, _mat)
    }
    mesh.instanceMatrix.needsUpdate = true
  }, [sortedIndices, voxelCenters])

  // ── Update instance colours when dataset or colormap changes ─────────────
  useEffect(() => {
    const mesh = meshRef.current
    if (!mesh) return
    for (let j = 0; j < sortedIndices.length; j++) {
      const normalizedValue = Math.min(sortedValues[j] / colorScaleMax, 1)
      const [r, g, b] = sampleColormap(colormap, normalizedValue)
      _col.setRGB(r, g, b)
      mesh.setColorAt(j, _col)
    }
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true
  }, [sortedIndices, sortedValues, colorScaleMax, colormap])

  // ── Apply threshold by slicing the visible count ─────────────────────────
  useEffect(() => {
    const mesh = meshRef.current
    if (!mesh) return
    mesh.count = visibleCount
    mesh.instanceMatrix.needsUpdate = true
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true
  }, [visibleCount])

  const pickNearbyVisibleVoxel = useCallback((offsetX: number, offsetY: number): number | null => {
    if (clipPlanes.length === 0 || visibleCount === 0) return null

    const pickRadiusPx = Math.max(48, Math.min(size.width, size.height) * 0.05)
    let bestFlatIdx: number | null = null
    let bestDist2 = Infinity
    let bestCameraDist2 = Infinity

    camera.getWorldPosition(_cameraPos)

    for (let j = 0; j < visibleCount; j++) {
      const flatIdx = sortedIndices[j]
      if (flatIdx === undefined) continue

      _pickPos.set(
        voxelCenters[flatIdx * 3 + 0],
        voxelCenters[flatIdx * 3 + 2],
        voxelCenters[flatIdx * 3 + 1],
      )
      if (baseTransformMatrix) _pickPos.applyMatrix4(baseTransformMatrix)
      if (!clipPlanes.every(plane => plane.distanceToPoint(_pickPos) >= 0)) continue

      _projectedPos.copy(_pickPos).project(camera)
      if (!Number.isFinite(_projectedPos.x) || !Number.isFinite(_projectedPos.y) || !Number.isFinite(_projectedPos.z)) continue
      if (_projectedPos.z < -1 || _projectedPos.z > 1) continue

      const screenX = (_projectedPos.x * 0.5 + 0.5) * size.width
      const screenY = (-_projectedPos.y * 0.5 + 0.5) * size.height
      const dx = screenX - offsetX
      const dy = screenY - offsetY
      const dist2 = dx * dx + dy * dy
      const cameraDist2 = _cameraPos.distanceToSquared(_pickPos)

      if (dist2 < bestDist2 || (dist2 === bestDist2 && cameraDist2 < bestCameraDist2)) {
        bestFlatIdx = flatIdx
        bestDist2 = dist2
        bestCameraDist2 = cameraDist2
      }
    }

    return bestDist2 <= pickRadiusPx * pickRadiusPx ? bestFlatIdx : null
  }, [clipPlanes, visibleCount, size.width, size.height, camera, sortedIndices, voxelCenters, baseTransformMatrix])

  const handlePointerDown = useCallback((e: ThreeEvent<PointerEvent>) => {
    if (!onVoxelClick || clipPlanes.length === 0) return
    e.stopPropagation()

    const nearbyFlatIdx = pickNearbyVisibleVoxel(e.nativeEvent.offsetX, e.nativeEvent.offsetY)
    if (nearbyFlatIdx != null) {
      onVoxelClick(nearbyFlatIdx)
      return
    }

    const mesh = meshRef.current
    if (!mesh) return

    // e.intersections only contains the closest few hits from r3f's event
    // system — not all instances. With dense voxels (e.g. 25mm), many hidden
    // voxels stack between the camera and the visible cut surface, so the
    // visible voxel is often beyond what e.intersections covers.
    // Call intersectObject directly to get the full ordered list.
    const hits: THREE.Intersection[] = []
    raycaster.intersectObject(mesh, false, hits)

    for (const hit of hits) {
      if (hit.instanceId === undefined) continue
      const flatIdx = sortedIndices[hit.instanceId]
      if (flatIdx === undefined) continue

      // Voxel center in Three.js world frame (robot x,z,y → three x,y,z)
      _pickPos.set(
        voxelCenters[flatIdx * 3 + 0],
        voxelCenters[flatIdx * 3 + 2],
        voxelCenters[flatIdx * 3 + 1],
      )
      if (baseTransformMatrix) _pickPos.applyMatrix4(baseTransformMatrix)
      if (!clipPlanes.every(plane => plane.distanceToPoint(_pickPos) >= 0)) continue

      onVoxelClick(flatIdx)
      return
    }
  }, [onVoxelClick, clipPlanes, sortedIndices, voxelCenters, baseTransformMatrix, raycaster, pickNearbyVisibleVoxel])

  const handlePointerMissed = useCallback((event: MouseEvent) => {
    if (!onVoxelClick || clipPlanes.length === 0) return
    const nearbyFlatIdx = pickNearbyVisibleVoxel(event.offsetX, event.offsetY)
    if (nearbyFlatIdx != null) onVoxelClick(nearbyFlatIdx)
  }, [onVoxelClick, clipPlanes, pickNearbyVisibleVoxel])

  useEffect(() => {
    if (!registerPointerMissedHandler) return
    registerPointerMissedHandler(handlePointerMissed)
    return () => registerPointerMissedHandler(null)
  }, [registerPointerMissedHandler, handlePointerMissed])

  if (maxCount === 0) return null

  const groupProps = baseTransformMatrix
    ? { matrixAutoUpdate: false as const, matrix: baseTransformMatrix }
    : {}

  // Highlight box position for selected voxel (robot frame → Three.js: swap Y and Z)
  const highlightPos = selectedFlatIdx != null
    ? [
        voxelCenters[selectedFlatIdx * 3 + 0],
        voxelCenters[selectedFlatIdx * 3 + 2],
        voxelCenters[selectedFlatIdx * 3 + 1],
      ] as [number, number, number]
    : null

  return (
    <group {...groupProps}>
      {/* key=maxCount forces a remount (and buffer reallocation) when the dataset changes */}
      <instancedMesh
        key={maxCount}
        ref={meshRef}
        args={[undefined, undefined, maxCount]}
        onPointerDown={handlePointerDown}>
        <boxGeometry args={[gridAttrs.delta, gridAttrs.delta, gridAttrs.delta]} />
        <meshStandardMaterial
          clippingPlanes={clipPlanes}
          transparent={opacity < 0.99}
          opacity={opacity}
          depthWrite
        />
      </instancedMesh>
      {highlightPos && (
        <mesh position={highlightPos}>
          <boxGeometry args={[gridAttrs.delta * 1.05, gridAttrs.delta * 1.05, gridAttrs.delta * 1.05]} />
          <meshBasicMaterial color="#ffffff" wireframe />
        </mesh>
      )}
    </group>
  )
}
