import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { useControls, LevaPanel, useCreateStore } from 'leva'
import { useHdf5 } from './hooks/useHdf5'
import { useVoxelIK } from './hooks/useVoxelIK'
import Viewport from './components/Viewport'
import ReachabilityVoxels, { type VoxelMetric } from './components/ReachabilityVoxels'
import ClipPlaneWidget from './components/ClipPlaneWidget'
import { COLORMAP_NAMES, type ColormapName } from './lib/colormaps'
import RobotModel from './components/RobotModel'

// Initial clip plane: horizontal at origin, normal up (+Y in Three.js = +Z robot).
// Clips nothing by default since the robot workspace is above y = 0.
const INITIAL_PLANE = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0)
const CLIP_MODE_OPTIONS = ['Off', 'Axis sliders', 'Free plane'] as const
const METRIC_OPTIONS: Array<{ value: VoxelMetric; label: string }> = [
  { value: 'reachability', label: 'Reachability' },
  { value: 'manipulability', label: 'Manipulability' },
  { value: 'isotropy', label: 'Isotropy' },
  { value: 'asada', label: 'Asada Index' },
  { value: 'asada_isotropy', label: 'Asada Isotropy' },
  { value: 'gravity_margin', label: 'Gravity Margin' },
  { value: 'gravity_asada', label: 'Gravity-Comp. Asada' },
]
const DATASET_OPTIONS = [
  { fileName: 'panda_25.h5', label: 'Panda 25mm voxels' },
  { fileName: 'panda_100.h5', label: 'Panda 100mm voxels' },
  { fileName: 'ur10_25.h5', label: 'UR10e 25mm voxels' },
  { fileName: 'ur10_100.h5', label: 'UR10e 100mm voxels' },
] as const
const DEFAULT_DATASET = 'panda_100.h5'
type ClipMode = typeof CLIP_MODE_OPTIONS[number]
type DatasetFileName = typeof DATASET_OPTIONS[number]['fileName']

function datasetUrl(fileName: DatasetFileName): string {
  return `${import.meta.env.BASE_URL}data/${fileName}`
}

function thresholdStepForMax(maxValue: number): number {
  if (maxValue <= 0) return 0.001
  return Math.max(Number((maxValue / 100).toPrecision(2)), 0.0001)
}

function solverLabel(attrs: Record<string, string | number>): string {
  const directLabel = attrs['solver_label']
  if (typeof directLabel === 'string' && directLabel.length > 0) {
    return directLabel
  }

  const solver = attrs['ik_solver']
  const backend = attrs['ik_backend']
  if (typeof solver === 'string' && solver.length > 0 && typeof backend === 'string' && backend.length > 0) {
    return `${solver} (${backend})`
  }

  if (typeof solver === 'string' && solver.length > 0) {
    return `${solver} (legacy metadata)`
  }

  return 'metadata unavailable'
}

export default function App() {
  const [selectedDataset, setSelectedDataset] = useState<DatasetFileName | 'custom'>(DEFAULT_DATASET)
  const [source, setSource] = useState<File | string | null>(
    datasetUrl(DEFAULT_DATASET)
  )
  const [metric, setMetric] = useState<VoxelMetric>('reachability')
  const [clipMode, setClipMode] = useState<ClipMode>('Off')
  const [axisClip, setAxisClip] = useState({ x: 3.0, y: 3.0, z: 3.0 })
  const [flipPlane, setFlipPlane] = useState(false)
  const [selectVoxels, setSelectVoxels] = useState(true)
  const [clipPanelVersion, setClipPanelVersion] = useState(0)
  const robotStore = useCreateStore()
  const clipStore = useCreateStore()
  const displayStore = useCreateStore()
  const { data, loading, error } = useHdf5(source)
  const pointerMissHandlerRef = useRef<((event: MouseEvent) => void) | null>(null)

  // ── Pose playback state ────────────────────────────────────────────────────
  const [selectedFlatIdx, setSelectedFlatIdx] = useState<number | null>(null)

  // Reset selected voxel when a new file is loaded
  useEffect(() => { setSelectedFlatIdx(null) }, [data])

  const { poses: activePoses, computing: ikComputing } = useVoxelIK(
    selectedFlatIdx,
    data,
    data?.attrs['robot_name'],
  )
  const [poseIndex, setPoseIndex] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [posesPerSecond, setPosesPerSecond] = useState(2)

  const activeJointAngles = activePoses.length > 0
    ? Array.from(activePoses[poseIndex])
    : undefined

  useEffect(() => { setPoseIndex(0); setPlaying(false) }, [activePoses])

  useEffect(() => {
    if (!playing || activePoses.length === 0) return
    const id = setInterval(() => {
      setPoseIndex(i => (i + 1) % activePoses.length)
    }, 1000 / posesPerSecond)
    return () => clearInterval(id)
  }, [playing, activePoses.length, posesPerSecond])

  const handleVoxelClick = useCallback((flatIdx: number) => {
    setSelectedFlatIdx(flatIdx)
  }, [])

  const handleExitFocusMode = useCallback(() => {
    setSelectedFlatIdx(null)
  }, [])

  const handlePosePrev = useCallback(() => {
    setPlaying(false)
    setPoseIndex(i => (i - 1 + activePoses.length) % activePoses.length)
  }, [activePoses.length])

  const handlePoseNext = useCallback(() => {
    setPlaying(false)
    setPoseIndex(i => (i + 1) % activePoses.length)
  }, [activePoses.length])

  const handleDatasetChange = useCallback((fileName: DatasetFileName) => {
    setSelectedDataset(fileName)
    setSource(datasetUrl(fileName))
  }, [])

  const registerPointerMissedHandler = useCallback((handler: ((event: MouseEvent) => void) | null) => {
    pointerMissHandlerRef.current = handler
  }, [])

  // Build base-to-world transform in Three.js frame from HDF5 attrs.
  // Coordinate mapping: robot(x,y,z) → three(x,z,y)  [F swaps Y and Z]
  // R_three = F * R_robot * F;  t_three = F * t_robot = (tx, tz, ty)
  const baseTransformMatrix = useMemo(() => {
    const rot = data?.baseRotationDeg ?? null
    const trans = data?.baseTranslationM ?? null
    if (rot === null && trans === null) return null
    const F = new THREE.Matrix4().set(
      1, 0, 0, 0,
      0, 0, 1, 0,
      0, 1, 0, 0,
      0, 0, 0, 1,
    )
    let M = new THREE.Matrix4()
    if (rot !== null) {
      const toRad = Math.PI / 180
      const R_robot = new THREE.Matrix4().makeRotationFromEuler(
        new THREE.Euler(rot[0] * toRad, rot[1] * toRad, rot[2] * toRad, 'XYZ')
      )
      M = F.clone().multiply(R_robot).multiply(F)
    }
    if (trans !== null) {
      M.setPosition(trans[0], trans[2], trans[1])
    }
    return M
  }, [data?.baseRotationDeg, data?.baseTranslationM])

  const { showRobot, robotOpacity } = useControls(
    {
      showRobot:    { value: true,  label: 'Show robot' },
      robotOpacity: { value: 0.4, min: 0.05, max: 1.0, step: 0.01, label: 'Opacity' },
    },
    { store: robotStore }
  )

  useControls(
    () => {
      const controls: any = {
        clipMode: {
          value: clipMode,
          options: CLIP_MODE_OPTIONS as unknown as string[],
          label: 'Mode',
          onChange: (value: string) => setClipMode(value as ClipMode),
        },
        selectVoxels: {
          value: selectVoxels,
          label: 'Select voxels',
          onChange: (value: boolean) => setSelectVoxels(value),
        },
      }

      if (clipMode === 'Axis sliders') {
        controls.clipX = {
          value: axisClip.x,
          min: -3.0,
          max: 3.0,
          step: 0.01,
          label: 'X cut',
          onChange: (value: number) => setAxisClip((current) => ({ ...current, x: value })),
        }
        controls.clipY = {
          value: axisClip.y,
          min: -3.0,
          max: 3.0,
          step: 0.01,
          label: 'Y cut',
          onChange: (value: number) => setAxisClip((current) => ({ ...current, y: value })),
        }
        controls.clipZ = {
          value: axisClip.z,
          min: -3.0,
          max: 3.0,
          step: 0.01,
          label: 'Z cut',
          onChange: (value: number) => setAxisClip((current) => ({ ...current, z: value })),
        }
      } else if (clipMode === 'Free plane') {
        controls.flipPlane = {
          value: flipPlane,
          label: 'Flip',
          onChange: (value: boolean) => setFlipPlane(value),
        }
      }

      return controls
    },
    { store: clipStore },
    [clipMode, axisClip.x, axisClip.y, axisClip.z, flipPlane, selectVoxels]
  )

  // Plane state managed by the 3D widget (updated via drag)
  const [freePlane, setFreePlane] = useState<THREE.Plane>(() => INITIAL_PLANE.clone())

  // Coordinate mapping for axis mode (robot frame → Three.js world):
  //   three(x,y,z) = robot(x, z, y)
  //   clip robot.x ≤ V  →  plane normal(-1, 0, 0), const V
  //   clip robot.y ≤ V  →  three.z = robot.y  →  normal(0, 0, -1), const V
  //   clip robot.z ≤ V  →  three.y = robot.z  →  normal(0, -1, 0), const V
  const clipPlanes = useMemo<THREE.Plane[]>(() => {
    if (clipMode === 'Axis sliders') {
      return [
        new THREE.Plane(new THREE.Vector3(-1,  0,  0), axisClip.x),
        new THREE.Plane(new THREE.Vector3( 0,  0, -1), axisClip.y),
        new THREE.Plane(new THREE.Vector3( 0, -1,  0), axisClip.z),
      ]
    }
    if (clipMode === 'Free plane') {
      return [
        flipPlane
          ? new THREE.Plane(freePlane.normal.clone().negate(), -freePlane.constant)
          : freePlane,
      ]
    }
    return []
  }, [clipMode, axisClip.x, axisClip.y, axisClip.z, freePlane, flipPlane])

  const metricValues = data
    ? metric === 'manipulability'
      ? data.manipulabilityIndex
      : metric === 'isotropy'
        ? data.isotropyIndex
        : metric === 'asada'
          ? data.asadaIndex
          : metric === 'asada_isotropy'
            ? data.asadaIsotropyIndex
            : metric === 'gravity_margin'
              ? data.gravityMarginIndex
              : metric === 'gravity_asada'
                ? data.gravityAsadaIndex
                : data.reachabilityIndex
    : null

  const stats = data
    ? (() => {
        const values = metricValues!
        let min = Infinity
        let max = -Infinity
        let nonzero = 0
        let nonzeroMin = Infinity
        for (let i = 0; i < values.length; i++) {
          if (values[i] < min) min = values[i]
          if (values[i] > max) max = values[i]
          if (values[i] > 0) {
            nonzero++
            if (values[i] < nonzeroMin) nonzeroMin = values[i]
          }
        }
        return {
          min: Number.isFinite(min) ? min : 0,
          max: Number.isFinite(max) ? max : 0,
          nonzero,
          nonzeroMin: Number.isFinite(nonzeroMin) ? nonzeroMin : 0,
          total: values.length,
        }
      })()
    : null

  const isIsotropyLike = metric === 'isotropy' || metric === 'asada_isotropy' || metric === 'gravity_margin'
  const isUnbounded = metric === 'manipulability' || metric === 'asada' || metric === 'gravity_asada'

  const isotropyThresholdMin = isIsotropyLike
    ? (stats?.nonzero ?? 0) > 0
      ? stats?.nonzeroMin ?? 0
      : 0
    : 0
  const isotropyThresholdMax = isIsotropyLike
    ? Math.max(stats?.max ?? 0, isotropyThresholdMin)
    : 1.0
  const thresholdMax = isUnbounded
    ? Math.max(stats?.max ?? 0, 0)
    : 1.0
  const thresholdStep = isUnbounded
    ? thresholdStepForMax(thresholdMax)
    : 0.01

  const [{ threshold, colormap, opacity, showZeroVoxels }, setDisplay] = useControls(
    () => ({
      threshold: { value: 0.0, min: 0.0, max: thresholdMax || 1.0, step: thresholdStep, label: 'Threshold' },
      colormap: { options: COLORMAP_NAMES as unknown as string[], label: 'Colormap' },
      opacity: { value: 0.8, min: 0.1, max: 1.0, step: 0.01, label: 'Opacity' },
      showZeroVoxels: { value: false, label: 'Show 0 voxels' },
    }),
    { store: displayStore },
    [thresholdMax, thresholdStep]
  )
  const focusMode = selectedFlatIdx !== null
  const effectiveRobotOpacity = focusMode ? 1.0 : robotOpacity
  const effectiveVoxelOpacity = focusMode ? 0.15 : opacity

  const effectiveThreshold = isIsotropyLike
    ? isotropyThresholdMin + threshold * (isotropyThresholdMax - isotropyThresholdMin)
    : threshold

  useEffect(() => {
    setClipPanelVersion((version) => version + 1)
  }, [clipMode])

  useEffect(() => {
    const clampedThreshold = Math.min(threshold, thresholdMax)
    if (clampedThreshold !== threshold) {
      setDisplay({ threshold: clampedThreshold })
    }
  }, [threshold, thresholdMax, setDisplay])

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-gray-950 text-white">
      <div className="pointer-events-none fixed right-3 top-3 z-[1000] flex w-[280px] flex-col gap-2">
        <div className="pointer-events-auto">
          <LevaPanel
            store={robotStore}
            fill
            titleBar={{ title: 'Robot', drag: false, filter: false }}
          />
        </div>
        <div className="pointer-events-auto">
          <LevaPanel
            key={`clip-panel-${clipMode}-${clipPanelVersion}`}
            store={clipStore}
            fill
            titleBar={{ title: 'Clip', drag: false, filter: false }}
          />
        </div>
        <div className="pointer-events-auto">
          <LevaPanel
            store={displayStore}
            fill
            titleBar={{ title: 'Display', drag: false, filter: false }}
          />
        </div>
      </div>

      {/* Sidebar */}
      <aside className="w-64 flex-shrink-0 flex flex-col gap-4 p-4 bg-gray-950 border-r border-gray-800 overflow-y-auto">
        <h1 className="text-lg font-semibold tracking-tight">Robot Workspace Metrics Explorer</h1>

        <label className="block text-xs text-gray-300">
          <span className="mb-1 block font-medium tracking-wide text-gray-200">Dataset</span>
          <select
            value={selectedDataset}
            onChange={(e) => {
              if (e.target.value !== 'custom') handleDatasetChange(e.target.value as DatasetFileName)
            }}
            className="w-full rounded border border-gray-700 bg-gray-900 px-2 py-1.5 text-sm text-white outline-none transition-colors hover:border-gray-500 focus:border-gray-400"
          >
            {selectedDataset === 'custom' && (
              <option value="custom">Custom file</option>
            )}
            {DATASET_OPTIONS.map((option) => (
              <option key={option.fileName} value={option.fileName}>
                {option.label}
              </option>
            ))}
          </select>
        </label>

        <div className="flex items-start gap-2">
          <label className="flex-1 cursor-pointer rounded border border-gray-600 px-3 py-1.5 text-sm text-center hover:border-gray-400 transition-colors">
            Load HDF5
            <input
              type="file"
              accept=".h5,.hdf5"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0] ?? null
                setSource(file)
                if (file) setSelectedDataset('custom')
                e.target.value = ''
              }}
            />
          </label>
          <div className="group relative">
            <button
              type="button"
              aria-label="Help for loading HDF5 files"
              className="flex h-[34px] w-[34px] items-center justify-center rounded border border-gray-600 text-sm font-semibold text-gray-200 transition-colors hover:border-gray-400 focus:border-gray-400 focus:outline-none"
            >
              ?
            </button>
            <div className="pointer-events-none absolute right-0 top-full z-20 mt-2 w-56 rounded border border-gray-700 bg-gray-900 p-3 text-xs leading-5 text-gray-300 opacity-0 shadow-lg transition-opacity group-hover:pointer-events-auto group-hover:opacity-100 group-focus-within:pointer-events-auto group-focus-within:opacity-100">
              To generate your own HDF5 file, use the repo at{' '}
              <a
                href="https://github.com/mochan-b/reachability-map"
                target="_blank"
                rel="noreferrer"
                className="text-gray-100 underline decoration-gray-500 underline-offset-2 hover:decoration-gray-200"
              >
                github.com/mochan-b/reachability-map
              </a>
              .
            </div>
          </div>
        </div>
        {source instanceof File && (
          <p className="text-gray-400 text-xs">Using uploaded file: {source.name}</p>
        )}

        {loading && <p className="text-gray-400 text-xs">Loading…</p>}
        {error   && <p className="text-red-400 text-xs">Error: {error}</p>}

        {data && stats && (
          <div className="space-y-3">
            <label className="block text-xs text-gray-300">
              <span className="mb-1 block font-medium tracking-wide text-gray-200">Metric</span>
              <select
                value={metric}
                onChange={(e) => setMetric(e.target.value as VoxelMetric)}
                className="w-full rounded border border-gray-700 bg-gray-900 px-2 py-1.5 text-sm text-white outline-none transition-colors hover:border-gray-500 focus:border-gray-400"
              >
                {METRIC_OPTIONS.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>
            </label>

            <div className="font-mono text-xs text-gray-300 space-y-1">
              <p>Metric: {METRIC_OPTIONS.find((option) => option.value === metric)?.label}</p>
              <p>Shape: [{data.gridShape.join(', ')}]</p>
              <p>Min:  {stats.min.toFixed(4)}</p>
              <p>Max:  {stats.max.toFixed(4)}</p>
              <p>Nonzero: {stats.nonzero} / {stats.total}</p>
              <p>Delta: {data.gridAttrs.delta} m</p>
              <p>Solver: {solverLabel(data.attrs)}</p>
              <p>Robot: {data.attrs['robot_name']}</p>
              {isIsotropyLike && (
                <p>Threshold range: {isotropyThresholdMin.toFixed(4)} to {isotropyThresholdMax.toFixed(4)}</p>
              )}
              {metric === 'isotropy' && typeof data.attrs['isotropy_percentile'] === 'number' && (
                <p>Aggregate: p{data.attrs['isotropy_percentile']} over successes</p>
              )}
              {metric === 'asada_isotropy' && typeof data.attrs['asada_isotropy_percentile'] === 'number' && (
                <p>Aggregate: p{data.attrs['asada_isotropy_percentile']} over successes</p>
              )}
              {(metric === 'asada' || metric === 'asada_isotropy') && (
                <p>Formula: D = J M⁻¹ Jᵀ</p>
              )}
              {metric === 'gravity_margin' && (
                <p>Formula: min((τ - |g(q)|) / τ)</p>
              )}
              {metric === 'gravity_asada' && (
                <p>Formula: Dg = J diag(τ_avail) M⁻¹ diag(τ_avail) Jᵀ</p>
              )}
              {(metric === 'gravity_margin' || metric === 'gravity_asada') && typeof data.attrs['gravity_vector'] === 'string' && (
                <p>Gravity: {data.attrs['gravity_vector']}</p>
              )}
            </div>
          </div>
        )}

        {focusMode && (
          <button
            onClick={handleExitFocusMode}
            className="w-full rounded border border-amber-500 px-3 py-1.5 text-sm text-amber-300 hover:border-amber-300 hover:text-amber-100 transition-colors"
          >
            ✕ Exit Focus Mode
          </button>
        )}

        {selectedFlatIdx !== null && data && (() => {
          const x = data.voxelCenters[selectedFlatIdx * 3 + 0]
          const y = data.voxelCenters[selectedFlatIdx * 3 + 1]
          const z = data.voxelCenters[selectedFlatIdx * 3 + 2]
          const dist = Math.sqrt(x * x + y * y + z * z)
          return (
            <div className="space-y-1">
              <p className="text-xs font-medium text-gray-200">Selected voxel</p>
              <div className="font-mono text-xs text-gray-300 space-y-0.5">
                <p>X: {x.toFixed(4)} m</p>
                <p>Y: {y.toFixed(4)} m</p>
                <p>Z: {z.toFixed(4)} m</p>
                <p className="text-gray-200 font-medium">Distance: {dist.toFixed(4)} m</p>
              </div>
            </div>
          )
        })()}

        {ikComputing && (
          <p className="text-xs text-yellow-400 animate-pulse">Computing poses…</p>
        )}

        {activePoses.length > 0 && (
          <div className="space-y-1">
            <p className="text-xs font-medium text-gray-200">Pose playback</p>
            <p className="font-mono text-xs text-gray-400">
              {poseIndex + 1} / {activePoses.length}
            </p>
            <label className="block text-xs text-gray-300">
              <span className="mb-1 flex justify-between">
                <span>Speed</span>
                <span className="font-mono text-gray-400">{posesPerSecond} poses/s</span>
              </span>
              <input
                type="range"
                min={0.5}
                max={10}
                step={0.5}
                value={posesPerSecond}
                onChange={(e) => setPosesPerSecond(Number(e.target.value))}
                className="w-full accent-gray-400"
              />
            </label>
            <div className="flex gap-2">
              <button
                onClick={handlePosePrev}
                className="flex-1 rounded border border-gray-600 px-2 py-1 text-sm hover:border-gray-400 transition-colors"
              >
                ‹ Prev
              </button>
              <button
                onClick={() => setPlaying(p => !p)}
                className="flex-1 rounded border border-gray-600 px-2 py-1 text-sm hover:border-gray-400 transition-colors"
              >
                {playing ? 'Pause' : 'Play'}
              </button>
              <button
                onClick={handlePoseNext}
                className="flex-1 rounded border border-gray-600 px-2 py-1 text-sm hover:border-gray-400 transition-colors"
              >
                Next ›
              </button>
            </div>
          </div>
        )}
      </aside>

      {/* 3D Viewport */}
      <main className="flex-1 relative">
        <Viewport onPointerMissed={(event) => pointerMissHandlerRef.current?.(event)}>
          {data && (
            <ReachabilityVoxels
              data={data}
              metric={metric}
              threshold={effectiveThreshold}
              colormap={colormap as ColormapName}
              opacity={effectiveVoxelOpacity}
              showZeroVoxels={showZeroVoxels}
              clipPlanes={clipPlanes}
              baseTransformMatrix={baseTransformMatrix}
              onVoxelClick={selectVoxels ? handleVoxelClick : undefined}
              registerPointerMissedHandler={registerPointerMissedHandler}
              selectedFlatIdx={selectedFlatIdx}
            />
          )}
          {clipMode === 'Free plane' && (
            <ClipPlaneWidget onPlaneChange={setFreePlane} />
          )}
          <RobotModel
            visible={showRobot}
            opacity={effectiveRobotOpacity}
            robotName={data?.attrs['robot_name']}
            baseTransformMatrix={baseTransformMatrix}
            jointAngles={activeJointAngles}
          />
        </Viewport>
      </main>
    </div>
  )
}
