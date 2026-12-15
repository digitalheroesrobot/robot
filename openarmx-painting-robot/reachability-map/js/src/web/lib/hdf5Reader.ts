import { ready, File as H5File, Dataset, Group, type OutputData } from 'h5wasm'

export interface ReachabilityData {
  reachabilityIndex: Float32Array    // flat [nx*ny*nz]
  manipulabilityIndex: Float32Array  // flat [nx*ny*nz]
  isotropyIndex: Float32Array        // flat [nx*ny*nz]
  asadaIndex: Float32Array                  // flat [nx*ny*nz] — Asada dynamic manipulability det(D)^(1/6)
  asadaIsotropyIndex: Float32Array          // flat [nx*ny*nz] — dynamic isotropy λ_min(D)/λ_max(D)
  gravityMarginIndex: Float32Array          // flat [nx*ny*nz] — mean gravity torque margin min((τ-|g|)/τ)
  gravityAsadaIndex: Float32Array           // flat [nx*ny*nz] — gravity-compensated Asada det(Dg)^(1/6)
  voxelCenters: Float32Array         // flat [nx*ny*nz*3], computed from grid metadata
  orientations: Float32Array         // flat [N*4] qxyzw
  gridShape: [number, number, number]
  gridAttrs: { origin: number[]; delta: number }
  attrs: Record<string, string | number>
  baseRotationDeg: [number, number, number] | null  // intrinsic XYZ RPY in degrees
  baseTranslationM: [number, number, number] | null // world position of base in metres
}

// Initialise WASM once for the lifetime of the module
let _modulePromise: Promise<Awaited<typeof ready>> | null = null
function getModule() {
  if (!_modulePromise) _modulePromise = ready
  return _modulePromise
}

/** Read a fixed-length float array attribute, or return null if absent/wrong shape. */
function float32ArrayAttr(v: OutputData | null, length: number): number[] | null {
  if (v === null || v === undefined) return null
  if (ArrayBuffer.isView(v) && !(v instanceof DataView)) {
    const arr = v as unknown as ArrayLike<number | bigint>
    if (arr.length >= length) {
      return Array.from({ length }, (_, i) => Number(arr[i]))
    }
  }
  return null
}

/** Coerce an HDF5 attribute value to a plain JS string or number. */
function scalarAttr(v: OutputData | null): string | number {
  if (v === null) return ''
  if (typeof v === 'string' || typeof v === 'number') return v
  if (typeof v === 'bigint') return Number(v)
  if (v instanceof BigInt64Array || v instanceof BigUint64Array) return Number(v[0])
  if (ArrayBuffer.isView(v)) {
    const first = (v as unknown as ArrayLike<number | bigint>)[0]
    return typeof first === 'bigint' ? Number(first) : (first as number)
  }
  return String(v)
}

/** Return a detached Float32Array copy safe to keep after file.close(). */
function requireFloat32(data: OutputData | null, name: string): Float32Array {
  if (data instanceof Float32Array) return data.slice()
  if (data instanceof Float64Array) return new Float32Array(data)
  throw new Error(`Dataset "${name}": expected Float32/64, got ${(data as object)?.constructor?.name ?? typeof data}`)
}

function readOptionalFloat32(f: H5File, name: string, length: number): Float32Array {
  try {
    return requireFloat32((f.get(name) as Dataset).value, name)
  } catch {
    return new Float32Array(length)
  }
}

/**
 * Read a reachability HDF5 file and return a typed ReachabilityData object.
 *
 * @param source  Browser File object (drag-drop / file input) or URL string to fetch.
 */
export async function readHdf5File(source: File | string): Promise<ReachabilityData> {
  const mod = await getModule()
  const FS = mod.FS

  let buffer: ArrayBuffer
  if (source instanceof File) {
    buffer = await source.arrayBuffer()
  } else {
    const res = await fetch(source)
    if (!res.ok) throw new Error(`Failed to fetch "${source}": HTTP ${res.status}`)
    buffer = await res.arrayBuffer()
  }

  // Write into the WASM virtual filesystem, open, read, clean up
  const tmpPath = '/reach_tmp.h5'
  FS.writeFile(tmpPath, new Uint8Array(buffer))

  const f = new H5File(tmpPath, 'r')
  try {
    // Root attrs
    const attrs: Record<string, string | number> = {}
    for (const [k, attr] of Object.entries(f.attrs)) {
      attrs[k] = scalarAttr(attr.value)
    }
    const baseRotRaw = float32ArrayAttr(f.attrs['base_rotation_deg']?.value ?? null, 3)
    const baseTransRaw = float32ArrayAttr(f.attrs['base_translation_m']?.value ?? null, 3)
    const baseRotationDeg = baseRotRaw ? [baseRotRaw[0], baseRotRaw[1], baseRotRaw[2]] as [number, number, number] : null
    const baseTranslationM = baseTransRaw ? [baseTransRaw[0], baseTransRaw[1], baseTransRaw[2]] as [number, number, number] : null

    // grid/ group attrs
    const grid = f.get('grid') as Group
    const ga = grid.attrs
    const origin = Array.from(ga['origin'].value as Float32Array) as number[]
    const delta = scalarAttr(ga['delta'].value) as number
    const shapeRaw = ga['shape'].value as BigInt64Array
    const gridShape: [number, number, number] = [
      Number(shapeRaw[0]),
      Number(shapeRaw[1]),
      Number(shapeRaw[2]),
    ]
    const voxelCount = gridShape[0] * gridShape[1] * gridShape[2]

    // Datasets
    const reachabilityIndex = requireFloat32(
      (f.get('grid/reachability_index') as Dataset).value,
      'grid/reachability_index'
    )
    const manipulabilityIndex = readOptionalFloat32(
      f,
      'grid/manipulability_index',
      voxelCount
    )
    const isotropyIndex = readOptionalFloat32(
      f,
      'grid/isotropy_index',
      voxelCount
    )
    const asadaIndex = readOptionalFloat32(
      f,
      'grid/asada_index',
      voxelCount
    )
    const asadaIsotropyIndex = readOptionalFloat32(
      f,
      'grid/asada_isotropy_index',
      voxelCount
    )
    const gravityMarginIndex = readOptionalFloat32(
      f,
      'grid/gravity_margin_index',
      voxelCount
    )
    const gravityAsadaIndex = readOptionalFloat32(
      f,
      'grid/gravity_asada_index',
      voxelCount
    )
    const orientations = requireFloat32(
      (f.get('orientations/samples') as Dataset).value,
      'orientations/samples'
    )

    // Compute voxel centers from grid metadata (not stored in file)
    const [nx, ny, nz] = gridShape
    const voxelCenters = new Float32Array(nx * ny * nz * 3)
    let vi = 0
    for (let ix = 0; ix < nx; ix++) {
      for (let iy = 0; iy < ny; iy++) {
        for (let iz = 0; iz < nz; iz++) {
          voxelCenters[vi++] = origin[0] + delta / 2 + ix * delta
          voxelCenters[vi++] = origin[1] + delta / 2 + iy * delta
          voxelCenters[vi++] = origin[2] + delta / 2 + iz * delta
        }
      }
    }

    return {
      reachabilityIndex,
      manipulabilityIndex,
      isotropyIndex,
      asadaIndex,
      asadaIsotropyIndex,
      gravityMarginIndex,
      gravityAsadaIndex,
      voxelCenters,
      orientations,
      gridShape,
      gridAttrs: { origin, delta },
      attrs,
      baseRotationDeg,
      baseTranslationM,
    }
  } finally {
    f.close()
    FS.unlink(tmpPath)
  }
}
