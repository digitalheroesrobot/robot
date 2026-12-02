# OpenArmX Painting Control System

## STEP CAD product import

The product-loading screen accepts **STEP AP214 only** (`.step`, `.stp`). The loader validates the Part 21 `FILE_SCHEMA` declaration and accepts the AP214 schema identifiers `AUTOMOTIVE_DESIGN` and the legacy `AUTOMOTIVE_DESIGN_CC2`. AP203, AP242, STL and other formats are not accepted as product inputs. STEP is read as an Open CASCADE B-Rep. Exact CAD topology and geometric properties are extracted before a tessellated display mesh is created for the existing PyVista viewer.

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

The STEP reader uses `cadquery-ocp` (Open CASCADE Python bindings). The STEP translation target is millimetres. Confirm the originating CAD unit for critical manufacturing measurements.

The first-screen geometry report includes:
- CAD Face, Edge, Vertex, Shell and Solid counts
- Bounding-box minimum, maximum, dimensions and diagonal
- Exact B-Rep surface area, volume, surface centroid and volume centroid
- Total edge length and per-face surface type, area and centroid
- Display mesh vertex/triangle counts and tessellation tolerances
- A mapping from every display triangle to its original CAD Face ID

The full JSON report is saved under `results/<product>/stage1/step_geometry_report.json`.

## Run

```bash
bash run.sh
```

## Existing dependencies

PySide6, PyVista, PyVistaQt, Trimesh, NumPy and SciPy remain the application and geometry dependencies.


## Manual reference pose capture

The manual pose viewer uses a fixed **World XYZ** work-cell frame whose origin is the chain entry point: +X follows chain travel toward screen right, +Y points inward into the work area, and +Z points vertically downward. A configurable wireframe box and bottom-plane grid provide spatial context. Box dimensions are visualization bounds entered by the operator, not measured work-cell dimensions.

The product frame is the STEP **CAD frame**. Its rotation pivot is always the STEP file's existing CAD origin (0, 0, 0); no hook pivot is requested or inferred. Drag the product to rotate it about that CAD origin. Set the CAD origin's world position with the World X/Y/Z fields. The live readout reports the CAD origin position in World XYZ and its roll-pitch-yaw. **CONFIRM & SAVE POSE** appends a reference pose to:

    results/<product>/stage1/reference_poses.json

The saved record includes the World XYZ definition, CAD-origin rotation pivot, CAD-origin world position, RPY, rotation matrix, homogeneous transform, configurable display-box dimensions, source/display units, and UTC timestamp. This is an operator-defined reference pose, not a depth-camera measurement. Camera and robot frames will be added after their mounting and calibration transforms are known; unknown frames are not drawn at invented positions.


그리퍼 상태: 완전히 닫힌 상태로 고정합니다.



가상 TCP: 닫힌 그리퍼 손가락의 끝부분을 분사구 위치로 간주합니다.



CSV 좌표: 각 행의 x, y, z는 가상 분사구 끝부분이 도달해야 하는 위치입니다.



자세: CSV의 qx, qy, qz, qw를 가상 분사구의 방향으로 사용합니다.



궤도 계획: 같은 group_id 안에서는 Cartesian Path, 그룹 사이에서는 OMPL로 이동합니다.



검증: 우선 Fake Hardware와 RViz에서 계획 및 궤도를 확인합니다.