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

The manual pose viewer uses the same fixed **World XYZ** work-cell frame as Control Station. The World origin is the conveyor reference origin. The right-handed World axes are +X along conveyor travel, +Y laterally to the right when standing at the origin and looking toward -X (so -X is forward and +X is behind), and +Z upward. The default front camera is therefore placed on +X and looks toward -X; +Y appears on screen-right. RPY uses the absolute ZYX convention `R = Rz(yaw) · Ry(pitch) · Rx(roll)`. A configurable wireframe box and XY reference grid provide spatial context. Box dimensions are visualization bounds entered by the operator, not measured work-cell dimensions.

The product frame is the STEP **CAD frame**. Its rotation pivot is always the STEP file's existing CAD origin (0, 0, 0); no hook pivot or mesh-bounding-box center is used. RPY changes rotate the CAD geometry around the fixed World X/Y/Z axes while keeping the STEP origin at its current World XYZ position. Drag the product to rotate it about that CAD origin. Set the CAD origin's world position with the World X/Y/Z fields. The live readout reports the CAD origin position in World XYZ and its roll-pitch-yaw. **CONFIRM & SAVE POSE** appends a reference pose to:

    results/<product>/stage1/reference_poses.json

The saved record includes the World XYZ definition, CAD-origin rotation pivot, CAD-origin world position, RPY, rotation matrix, homogeneous transform, configurable display-box dimensions, source/display units, and UTC timestamp. This is an operator-defined reference pose, not a depth-camera measurement. Camera and robot frames will be added after their mounting and calibration transforms are known; unknown frames are not drawn at invented positions.


Gripper state: Keep it fixed in the fully closed state.



Virtual TCP: Treat the tip of the closed gripper fingers as the spray-nozzle position.



CSV coordinates: The x, y, and z values in each row are the positions that the virtual spray-tip end must reach.



Orientation: Use the CSV qx, qy, qz, and qw values as the orientation of the virtual spray tip.



Trajectory planning: Use Cartesian Path within the same group_id and OMPL when moving between groups.



Validation: First verify planning and trajectories with Fake Hardware and RViz.

## Optional AT3 GPU acceleration (Python 3.10)

For Robot 1 cuRobo V2 installation, follow the [workspace README: Python 3.10 cuRobo setup](../README.md#optional-curobo-v2-gpu-acceleration-for-at3-python-310). This installs a separate environment and preserves the existing ROS and CUDA 11.x CuPy setup. CPU-only systems do not require cuRobo.
