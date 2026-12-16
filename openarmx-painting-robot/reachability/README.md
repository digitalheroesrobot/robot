# OpenArmX Position Reachability Maps

This is an isolated, position-only reachability analysis tool. It does not modify CSV execution, MoveIt planning, conveyor sequencing, collision settings, Control Station pages, or robot controllers.

## Method

The generator expands the robot Xacro descriptions used by the three-robot simulation, extracts each base-to-TCP chain and its URDF joint limits, samples the seven-dimensional joint space with a scrambled Sobol sequence, and evaluates forward kinematics in NumPy batches. TCP positions are accumulated into sparse 3D voxels.

- Robot 1: V10, openarmx_body_link0 to openarmx_left_hand_tcp.
- Robot 2: V10_1, openarmx_robot2_body_link0 to openarmx_robot2_left_hand_tcp.
- Robot 3: V10_1, openarmx_robot3_body_link0 to openarmx_robot3_left_hand_tcp.

Maps remain in each robot's own base frame. The existing TF tree places those frames in shared World coordinates for RViz display.

## Legacy position-only map generation

The old Sobol/FK generator is retained only for explicit diagnostics. It does not apply the strict paintability criteria and now refuses to run unless `--allow-position-only` is supplied. Do not use it to regenerate the production 5 mm maps.

Run after sourcing ROS 2 and the workspace only when you deliberately need the old approximate position-only map:

    cd ~/openarmx_ws
    source /opt/ros/humble/setup.bash
    source install/setup.bash
    python3 openarmx-painting-robot/reachability/generate_position_maps.py --allow-position-only --robot all --samples 524288 --voxel-size 0.005 --output-dir /tmp/openarmx_position_only_maps/

The legacy diagnostic output above is intentionally written to `/tmp` so it cannot overwrite the active strict-map directory. The Control Station display does not regenerate maps; it reads the saved files in `~/.local/share/OpenArmXControlStation/reachability_maps_5mm/`.

## Automatic display in the existing three-robot RViz

The three-robot simulation tab automatically starts the reachability-map publisher after the RViz host starts (with a short startup delay), or immediately after the RViz RenderPanel is connected. It stops the publisher when the simulation stops. No second RViz window, manual display setup, or separate terminal command is required.

The publisher reads the existing 5 mm maps from:

    ~/.local/share/OpenArmXControlStation/reachability_maps_5mm/

It sends chunked POINTS markers on the dedicated `/reachability/position_map` topic, which is registered as the `Position Reachability - Robots 1/2/3` MarkerArray display. The point size is set to 5 mm to match the voxel resolution. It never publishes to `/paint_visualization`, which remains reserved for the existing World STL and painting visualizations. Each robot uses its own `position_reachability_robotN` namespace and independent marker IDs. Cleanup deletes only markers in those three dedicated namespaces; it never sends DELETEALL. Robot 1 is blue, Robot 2 green, and Robot 3 orange. The chunk size remains 50,000 points.

The three-robot simulation, RViz host, World STL bridge, and reachability publisher use the same fixed `ROS_DOMAIN_ID=136`. The publisher diagnostics are appended to the existing three-robot simulation log. If one or more 5 mm map files are missing, the publisher is skipped and the original simulation continues unchanged.

## Interpretation and limitations

This first stage answers POSITION REACHABLE BY SAMPLED FK only. A voxel indicates that at least one sampled joint configuration placed the TCP in that voxel. It does not prove every point in the voxel is reachable. Low sample density can create false negatives; voxel quantization creates boundary uncertainty.

Orientation, spray direction, collision checking, singularity quality, joint-space dexterity, and continuous path feasibility are not evaluated. Do not label or use this map as a guarantee of paintability. Surface classification and conservative boundary refinement are separate follow-up stages.

Each NPZ stores the expanded-URDF SHA-256, robot/base/TCP identity, joint limits, voxel size, sample method/count, and sampling seed. Regenerate a robot map whenever its URDF, TCP definition, or joint limits change.


## Color product surface points by robot reachability

After generating all three maps, start the three-robot simulation and keep its World STL bridge running. In another terminal in the same ROS domain, run:

    cd ~/openarmx_ws
    source /opt/ros/humble/setup.bash
    source install/setup.bash
    export ROS_DOMAIN_ID=DOMAIN_ID
    python3 openarmx-painting-robot/reachability/publish_surface_reachability.py

This node listens for the existing World STL marker on /paint_visualization, samples the STL surface, transforms the samples from World into each robot base frame using TF, and queries the saved maps. It publishes colored surface sample points back to the existing MarkerArray display:

- Blue: sampled position reachable by Robot 1 only.
- Green: sampled position reachable by Robot 2 only.
- Orange: sampled position reachable by Robot 3 only.
- Purple: sampled position reachable by multiple robots.
- Red: no sampled map contains the position.
- Grey: only a single-sample voxel supports the result, so the point is marked uncertain.

All three map files are required for this overlay. The product surface is reclassified whenever its World STL marker changes. The overlay uses the existing mesh marker's scale and pose and does not modify the source STL or robot motion.

The surface points are a visualization aid, not an execution interlock. Position-only classification still ignores nozzle orientation, collision, singularity quality, and continuous trajectory feasibility.

## Live object-surface reachability in the 3D Object View

When the three-robot simulation is running, the Control Station starts a small TF monitor in the same ROS domain. It records the live World transforms of the three robot base frames to a temporary runtime JSON file. The main window reads that file and synchronizes the object-surface overlay in the existing 3D Object View. The object pose is the same existing World STL transform that the Control Station sends to the simulation's World STL bridge; changing the shared WORLD X/XYZ/RPY settings updates the simulation marker, 3D Object View mesh, and reachability overlay from that one transform.

The overlay:
- Reuses the saved 5 mm position maps; it never regenerates or modifies them.
- Converts each robot's sampled TCP voxel centers from its base frame into World, then into the current World STL object's local frame.
- Uses the active sprayer profile's `standoff_mm` and retains only map points outside the mesh whose nearest-surface distance is within 5 mm of that working distance.
- Shows Robot 1 in blue, Robot 2 in green, and Robot 3 in orange.
- Refreshes when the World STL pose/X position or live robot-base TF changes.
- Adds its own non-pickable point actors to the 3D Object View. It does not reuse or publish to `/paint_visualization`, and it does not alter existing spray-path actors or robot execution.

The World STL bridge currently applies a 0.001 mesh scale for millimetre STL geometry. The surface-distance calculation uses the same conversion so that the configured standoff is compared in metres against the robot TF/map coordinates. The 3D Object View overlay is transformed into the existing STL actor coordinate representation so it visually follows the displayed mesh without changing the pre-existing mesh actor.

This first overlay is position-only. It does not test TCP orientation, spray direction, IK at the exact filtered points, collision, or continuous motion. Its points indicate approximate sampled position reachability at the configured standoff, not certified paintability.



## Strict MoveIt paintability validation (isolated opt-in tool)

The strict validator is a separate ROS 2 process. It does not change or hook
into the Control Station, the existing position-map generator/publisher,
3-robot simulation startup/shutdown, CSV execution, conveyor sequence, robot
controllers, or the existing `/paint_visualization` and
`/reachability/position_map` topics.

It reads an explicit JSON list of surface/TCP candidates. Each surface point
must include exactly 24 candidate TCP orientations. The upstream candidate
producer must derive these poses from the product mesh and the active sprayer
profile; the validator deliberately does not guess the surface-normal sign,
tool-axis convention, or standoff.

Required input structure:

    {
      "robot": "robot1",
      "candidates": [
        {
          "position_m": [0.30, 0.10, 0.40],
          "surface_normal": [0.0, 0.0, 1.0],
          "standoff_m": 0.15,
          "measured_standoff_m": 0.15,
          "max_spray_axis_error_rad": 0.1745329252,
          "max_standoff_error_m": 0.005,
          "orientations": [
            {"orientation_xyzw": [0.0, 0.0, 0.0, 1.0]}
          ]
        }
      ]
    }

The `orientations` array above is abbreviated for illustration only; the
validator rejects a point unless it contains exactly 24 quaternion entries.
All positions and standoffs are metres, quaternions use XYZW order, and the
normal is expressed in that robot's base frame. The 24 orientations must
represent the permitted tool-orientation samples around the intended spray
direction. Set `--nozzle-axis-local` to the actual calibrated spray-axis
vector expressed in the TCP frame; its default is -Z and must not be assumed
correct without checking the physical tool.

Example invocation (run only while the matching MoveIt simulation is active):

    cd ~/openarmx_ws
    source /opt/ros/humble/setup.bash
    source install/setup.bash
    python3 openarmx-painting-robot/reachability/moveit_paintability_validator.py \\
      --robot robot1 \\
      --input-json /path/to/robot1_surface_candidates.json \\
      --output-json /path/to/robot1_paintability_results.json \\
      --sample-period 0.10

Robot service/group mappings follow the existing MoveIt configuration:
Robot 1 uses `/compute_ik`, `/compute_fk`, `/check_state_validity` and
`left_arm`; Robot 2 and Robot 3 use the corresponding `/robot2` and
`/robot3` service namespaces and prefixed arm groups.

The validator requires MoveIt IK, FK, state-validity and joint-limit parameter
services, plus the corresponding robot's joint-state topic. It checks exact
TCP pose residuals, joint-limit margin, a finite-difference 6D Jacobian with
rotational rows scaled by the configured characteristic length, the supplied
spray axis and standoff, MoveIt collision validity, and interpolated joint
segments. Segment checks include collision validity, TCP deviation from the
interpolated Cartesian pose, and configured joint velocity/acceleration
limits. Missing service data or missing joint limits is a hard failure.

Only selected passing TCP positions are published to the new, separate
`/reachability/paintability_map` MarkerArray topic. Results, including
rejection reasons, are written to the requested JSON file.

To write the accepted points into the existing position-map NPZ format, pass
`--output-npz` to the validator. The default voxel size is 5 mm and can be
changed with `--voxel-size`. The writer preserves the fields consumed by the
existing RViz publisher and 3D Object View (`voxel_indices`, `sample_counts`,
`origin`, `voxel_size`, `bounds_min`, `bounds_max`, and `metadata_json`). It
writes and verifies a temporary NPZ first, copies any existing target into a
`backups/` subfolder with a UTC timestamp, and only then atomically replaces
the target. If no points pass, the existing NPZ is left untouched.

Example for Robot 1 (repeat with each robot's own candidate JSON, output JSON,
NPZ path, and the matching active MoveIt simulation):

    python3 openarmx-painting-robot/reachability/moveit_paintability_validator.py \\
      --robot robot1 \\
      --input-json /path/to/robot1_surface_candidates.json \\
      --output-json /path/to/robot1_paintability_results.json \\
      --output-npz ~/.local/share/OpenArmXControlStation/reachability_maps_5mm/robot1_position_map.npz \\
      --voxel-size 0.005 \\
      --sample-period 0.10

This is the NPZ write stage, not an automatic candidate producer: the candidate
JSON must already contain the 10 cm surface samples, their verified normals,
profile-derived standoff, and exactly 24 permitted orientations per sample.
The nozzle-axis calibration and complete MoveIt collision scene must also be
verified before generating production maps. Missing or invalid measurements
fail closed; the writer does not fill in missing data or retain old permissive
voxels.

Important limitations before production use:
- This validator currently consumes candidate JSON; it does not yet generate
  that file directly from `object_surface_map.py` or automatically start
  itself from the UI.
- The 24 orientation quaternions, surface-normal direction, measured standoff,
  calibrated TCP spray axis, and active profile tolerances must come from a
  verified geometry/profile adapter.
- The sample period must match the actual trajectory sampling interval.
- The current segment checker samples 11 points per segment; it is a
  conservative discrete check, not a mathematical proof of continuous
  collision freedom.
- Verify the MoveIt parameter names and service namespaces against the active
  installed launch before running. If required acceleration limits are absent,
  validation stops rather than assuming a value.
- Validate the results against the actual OpenArmX tool and collision scene
  before using them for painting. This tool does not command robot motion.
