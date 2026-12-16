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

The production candidate producer is `prepare_strict_candidates.py`. It reads
the existing NPZ only to bound the candidate workspace, creates a 10 cm
Cartesian grid, and generates 24 uniformly distributed spray-axis samples
for each grid point. Each orientation carries its own hypothetical surface
normal and surface point at the active profile standoff. The validator then
measures the actual FK TCP-to-surface distance; it does not trust a
pre-filled measured-standoff value.

Input JSON is generated automatically and contains `robot`, `base_frame`,
`source_map`, and `candidates`. Each candidate contains `position_m`,
`standoff_m`, and exactly 24 `orientations`; each orientation contains
`orientation_xyzw`, `surface_normal`, and `surface_point_m`. Positions,
normals, and surface points are expressed in the robot base frame.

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

The production workflow is now the all-robot regeneration entry point below.
It uses the current three NPZ files only as a conservative workspace prefilter,
builds a 10 cm Cartesian grid with exactly 24 spray-axis orientations per
position, then rechecks every candidate through each robot's live MoveIt IK,
FK, joint limits, Jacobian, state-validity, standoff, and interpolated-path
checks. The old voxels are never copied into the output as passing points.

Run with all three MoveIt simulation stacks active and their robot joint-state
topics publishing:

    python3 openarmx-painting-robot/reachability/regenerate_strict_position_maps.py \
      --map-dir ~/.local/share/OpenArmXControlStation/reachability_maps_5mm \
      --profile-json openarmx-painting-robot/config/sprayer_profiles.json \
      --sample-period <actual_seconds_for_each_10cm_sample> \\
      --acceleration-limit-fallback 1.0

The sample-period is the actual time for a 10 cm painting-path sample at the
active process speed; do not use an arbitrary value. The nozzle axis defaults
to the URDF TCP local -Z axis and must be checked against the installed sprayer
mounting before production use. The active profile supplies standoff.

All three results are staged and checked before the active NPZ files are
replaced. Existing files are copied into backups/ first; if any robot fails
validation, the active three-map set remains unchanged. Reports and candidate
JSON files are stored in strict_candidates/ and the map directory.

Robot 1 currently has acceleration limits disabled in the shared MoveIt
`joint_limits.yaml`. The all-robot regeneration command supplies a conservative
validation-only fallback cap of 1.0 rad/s^2 when MoveIt reports no positive
acceleration limit. This matches the default cap used by the Robot 2/3
simulation launch files, but is not a verified hardware specification and
does not modify Robot 1's planner or controller. The fallback use is recorded
in each generated NPZ. Confirm the physical robot's acceleration capability
before using any generated path on hardware.
