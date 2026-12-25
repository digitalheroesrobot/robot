# Standard waypoints — experimental route design, stages 1 and 2

Open Route Generation after confirming the product's World pose and completing
Surface Identification. Click **Generate Standard Waypoints**. The private
3D selector highlights an approved CAD patch on the first left click and reveals,
selects and scrolls to its exact surface name in the checklist without changing
its checkbox. Click the same highlighted surface again to check it for painting;
subsequent clicks toggle the checkbox. A different surface is highlighted first.
The highlighted surface ID appears above its spray-method selector. Drag to orbit
without changing the selection.
Checkboxes, Select all approved, Clear selection and Include connected approved
patches provide alternative ways to select. Connected mode follows shared edges
between approved faces, so it may select many adjacent patches. Excluded faces
cannot be selected. Existing manual route groups remain untouched.

The generator uses product-local millimetres, the configured standoff (minimum
50 mm), full spray cone angle, overlap and waypoint spacing. It slices each
selected patch with evenly spaced planes, traces unbranched triangle sections
and samples surface contours in alternating directions. Vertex normals are
area-weighted within each patch to approximate smooth CAD normals, and positive
tool Z points back toward the surface. Its pass pitch is
2 * standoff * tan(full_cone_angle/2) * (1 - overlap/100).
The full mesh screens sampled nozzle/gun clearance and line of sight. Occluded,
colliding and isolated samples are reported, not silently connected. Sharp normal
changes split strokes. This is a first-pass contour planner, not exact analytic
STEP surface parameterization, global coverage optimization or continuous
collision certification. The existing coverage simulation is still necessary.

## Spray methods

Choose a **Default spray method** for the selected surfaces. To mix methods in
the same job, click a surface row and change **Highlighted surface method**;
the checklist displays its current method and the override survives camera
rotation and selection changes. The dialog defaults to **Automatic** for every
surface without an explicit override. **Contour** is the original parallel
section algorithm (also the backwards-compatible default for direct backend
calls without a method map). **Circular** recognizes a planar round boundary
and generates concentric circular passes, or recognizes a cylindrical axis
from mesh normals and generates axial-spaced circular cross-sections.
**Automatic** uses circular for recognized round or cylindrical surfaces and
otherwise uses contour. Manual Circular on unsupported geometry reports the
surface ID and stops rather than silently choosing another method.

Planar circle centers are fitted to a verified circular CAD mesh boundary,
not the camera or the product origin. The full parent patch is used only for
shape recognition; actual arcs are clipped per approved triangle and split at
gaps, excluded areas, occlusions and gun collisions. Radius and axial spacing
use the configured spray pitch; circular sampling also limits arc chord error.
These are geometry-based approximations on the tessellated CAD mesh, not
analytic CAD curves or a guarantee of complete coating coverage. The final
report and progress log identify the method actually applied to each patch.
All methods preserve the configured working distance, perpendicular spray
direction, original route/CSV format and existing numerical screen. Circular
surface painting is not the separate hole method; it does not enable a
short-distance exception. The operator must still complete Analyse Trajectory 2
and the validated simulation workflow.

## Coverage optimization and deferred route materialization

Generate Standard Waypoints now uses the same sampled cone, facing,
first-hit visibility and area-weighting tests as Fast Analysis, restricted
to the selected approved triangles. The full product mesh still participates
in occlusion and configured gun-body/nozzle collision. Standard generation
also rejects product vertices enclosed by the conservative gun-cylinder volume,
which a triangle surface-intersection test alone can miss. Every other CAD patch,
including unselected and excluded faces, must also be at least the configured
working distance from the nozzle tip. This separate distance test uses the
actual triangles after a bounding-box broad phase; it does not treat the
bounding box itself as a collision. It applies to initial knots, inserted
knots, intermediate poses and coverage repair strokes. Target standoff is
measured from the intended same-patch surface point along its smooth normal.
At concave borders where the specified normal and distance cannot both be
maintained, the generator splits or excludes the unsafe stroke and reports
remaining uncovered area rather than tilting the nozzle or reducing standoff. The initial contour/circular routes are
screened, including interpolated nozzle poses; strokes with a sampled gun
collision or adjacent-face standoff violation are reported and excluded from the proposal. Uncovered samples seed short, independent local surface strokes for noncircular
patterns. Planar circular repairs instead require a complete, collision-checked
ring with positive new coverage; nearly coincident rings are not added. Every candidate must remain
on the same approved CAD patch, preserve the configured standoff and
surface-normal spray direction, pass clearance and add previously uncovered
area. Covered samples are accumulated only once. No stationary spray dwell
or spray-on inter-group connector is added. Search is bounded to 32 repairs,
128 seeds and a 20-second repair-search budget, and reports residual area
rather than claiming complete coverage. Sampling does not certify coating
thickness, continuous gun/arm collision freedom or execution. Intermediate
poses for coverage/clearance are sampled at no more than half the configured
TCP spacing and 2.5 degrees of axis rotation (also bounded by coverage
resolution). Full robot collision and motion validation are still required.

The results dialog shows the initial/final selected-surface area estimate,
per-patch coverage, residual surface shading and the repair strokes. The
estimate refers to all proposed strokes, not a subset filtered by numerical
IK. Numerical screening still considers the private dense guide, not merely
the sparse displayed controls. On the main route page the guide is drawn as
a line, with geometry-reduced control point markers only. The dense guide
is retained privately because coverage and IK require it, and is not inserted
into the actual route until **Finish Spray Path**. The configured waypoint
spacing is a maximum TCP interval. The editable control spacing can grow to
the nominal footprint diameter 2 * standoff * tan(full_cone_angle/2),
while the cross-pass pitch still includes the configured overlap. Geometry
and normal-direction error bounds still retain controls at corners and curves.
Tighter guide intervals are retained when
required by curves or local clearance checks. This keeps review sparse while
preserving the checked path geometry at finalization.

Whole draft groups can be removed or reordered before Finish. If individual
draft controls or sampling units/spacing are changed, Finish reports that
the affected standard group must be regenerated rather than silently
restoring old geometry. Individual waypoint editing remains available after
Finish as before. The normal manual/imported groups are not resampled by
this workflow. Export remains available while reviewing, but exports of
control-only drafts explicitly remain unvalidated and cannot carry a
validated joint plan. Finish must precede simulation and trajectory analysis.

Standard waypoint generation currently supports Robot 1 only. Select Robot 1
in the main application before starting. The fixed-X screen queries its live
robot_description on the painting ROS domain and transforms every pose into
the configured Robot 1 base. Robots 2 and 3 are not screened or offered in
the result dialog; their installation settings and the generic multi-robot
screening implementation are retained for future use. Results are independent
axial IK samples using URDF position limits only: candidate, unresolved or
untested. Failure is not proof of geometric impossibility. Robot 1 receives
the full 90-second IK budget, rather than sharing it among three robots.
Missing ROS/model data does not prevent geometry generation, but the result
explicitly reports that Robot 1 geometric filtering was unavailable.

Before IK, each sample is tested against the conservative live URDF reach
envelope, including all configured surface-preserving tilt up to the fixed-X
setting and possible standoff reduction down to 50 mm (an intentionally
generous bound). Only samples proven outside this envelope are removed.
Numerical IK failures or timeouts are retained as unresolved/untested for
Analyse Trajectory 2. Gaps split painting strokes; isolated remaining samples
are reported separately and withheld because they are not continuous strokes.
The retained subset is re-evaluated for geometric coverage with no new
unscreened repair strokes, and the progress log and report identify rejected
samples and surface counts. A conservative envelope pass is not a guarantee
of reachability or collision-free robot motion.
The preview uses light-yellow control markers and reports numerical counts per patch in Results;
sample percentages are NOT area coverage. There is no automatic exclusive
robot ownership allocation yet. The operator may append all ideal strokes or
only strokes with all points numerically feasible for the currently selected
robot. All outputs are unvalidated until the existing Analyse Trajectory 2
(Robot 1) and validated simulation workflow complete.

No controller or speed defaults are changed. Robot 2/3 live scene validation
and coordinated multi-robot execution are outside this first implementation.

## Progress and configured pose

The selection and candidate preview windows use configured World coordinates
(in millimetres), and copy the main viewer camera direction, focal point,
projection and scale into that frame. **Match main viewer** restores this
snapshot; **View from selected robot** looks toward the part from that robot's
installed base direction. World axes remain visible. These display transforms
never change the product-local waypoint records or the numerical screen input.

The left surface checklist follows the current camera after a short debounce
when orbiting, zooming, resizing, or using the view buttons. A VTK depth-tested
cell-ID pass detects approved patches with visible pixels, including partial
visibility; a patch hidden behind any product triangle (even an excluded face)
or outside the viewport is not listed as in view. Previously checked surfaces
stay checked and listed even when they leave the view. Enable **Show surfaces
outside current view** to see all approved patches; **Select surfaces in view**
adds just the visible approved patches. Clicking a checklist row highlights its
patch on the mesh (amber when unchecked, brighter teal when checked). If
visibility cannot be obtained, all approved patches are shown without assuming
which are visible. This is camera visibility only, not spray accessibility, IK
or collision validation.

The checklist fills the left pane vertically. Drag the divider to adjust its
width or maximize the dialog. Surface ID, method and camera visibility occupy
one compact row; hover for the original triangle count. The method selectors,
connected-patch option and camera controls are under the 3D viewer, so they
do not reduce the surface list height. The compact styling is local to the
selection dialog and does not change the rest of the application.

A cancellable progress window shows real surface/pass counters, completed
strokes and rejected samples, then the live ROS parameter-service messages
and Robot 1's tested/candidate/unresolved/untested counts. The elapsed
timer is live. Geometry estimates cover only the current surface's remaining
passes and are approximate; robot time shown is its remaining numerical
budget, not a guaranteed completion estimate. A separate 150-second screen
timeout remains in place. The final report also retains the progress log.


## Finish Spray performance

Finalization materializes the original dense checked guide, without changing
its points or spacing. Route lines are batched as independent polyline cells
and all TCP marker locations remain pickable. Spray-axis and transfer-arrow
glyphs are low-poly and each has a shared display-only budget of 1,000 for dense routes;
decorative endpoint glyphs are capped at 400 groups;
this is display-only and does not affect CSV, analysis, coverage or motion.
The renderer adds the actors without intermediate renders and refreshes the
final route once. Automatic CAD transfer previews run in a single private
background worker; stale results are discarded on edits and the existing
clearance checks and planning time budget are unchanged. Previews remain
visual only and are never exported as painting waypoints.


## Waypoint colors

Light yellow means not yet trajectory-analyzed (including interrupted,
unprocessed points); green means passed unchanged; blue means passed with a
pose correction; red means analysis failed or remained numerically unresolved.
The legend reports failed and retained unresolved counts separately. Proven
geometric failures are still filtered using the existing rules. Spray axes
match their TCP color, and neutral lines and endpoint decorations identify
the path without implying a reachability status. Numerical generation
previews are light yellow, with candidate counts in the Results tab rather
than implying a successful trajectory analysis. Coverage colors on the
product surface and white spray-off transfer previews remain independent.


### Continuous circular passes

Planar concentric paths use 95% of the nominal footprint radius as the boundary
margin, then keep the maximum cross-pass pitch from the configured overlap.
This avoids unnecessary inner/outer rings. Coverage is still measured against
actual approved triangles, not the nominal footprint alone. An offset bolt hole
can split a real circle into arcs; only verified closed inner boundaries of the
full planar parent CAD face are bridged with circular in-plane samples. The
nozzle stays above the plane, spray remains on, and the virtual target does
not count as painted area or qualify for the hole-insertion distance exception.
Excluded material, unbounded gaps, collisions and obstructions still block
the path. Nonplanar faces are not extended through virtual gaps.

Changing standoff, cone angle or overlap changes the pitch and preview controls
at the next Generate Standard Waypoints run. Existing edited or completed
paths are not silently regenerated. The configured robot waypoint spacing
remains the maximum final TCP interpolation interval.

## Internal cylindrical surfaces (Robot 1)

In Generate Standard Waypoints select an approved inward cylindrical CAD
surface. Automatic and Circular recognize a complete inward cylinder and use
Internal circular; select Internal helical for a continuous spiral with end
rings. Incomplete rims, ambiguous normals and noncylindrical cavities are
reported rather than approximated with fabricated wall targets.

The generator fits the bore axis, diameter and depth, checks the centerline
to the exterior at each end, and tries the least tilt in 5-degree increments
(including the exact configured upper limit). It uses real selected mesh
intersections and the exact configured axial distance at guide knots. Tilt is
toward an accessible opening. Orthogonal distance to the selected wall may
be smaller than axial distance at tilted poses; existing gun collision and
adjacent-face clearance checks are still required. Pitch comes from the
configured spray footprint and overlap. Interpolated samples are checked for
gun collision, neighboring-surface clearance and target-ray visibility;
a 0.25 mm chord/tessellation allowance is used only for intermediate target
ray sampling. Preview controls remain sparse until Finish Spray.

For each pass, a sampled straight, fixed-orientation axial insertion and
withdrawal of the configured gun envelope must be possible. The check is
conservative, not a search over all possible insertion orientations, and does
not validate the robot links or controller. No insertion waypoints are added
to the spray CSV or joint-plan JSON. Incomplete or collision-blocked passes
are withheld; coverage repair cannot insert unchecked internal strokes.
Numerical IK failure is not proof of geometric impossibility.

Use Analyse Trajectory 2 at the configured World X with the configured
spray distance, tilt and painting speed (150 mm/s for the tested workflow).
Internal waypoints keep their screened TCP and spray axis; other IK
branches and axial roll can still be searched. Additional standoff
advance or surface tilt is not permitted for these waypoints. A changed
standoff or lower tilt limit requires regeneration. Full-arm collision,
approach, transfer, joint limits and dynamic preflight remain required.
This is a geometry/coverage estimate, not certified robot execution or
measured paint film thickness.
