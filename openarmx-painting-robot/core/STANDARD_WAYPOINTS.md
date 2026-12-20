# Standard waypoints — experimental route design, stages 1 and 2

Open Route Generation after confirming the product's World pose and completing
Surface Identification. Click **Generate Standard Waypoints**. The private
3D selector toggles the whole approved CAD patch on a click; drag to orbit.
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

The optional fixed-X screen queries the live Robot 1 robot_description on the
painting ROS domain, then uses that same URDF as a *numerical proxy* for all
three configured robot installations. Every pose is transformed into each robot
base separately. Results are independent axial IK samples using URDF position
limits only: candidate, unresolved or untested. Failure is not proof of
geometric impossibility. The 90-second total IK budget is divided among the
three robots. Missing ROS/model data does not prevent geometry generation.
The preview colors the sampled surface points and reports counts per patch;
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

A cancellable progress window shows real surface/pass counters, completed
strokes and rejected samples, then the live ROS parameter-service messages
and each robot's tested/candidate/unresolved/untested counts. The elapsed
timer is live. Geometry estimates cover only the current surface's remaining
passes and are approximate; robot time shown is its remaining numerical
budget, not a guaranteed completion estimate. A separate 150-second screen
timeout remains in place. The final report also retains the progress log.
