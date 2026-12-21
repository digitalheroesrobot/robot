# Saved Robot 1 geometric World X candidates

Generate Standard Waypoints now archives all relevant X grid samples per
surface Group ID after the existing complete geometric scan. It does not
change the existing recommended X, screening, route filtering, settings,
Analyse Trajectory 2, or any of the three execution export files.

Selection:
- If any X has complete sampled surface coverage and 100% waypoint geometry
  and continuous retention, keep every such X.
- Otherwise keep every exact tie for maximum sampled surface coverage and
  then maximum retained-waypoint percentage. Compare unrounded scores, not
  display text; the true all-surface-samples-covered flag takes precedence.
- A group with no generated strokes has no evaluated candidates.
- A sampled range describes consecutive qualifying rows in the tested grid.
  It does not prove feasibility at intermediate, untested X values.

Each completed generation saves a separate JSON file in:
```
${XDG_DATA_HOME:-$HOME/.local/share}/openarmx-painting-robot/world_x_candidates/
```

The result report shows the file path, candidate counts, scores and ranges.
The archive includes exact X values in metres, the scan bounds and resolution,
the configured product and Robot 1 transforms, sprayer settings, geometry
tilt, waypoint spacing, CAD/classification SHA-256, and per-group original
and post-filter route signatures. The private archive ID accompanies generated
records through Finish Spray without adding CSV/plan/joint-array fields.

The status is always GEOMETRIC_CANDIDATES_ONLY. Future analysis must confirm
the source route and context still match (including edits, filtering or
selection of only a subset of strokes), and independently run all the original
Analyse Trajectory 2 checks at each attempted X. No interpolation, automatic
movement or execution permission is provided. The existing Analyse Trajectory
2 button does not search or consume the archives yet.
