# OpenArmX sequential workflow

## Files

- `Main.py`: runs the two stages in sequence.
- `Config.py`: default paths and transform parameters.
- `Coordinate_Transform.py`: coordinate transformation; also runnable alone.
- `Reachability_Search.py`: put your original second ROS 2 / MoveIt script here unchanged.

The second script is intentionally kept as a separate process. This preserves its
standalone execution and ROS 2 lifecycle, while allowing Main.py to pass the
transformed CSV to it automatically.

## Dependencies

The environment needs the packages used by the original scripts:
`numpy`, `pandas`, `scipy`, plus the ROS 2 / MoveIt Python packages and
OpenArmX workspace.

Run from a terminal after sourcing ROS 2 and the OpenArmX workspace.

## Run the complete pipeline

```bash
python3 Main.py \
  --input-csv 1216_new.csv \
  --transformed-csv 1216_new_world.csv \
  --position 0.35 0.65 0.4 \
  --rpy-deg 126.2 17 -73 \
  --frame world \
  --report-csv openarmx_left_sequential_path_report.csv \
  --trajectory-csv openarmx_left_sequential_joint_trajectory.csv \
  --resume false
```

Additional options for the second script can be appended. For example:

```bash
python3 Main.py --input-csv 1216_new.csv \
  --position 0.35 0.65 0.4 --rpy-deg 126.2 17 -73 \
  --radius 0.05 --position-step 0.005 \
  --orientation-limit-deg 180 --orientation-step-deg 15 \
  --planning-time 2.0 --planning-attempts 3
```

Unknown options are forwarded to `Reachability_Search.py`.

## Run either stage alone

```bash
python3 Coordinate_Transform.py \
  --input-csv 1216_new.csv \
  --output-csv 1216_new_world.csv \
  --position 0.35 0.65 0.4 \
  --rpy-deg 126.2 17 -73
```

```bash
python3 Reachability_Search.py \
  --input-csv 1216_new_world.csv \
  --frame world
```

## Important frame requirement

`--frame` must identify the same physical reference frame as W in the
coordinate transform. The default `world` is correct only if W is MoveIt's
`world` frame.

The transform keeps all original CSV columns and only overwrites
`x,y,z,qx,qy,qz,qw`. In particular, `t` and `group_id` are retained.

## Resume warning

The original reachability script uses the report and trajectory CSV files as
its checkpoint. Use `--resume true` only when resuming the same transformed
input and the matching checkpoint pair. Use `--resume false` for a fresh run.

The original candidate generator accepts `max_candidates` but does not apply
that value to truncate candidates. This integration deliberately does not
change that existing behavior.
