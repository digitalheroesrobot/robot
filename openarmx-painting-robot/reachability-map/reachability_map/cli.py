from __future__ import annotations

import argparse
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from .config import ReachabilityConfig, WorkspaceBounds
from .reachability import run


def _parse_bounds(value: str) -> WorkspaceBounds:
    """Parse a comma-separated bounds string "xmin,xmax,ymin,ymax,zmin,zmax"."""
    parts = value.split(",")
    if len(parts) != 6:
        raise argparse.ArgumentTypeError(
            f"--bounds requires exactly 6 comma-separated floats, got {len(parts)}: '{value}'"
        )
    try:
        xmin, xmax, ymin, ymax, zmin, zmax = (float(p) for p in parts)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"--bounds contains non-numeric value: {e}") from e
    return WorkspaceBounds(xmin, xmax, ymin, ymax, zmin, zmax)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="reachability-map",
        description=(
            "Compute a 6-D reachability index map for a robot arm from its URDF. "
            "Samples the 3-D workspace and SO(3) orientations, runs parallel IK, "
            "and writes results to an HDF5 file."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required
    p.add_argument("--urdf", required=True, metavar="PATH",
                   help="Path to the robot URDF file.")
    p.add_argument("--gripper-link", required=True, metavar="LINK",
                   help="Name of the end-effector / gripper link in the URDF.")
    p.add_argument("--output", required=True, metavar="PATH",
                   help="Output HDF5 file path (e.g. panda_reach.h5).")

    # Grid resolution
    p.add_argument("--xyz-delta", type=float, default=0.04, metavar="M",
                   help="Voxel side length in metres.")

    # Orientation resolution — mutually exclusive
    ori = p.add_mutually_exclusive_group()
    ori.add_argument("--quat-delta", type=float, default=None, metavar="D",
                     help="Quaternion-space resolution; determines number of SO(3) samples "
                          "(default 0.5 → ~237 orientations, matching OpenRAVE).")
    ori.add_argument("--n-orientations", type=int, default=None, metavar="N",
                     help="Explicit number of SO(3) orientations to sample.")

    # Workspace bounds
    p.add_argument("--bounds", type=_parse_bounds, default=None,
                   metavar="xmin,xmax,ymin,ymax,zmin,zmax",
                   help="Workspace bounding box in metres. "
                        "Auto-estimated from FK at q_max if omitted.")

    # IK solver
    p.add_argument("--ik-solver", choices=["LM", "GN", "NR"], default="LM",
                   help="Numerical IK algorithm: Levenberg-Marquardt, Gauss-Newton, "
                        "or Newton-Raphson.")
    p.add_argument("--ik-slimit", type=int, default=100, metavar="N",
                   help="Number of random restarts per IK call.")
    p.add_argument("--ik-ilimit", type=int, default=30, metavar="N",
                   help="Max iterations per IK restart.")
    p.add_argument("--ik-tol", type=float, default=1e-6, metavar="TOL",
                   help="IK convergence tolerance.")

    # Parallelism
    p.add_argument("--workers", type=int, default=None, metavar="N",
                   help="Number of worker processes (default: os.cpu_count()).")

    # GPU
    p.add_argument("--use-gpu", action="store_true",
                   help="Use cuRobo for GPU-accelerated batched IK.")
    p.add_argument("--gpu-batch-size", type=int, default=2000, metavar="N",
                   help="Number of target poses to batch in each GPU call.")

    p.add_argument(
        "--isotropy-percentile",
        type=float,
        default=10.0,
        metavar="P",
        help="Percentile over successful orientations used to aggregate isotropy "
             "(0=min, 10=default low-tail score).",
    )

    # Tight bounds pre-pass
    p.add_argument(
        "--no-tight-bounds",
        action="store_false",
        dest="tight_bounds",
        help="Skip the tight-bounds pre-pass and use auto-estimated bounds directly.",
    )

    # Gravity
    p.add_argument(
        "--gravity",
        type=float,
        nargs=3,
        default=[0.0, 0.0, -9.81],
        metavar=("GX", "GY", "GZ"),
        help="Gravity vector in robot base frame (m/s²). "
             "Default [0 0 -9.81] = standard floor mount, z-up.",
    )
    p.add_argument(
        "--base-rotation",
        type=float, nargs=3, default=None,
        metavar=("RX", "RY", "RZ"),
        help=(
            "Mounting rotation as roll/pitch/yaw in degrees (intrinsic XYZ). "
            "Auto-computes gravity in robot base frame from world gravity [0,0,-9.81]. "
            "Override with --gravity if needed. "
            "Example wall-mount (90° around Y): --base-rotation 0 90 0"
        ),
    )
    p.add_argument(
        "--base-translation",
        type=float, nargs=3, default=None,
        metavar=("TX", "TY", "TZ"),
        help="World-frame position of robot base origin in metres (for visualisation).",
    )

    # Misc
    p.add_argument("--quiet", action="store_true",
                   help="Suppress progress output.")

    return p


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not 0.0 <= args.isotropy_percentile <= 100.0:
        parser.error("--isotropy-percentile must be between 0 and 100.")

    effective_gravity = list(args.gravity)
    if args.base_rotation is not None and args.gravity == [0.0, 0.0, -9.81]:
        R = Rotation.from_euler("xyz", args.base_rotation, degrees=True)
        effective_gravity = R.inv().apply(np.array([0.0, 0.0, -9.81])).tolist()

    # Resolve orientation defaults: if neither flag given, fall back to quat_delta=0.5
    quat_delta = args.quat_delta if args.quat_delta is not None else (
        0.5 if args.n_orientations is None else 0.5  # n_orientations takes precedence
    )

    config = ReachabilityConfig(
        urdf_path=args.urdf,
        gripper_link=args.gripper_link,
        output_path=args.output,
        xyz_delta=args.xyz_delta,
        quat_delta=quat_delta,
        n_orientations=args.n_orientations,
        bounds=args.bounds,
        ik_solver=args.ik_solver,
        ik_slimit=args.ik_slimit,
        ik_ilimit=args.ik_ilimit,
        ik_tol=args.ik_tol,
        n_workers=args.workers,
        quiet=args.quiet,
        use_gpu=args.use_gpu,
        gpu_batch_size=args.gpu_batch_size,
        tight_bounds=args.tight_bounds,
        isotropy_percentile=args.isotropy_percentile,
        gravity=effective_gravity,
        base_rotation=args.base_rotation,
        base_translation=args.base_translation,
    )

    try:
        run(config)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
