#!/usr/bin/env python3
"""OpenArmX Robot Control Station entry point."""

from pathlib import Path
import runpy

# Set the domain before importing any Qt/ROS-dependent application modules.
runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "ros_network.py"))["bootstrap"]("control")

from control_station.app import main


if __name__ == "__main__":
    raise SystemExit(main())
