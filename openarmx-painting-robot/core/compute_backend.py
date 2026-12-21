"""Shared GUI/ROS optional compute backend."""
from pathlib import Path
import sys

_REACHABILITY=str(Path(__file__).resolve().parents[2]/"reachability")
if _REACHABILITY not in sys.path:
    sys.path.insert(0,_REACHABILITY)
from Compute_Backend import get_backend, triangle_points, cone_proposal_mask, MODES
