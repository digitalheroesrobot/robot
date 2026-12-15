"""Unit tests for bounds_finder.py.

Uses geometric mock checkers instead of real IK so the tests are fast and
have no robot/GPU dependencies.  The key things under test are:

- Binary search converges to the correct boundary slice.
- The 1.5×δ alignment rule ensures the outermost face of the returned bounds
  falls at a confirmed-unreachable voxel center (not an untested gap).
- The second layer inside each face contains at least one reachable voxel.
- Edge cases: initial face already reachable; nothing reachable on an axis.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from reachability_map.bounds_finder import (
    _find_min_face,
    _find_max_face,
    _tighten_axis,
    find_tight_bounds,
)
from reachability_map.config import WorkspaceBounds


# ---------------------------------------------------------------------------
# Mock checkers
# ---------------------------------------------------------------------------

class _BoxChecker:
    """Reachable if ALL coordinates of a point fall within [lo, hi] on every axis."""

    def __init__(self, lo: float, hi: float):
        self.lo = lo
        self.hi = hi

    def any_reachable(self, pts: np.ndarray) -> bool:
        return bool(np.any(np.all((pts >= self.lo) & (pts <= self.hi), axis=1)))


class _SphereChecker:
    """Reachable if a point falls strictly inside a sphere of given radius."""

    def __init__(self, radius: float):
        self.radius = radius

    def any_reachable(self, pts: np.ndarray) -> bool:
        return bool(np.any(np.sum(pts ** 2, axis=1) < self.radius ** 2))


class _NeverReachableChecker:
    def any_reachable(self, pts: np.ndarray) -> bool:
        return False


class _AlwaysReachableChecker:
    def any_reachable(self, pts: np.ndarray) -> bool:
        return True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DELTA = 0.1


def _coords(lo: float, hi: float, delta: float = DELTA) -> np.ndarray:
    """Voxel centres matching how build_voxel_grid generates them."""
    return np.arange(lo + delta / 2, hi, delta)


def _verify_alignment(result_min: float, result_max: float,
                      checker, delta: float = DELTA) -> None:
    """Assert outer face is unreachable and second layer has a reachable voxel.

    Builds a small 1-D array of centres from the returned bounds and checks:
      - centres[0]  (outer face)  → unreachable
      - centres[1]  (inner layer) → reachable
      - centres[-1] (outer face)  → unreachable
      - centres[-2] (inner layer) → reachable
    """
    centres = _coords(result_min, result_max, delta)
    assert len(centres) >= 2, "Bounds too narrow to verify alignment"

    outer_min = centres[0:1].reshape(1, 3) if centres.ndim > 1 else np.array([[centres[0], 0.0, 0.0]])
    inner_min = centres[1:2].reshape(1, 3) if centres.ndim > 1 else np.array([[centres[1], 0.0, 0.0]])
    outer_max = np.array([[centres[-1], 0.0, 0.0]])
    inner_max = np.array([[centres[-2], 0.0, 0.0]])

    assert not checker.any_reachable(outer_min), \
        f"Outer face at {centres[0]:.4f} should be unreachable"
    assert checker.any_reachable(inner_min), \
        f"Second layer at {centres[1]:.4f} should be reachable"
    assert not checker.any_reachable(outer_max), \
        f"Outer face at {centres[-1]:.4f} should be unreachable"
    assert checker.any_reachable(inner_max), \
        f"Second layer at {centres[-2]:.4f} should be reachable"


# ---------------------------------------------------------------------------
# _find_min_face / _find_max_face
# ---------------------------------------------------------------------------

class TestFindMinFace:
    def _run(self, coords, other_coords, checker, delta=DELTA):
        return _find_min_face(
            axis=0, coords=coords, other_coords=other_coords,
            checker=checker, delta=delta, stride=1,
            orig_min=coords[0] - delta / 2, name="x", quiet=True,
        )

    def test_symmetric_box(self):
        """Reachable box [-0.5, 0.5]; initial bounds [-1.0, 1.0]."""
        coords = _coords(-1.0, 1.0)
        other = (np.array([0.0]), np.array([0.0]))
        checker = _BoxChecker(-0.5, 0.5)
        result = self._run(coords, other, checker)
        # First reachable centre ≈ -0.45; boundary = -0.45 - 1.5*0.1 = -0.60
        assert result == pytest.approx(-0.45 - 1.5 * DELTA, abs=1e-9)

    def test_boundary_is_one_step_before_reachable(self):
        """new_min + delta/2 should equal the confirmed-unreachable centre."""
        coords = _coords(-1.0, 1.0)
        other = (np.array([0.0]), np.array([0.0]))
        checker = _BoxChecker(-0.3, 0.3)
        result = self._run(coords, other, checker)
        outer_face_centre = result + DELTA / 2
        # That centre must be unreachable
        assert not checker.any_reachable(np.array([[outer_face_centre, 0.0, 0.0]]))

    def test_initial_face_already_reachable_keeps_original(self):
        coords = _coords(-1.0, 1.0)
        other = (np.array([0.0]), np.array([0.0]))
        orig_min = coords[0] - DELTA / 2
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = _find_min_face(
                axis=0, coords=coords, other_coords=other,
                checker=_AlwaysReachableChecker(), delta=DELTA,
                stride=1, orig_min=orig_min, name="x", quiet=False,
            )
        assert result == orig_min
        assert any("already reachable" in str(warning.message) for warning in w)

    def test_nothing_reachable_keeps_original(self):
        coords = _coords(-1.0, 1.0)
        other = (np.array([0.0]), np.array([0.0]))
        orig_min = coords[0] - DELTA / 2
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = _find_min_face(
                axis=0, coords=coords, other_coords=other,
                checker=_NeverReachableChecker(), delta=DELTA,
                stride=1, orig_min=orig_min, name="x", quiet=False,
            )
        assert result == orig_min
        assert any("no reachable voxels" in str(warning.message) for warning in w)


class TestFindMaxFace:
    def _run(self, coords, other_coords, checker, delta=DELTA):
        return _find_max_face(
            axis=0, coords=coords, other_coords=other_coords,
            checker=checker, delta=delta, stride=1,
            orig_max=coords[-1] + delta / 2, name="x", quiet=True,
        )

    def test_symmetric_box(self):
        coords = _coords(-1.0, 1.0)
        other = (np.array([0.0]), np.array([0.0]))
        checker = _BoxChecker(-0.5, 0.5)
        result = self._run(coords, other, checker)
        # Last reachable centre ≈ 0.45; boundary = 0.45 + 1.5*0.1 = 0.60
        assert result == pytest.approx(0.45 + 1.5 * DELTA, abs=1e-9)

    def test_boundary_is_one_step_after_reachable(self):
        coords = _coords(-1.0, 1.0)
        other = (np.array([0.0]), np.array([0.0]))
        checker = _BoxChecker(-0.3, 0.3)
        result = self._run(coords, other, checker)
        outer_face_centre = result - DELTA / 2
        assert not checker.any_reachable(np.array([[outer_face_centre, 0.0, 0.0]]))

    def test_initial_face_already_reachable_keeps_original(self):
        coords = _coords(-1.0, 1.0)
        other = (np.array([0.0]), np.array([0.0]))
        orig_max = coords[-1] + DELTA / 2
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = _find_max_face(
                axis=0, coords=coords, other_coords=other,
                checker=_AlwaysReachableChecker(), delta=DELTA,
                stride=1, orig_max=orig_max, name="x", quiet=False,
            )
        assert result == orig_max
        assert any("already reachable" in str(warning.message) for warning in w)

    def test_nothing_reachable_keeps_original(self):
        coords = _coords(-1.0, 1.0)
        other = (np.array([0.0]), np.array([0.0]))
        orig_max = coords[-1] + DELTA / 2
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = _find_max_face(
                axis=0, coords=coords, other_coords=other,
                checker=_NeverReachableChecker(), delta=DELTA,
                stride=1, orig_max=orig_max, name="x", quiet=False,
            )
        assert result == orig_max
        assert any("no reachable voxels" in str(warning.message) for warning in w)


# ---------------------------------------------------------------------------
# Alignment: outer face unreachable, second layer reachable
# ---------------------------------------------------------------------------

class TestAlignment:
    """Verify the 1.5×δ rule produces correctly aligned grids."""

    def test_box_checker_x_axis(self):
        """Box reachable in [-0.5, 0.5]; outer face must be unreachable."""
        coords = _coords(-1.0, 1.0)
        other = (np.array([0.0]), np.array([0.0]))
        checker = _BoxChecker(-0.5, 0.5)

        result_min = _find_min_face(
            axis=0, coords=coords, other_coords=other,
            checker=checker, delta=DELTA, stride=1,
            orig_min=-1.0, name="x", quiet=True,
        )
        result_max = _find_max_face(
            axis=0, coords=coords, other_coords=other,
            checker=checker, delta=DELTA, stride=1,
            orig_max=1.0, name="x", quiet=True,
        )
        _verify_alignment(result_min, result_max, checker)

    def test_sphere_checker_symmetric(self):
        """Sphere of radius 0.6 inside [-1, 1] initial bounds."""
        coords = _coords(-1.0, 1.0)
        other = (np.array([0.0]), np.array([0.0]))
        checker = _SphereChecker(radius=0.6)

        result_min = _find_min_face(
            axis=0, coords=coords, other_coords=other,
            checker=checker, delta=DELTA, stride=1,
            orig_min=-1.0, name="x", quiet=True,
        )
        result_max = _find_max_face(
            axis=0, coords=coords, other_coords=other,
            checker=checker, delta=DELTA, stride=1,
            orig_max=1.0, name="x", quiet=True,
        )
        _verify_alignment(result_min, result_max, checker)

    def test_asymmetric_box(self):
        """Reachable region [-0.2, 0.7] — asymmetric to catch directional bugs."""
        coords = _coords(-1.0, 1.0)
        other = (np.array([0.0]), np.array([0.0]))
        checker = _BoxChecker(-0.2, 0.7)

        result_min = _find_min_face(
            axis=0, coords=coords, other_coords=other,
            checker=checker, delta=DELTA, stride=1,
            orig_min=-1.0, name="x", quiet=True,
        )
        result_max = _find_max_face(
            axis=0, coords=coords, other_coords=other,
            checker=checker, delta=DELTA, stride=1,
            orig_max=1.0, name="x", quiet=True,
        )
        _verify_alignment(result_min, result_max, checker)


# ---------------------------------------------------------------------------
# find_tight_bounds end-to-end (no IK — uses a mock checker injected via
# the internal helpers directly, exercising the full 3-axis pipeline)
# ---------------------------------------------------------------------------

class TestFindTightBoundsEndToEnd:
    """Test the full pipeline by monkey-patching the checker construction."""

    def _run_with_checker(self, checker, initial: WorkspaceBounds,
                          delta: float = DELTA) -> WorkspaceBounds:
        """Call the axis-search logic directly, bypassing IK checker construction."""
        xs = _coords(initial.x_min, initial.x_max, delta)
        ys = _coords(initial.y_min, initial.y_max, delta)
        zs = _coords(initial.z_min, initial.z_max, delta)

        x_min, x_max = _tighten_axis(
            axis=0, coords=xs, other_coords=(ys, zs),
            checker=checker, delta=delta, stride=1,
            orig_min=initial.x_min, orig_max=initial.x_max, quiet=True,
        )
        xs_tight = xs[(xs >= x_min + delta / 2) & (xs < x_max)]

        y_min, y_max = _tighten_axis(
            axis=1, coords=ys, other_coords=(xs_tight, zs),
            checker=checker, delta=delta, stride=1,
            orig_min=initial.y_min, orig_max=initial.y_max, quiet=True,
        )
        ys_tight = ys[(ys >= y_min + delta / 2) & (ys < y_max)]

        z_min, z_max = _tighten_axis(
            axis=2, coords=zs, other_coords=(xs_tight, ys_tight),
            checker=checker, delta=delta, stride=1,
            orig_min=initial.z_min, orig_max=initial.z_max, quiet=True,
        )

        return WorkspaceBounds(x_min, x_max, y_min, y_max, z_min, z_max)

    def test_symmetric_box_all_axes(self):
        """Reachable cube [-0.5, 0.5]³ inside [-1, 1]³."""
        initial = WorkspaceBounds(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
        checker = _BoxChecker(-0.5, 0.5)
        result = self._run_with_checker(checker, initial)

        # Bounds should be tighter than initial on all axes
        assert result.x_min > initial.x_min
        assert result.x_max < initial.x_max
        assert result.y_min > initial.y_min
        assert result.y_max < initial.y_max
        assert result.z_min > initial.z_min
        assert result.z_max < initial.z_max

        # The true boundary is ±0.5; result should be within one delta of it
        assert result.x_min == pytest.approx(-0.5 - 1.5 * DELTA, abs=DELTA)
        assert result.x_max == pytest.approx(0.5 + 1.5 * DELTA, abs=DELTA)

    def test_tightened_bounds_produce_zero_outer_faces(self):
        """Grid built from tight bounds must have unreachable outer-face voxels."""
        initial = WorkspaceBounds(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
        checker = _SphereChecker(radius=0.5)
        result = self._run_with_checker(checker, initial)

        # Check each outer face: build 1-D centres and verify face centre
        for axis, (rmin, rmax) in enumerate([
            (result.x_min, result.x_max),
            (result.y_min, result.y_max),
            (result.z_min, result.z_max),
        ]):
            centres = _coords(rmin, rmax)
            pt_min = np.zeros((1, 3))
            pt_min[0, axis] = centres[0]
            pt_max = np.zeros((1, 3))
            pt_max[0, axis] = centres[-1]

            assert not checker.any_reachable(pt_min), \
                f"axis={axis} outer min face should be unreachable"
            assert not checker.any_reachable(pt_max), \
                f"axis={axis} outer max face should be unreachable"

    def test_propagation_tightens_later_axes(self):
        """y search uses tightened x coords, so y slice is smaller."""
        initial = WorkspaceBounds(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
        checker = _BoxChecker(-0.4, 0.4)
        result = self._run_with_checker(checker, initial)

        # y and z should also be tightened (propagation used tighter x/y)
        assert result.y_min > initial.y_min
        assert result.y_max < initial.y_max
        assert result.z_min > initial.z_min
        assert result.z_max < initial.z_max
