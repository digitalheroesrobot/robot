"""
Contract tests for Phase 2C voxel click mapping.

The click handler in ReachabilityVoxels.tsx now:
    1. raycasts the instanced mesh directly to get the full ordered hit list
    2. maps instanceId -> flatIdx via sortedIndices
    3. skips voxels hidden by clip planes
    4. returns the first visible flatIdx

These tests verify that the Python-side reachability index values produce the
expected sortedIndices ordering — i.e., that the instanceId → flatIdx mapping
is invertible and correct.
"""
from __future__ import annotations

import numpy as np
import pytest


def sorted_indices(scalar_values: np.ndarray, show_zero: bool = False) -> list[int]:
    """Mirror of the useMemo in ReachabilityVoxels.tsx that builds sortedIndices.

    Returns voxel flat indices sorted by scalar_values descending, optionally
    filtering out zero-valued voxels.
    """
    indices = [i for i in range(len(scalar_values))
               if show_zero or scalar_values[i] > 0]
    indices.sort(key=lambda i: scalar_values[i], reverse=True)
    return indices


# ── Core mapping correctness ──────────────────────────────────────────────────

def test_sorted_indices_descending():
    """sortedIndices must be in descending order of scalar value."""
    values = np.array([0.1, 0.5, 0.3, 0.9, 0.0], dtype=np.float32)
    si = sorted_indices(values, show_zero=False)
    sorted_vals = [values[i] for i in si]
    assert sorted_vals == sorted(sorted_vals, reverse=True)


def test_instance_id_to_flat_idx_roundtrip():
    """sortedIndices[instanceId] must return the flat voxel index for that instance."""
    values = np.array([0.2, 0.8, 0.5, 0.1, 0.9], dtype=np.float32)
    si = sorted_indices(values, show_zero=False)
    # instanceId 0 → highest value voxel
    assert values[si[0]] == pytest.approx(0.9)   # flat idx 4
    assert values[si[1]] == pytest.approx(0.8)   # flat idx 1
    assert values[si[2]] == pytest.approx(0.5)   # flat idx 2
    assert values[si[3]] == pytest.approx(0.2)   # flat idx 0
    # flat idx 3 (value=0.1) is last
    assert values[si[-1]] == pytest.approx(0.1)


def test_zero_voxels_excluded_by_default():
    """Voxels with value 0 must not appear in sortedIndices when show_zero=False."""
    values = np.array([0.0, 0.5, 0.0, 0.3], dtype=np.float32)
    si = sorted_indices(values, show_zero=False)
    assert 0 not in si
    assert 2 not in si
    assert set(si) == {1, 3}


def test_zero_voxels_included_when_show_zero():
    """All voxels must appear in sortedIndices when show_zero=True."""
    values = np.array([0.0, 0.5, 0.0, 0.3], dtype=np.float32)
    si = sorted_indices(values, show_zero=True)
    assert len(si) == 4
    assert set(si) == {0, 1, 2, 3}


def test_all_zero_produces_empty_without_show_zero():
    """All-zero reachability must yield no clickable voxels by default."""
    values = np.zeros(10, dtype=np.float32)
    si = sorted_indices(values, show_zero=False)
    assert len(si) == 0


def test_instance_id_is_contiguous():
    """instanceIds 0..len(si)-1 must all map to valid flat indices."""
    rng = np.random.default_rng(0)
    values = rng.random(100).astype(np.float32)
    values[:20] = 0.0   # some zero voxels
    si = sorted_indices(values, show_zero=False)
    # Every instanceId in [0, len(si)) must map to a valid flat index
    for instance_id in range(len(si)):
        flat_idx = si[instance_id]
        assert 0 <= flat_idx < len(values)
        assert values[flat_idx] > 0


def test_flat_idx_to_instance_id_invertible():
    """Given a flat_idx, we can recover the instanceId by searching sortedIndices."""
    values = np.array([0.4, 0.9, 0.1, 0.6], dtype=np.float32)
    si = sorted_indices(values, show_zero=False)
    inv = {flat_idx: instance_id for instance_id, flat_idx in enumerate(si)}
    # The highest-value voxel (flat_idx=1) must be at instanceId 0
    assert inv[1] == 0
    # The second-highest (flat_idx=3) must be at instanceId 1
    assert inv[3] == 1


# ── Clip-plane guard and filtering ───────────────────────────────────────────

def is_visible(center_three: tuple, clip_planes: list[tuple]) -> bool:
    """Mirror of the per-voxel clip test in handlePointerDown.

    clip_planes: list of (normal_xyz, constant) tuples.
    A point is visible when dot(normal, point) + constant >= 0 for every plane.
    """
    x, y, z = center_three
    for (nx, ny, nz), c in clip_planes:
        if nx * x + ny * y + nz * z + c < 0:
            return False
    return True


def simulate_click(intersections: list[int], si: list[int],
                   voxel_centers_three: dict[int, tuple],
                   clip_planes: list[tuple]) -> int | None:
    """Mirror of handlePointerDown: iterate intersections, return first visible flatIdx."""
    for instance_id in intersections:
        flat_idx = si[instance_id]
        if flat_idx not in voxel_centers_three:
            continue
        if is_visible(voxel_centers_three[flat_idx], clip_planes):
            return flat_idx
    return None


def test_click_only_fires_with_clip_planes():
    """The handler must be a no-op when no clip planes are active."""
    fired: list[int] = []
    values = np.array([0.5, 0.8, 0.3], dtype=np.float32)
    si = sorted_indices(values)

    def handler(instance_id: int, clip_planes: list):
        if not clip_planes:
            return
        fired.append(si[instance_id])

    handler(0, [])
    assert fired == [], "Callback must not fire without clip planes"

    handler(0, [((0, -1, 0), 1.0)])
    assert fired == [si[0]], "Callback must fire with clip planes"


def test_clipped_voxel_is_skipped():
    """A voxel behind a clip plane must not be selected even if hit first by raycasting."""
    # One clip plane: x <= 0.5  →  normal=(-1,0,0), constant=0.5
    clip_planes = [((-1, 0, 0), 0.5)]
    si = [2, 0, 1]   # instance 0→flat 2, instance 1→flat 0, instance 2→flat 1
    centers = {
        2: (0.8, 0.0, 0.0),   # instance 0: x=0.8, clipped (x > 0.5)
        0: (0.3, 0.0, 0.0),   # instance 1: x=0.3, visible
        1: (0.1, 0.0, 0.0),   # instance 2: x=0.1, visible
    }
    # Raycaster returns instances 0, 1, 2 in order; instance 0 is clipped
    result = simulate_click([0, 1, 2], si, centers, clip_planes)
    assert result == 0, f"Expected flat_idx=0 (first visible), got {result}"


def test_full_hit_list_reaches_visible_voxel_beyond_truncated_event_hits():
    """Dense grids need the full raycast hit list, not just the first few event hits."""
    clip_planes = [((-1, 0, 0), 0.5)]   # x <= 0.5
    si = [5, 4, 3, 2]
    centers = {
        5: (0.9, 0.0, 0.0),   # clipped
        4: (0.8, 0.0, 0.0),   # clipped
        3: (0.7, 0.0, 0.0),   # clipped
        2: (0.4, 0.0, 0.0),   # first visible voxel, but deeper in the stack
    }

    truncated_event_hits = [0, 1, 2]
    full_raycast_hits = [0, 1, 2, 3]

    assert simulate_click(truncated_event_hits, si, centers, clip_planes) is None
    assert simulate_click(full_raycast_hits, si, centers, clip_planes) == 2


def test_all_clipped_returns_none():
    """If every intersected voxel is behind the clip plane, no voxel is selected."""
    clip_planes = [((-1, 0, 0), 0.0)]   # x <= 0
    si = [0, 1]
    centers = {0: (0.5, 0, 0), 1: (0.3, 0, 0)}   # both x > 0, clipped
    result = simulate_click([0, 1], si, centers, clip_planes)
    assert result is None


def test_first_visible_wins():
    """The nearest visible voxel (not just the nearest voxel) is selected."""
    clip_planes = [((0, -1, 0), 0.5)]   # y <= 0.5
    si = [3, 1, 2]
    centers = {
        3: (0.0, 0.9, 0.0),   # instance 0: y=0.9, clipped
        1: (0.0, 0.2, 0.0),   # instance 1: y=0.2, visible ← should win
        2: (0.0, 0.1, 0.0),   # instance 2: y=0.1, visible
    }
    result = simulate_click([0, 1, 2], si, centers, clip_planes)
    assert result == 1
