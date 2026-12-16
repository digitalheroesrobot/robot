import numpy as np
import pyvista as pv

from reachability.object_surface_map import filter_maps_at_surface_standoff


def test_position_maps_are_projected_to_the_configured_outside_standoff():
    cube = pv.Cube().triangulate()
    faces = np.asarray(cube.faces, dtype=np.int64).reshape(-1, 4)[:, 1:]
    map_data = {
        "indices": np.asarray([[0, 0, 0]], dtype=np.int32),
        "origin": np.asarray([0.0975, -0.0025, -0.0025], dtype=np.float64),
        "voxel_size": 0.005,
        "frame": "test_base",
    }
    maps = {f"robot{index}": map_data for index in range(1, 4)}
    base_transforms = {
        f"robot{index}": np.eye(4, dtype=np.float64)
        for index in range(1, 4)
    }

    points, stats = filter_maps_at_surface_standoff(
        maps=maps,
        robot_base_world_transforms=base_transforms,
        object_world_transform=np.eye(4, dtype=np.float64),
        mesh_vertices_source=np.asarray(cube.points, dtype=np.float64) * 100.0,
        mesh_faces=faces,
        standoff_mm=50.0,
        mesh_source_to_m=0.001,
        tolerance_mm=5.0,
    )

    for robot_name in ("robot1", "robot2", "robot3"):
        assert points[robot_name].shape == (1, 3)
        assert np.allclose(points[robot_name][0], [100.0, 0.0, 0.0], atol=1e-3)
        assert stats[robot_name]["paint_distance_points"] == 1


def test_surface_reachability_calculator_caches_results_until_product_pose_changes(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    import reachability.object_surface_map as surface_map

    map_loads = []
    calculations = []
    surface_builds = []

    def fake_build_surface(*args, **kwargs):
        surface_builds.append((args, kwargs))
        return object()

    def fake_load_position_maps(map_dir):
        map_loads.append(str(map_dir))
        return {"cached": True}

    def fake_filter_maps_at_surface_standoff(**kwargs):
        calculations.append(kwargs["object_world_transform"].copy())
        points = {
            name: np.asarray(
                [[kwargs["object_world_transform"][0, 3], 0.0, 0.0]],
                dtype=np.float64,
            )
            for name in surface_map.ROBOT_COLORS
        }
        stats = {
            name: {"paint_distance_points": 1}
            for name in surface_map.ROBOT_COLORS
        }
        return points, stats

    monkeypatch.setattr(surface_map, "_build_surface", fake_build_surface)
    monkeypatch.setattr(surface_map, "load_position_maps", fake_load_position_maps)
    monkeypatch.setattr(
        surface_map, "filter_maps_at_surface_standoff",
        fake_filter_maps_at_surface_standoff,
    )

    mesh = SimpleNamespace(
        vertices=np.zeros((3, 3), dtype=np.float64),
        faces=np.asarray([[0, 1, 2]], dtype=np.int64),
    )
    base_transforms = {
        name: np.eye(4, dtype=np.float64)
        for name in surface_map.ROBOT_COLORS
    }
    object_transform = np.eye(4, dtype=np.float64)
    calculator = surface_map.SurfaceReachabilityCalculator()

    assert calculator.update(
        mesh, object_transform, base_transforms, tmp_path, 50.0
    )
    assert not calculator.update(
        mesh, object_transform, base_transforms, tmp_path, 50.0
    )

    moved_transform = object_transform.copy()
    moved_transform[0, 3] = 0.25
    assert calculator.update(
        mesh, moved_transform, base_transforms, tmp_path, 50.0
    )

    assert len(map_loads) == 1
    assert len(calculations) == 2
    assert len(surface_builds) == 1
    assert np.isclose(
        calculator.points_by_robot["robot1"][0, 0], 0.25
    )
