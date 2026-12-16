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
        mesh_vertices_source=np.asarray(cube.points, dtype=np.float64) * 1000.0,
        mesh_faces=faces,
        standoff_mm=50.0,
        mesh_source_to_m=0.001,
        tolerance_mm=5.0,
    )

    for robot_name in ("robot1", "robot2", "robot3"):
        assert points[robot_name].shape == (1, 3)
        assert np.allclose(points[robot_name][0], [100.0, 0.0, 0.0], atol=1e-3)
        assert stats[robot_name]["paint_distance_points"] == 1
