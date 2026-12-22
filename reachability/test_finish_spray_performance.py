"""Headless regression tests for Finish Spray Path hot loops."""
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkFiltersModeling import vtkCollisionDetectionFilter
from vtkmodules.vtkFiltersSources import vtkSphereSource

# Extract only dependency-free viewer methods; no Qt display is required.
VIEWER=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/ui/viewer_3d.py"


def method(name):
    node=next(n for n in ast.walk(ast.parse(VIEWER.read_text()))
              if isinstance(n,ast.FunctionDef) and n.name==name)
    node.decorator_list=[]
    namespace=dict(np=np,vtkCollisionDetectionFilter=vtkCollisionDetectionFilter)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(VIEWER),"exec"),namespace)
    return namespace[name]


def matrix(values):
    result=vtkMatrix4x4()
    for i in range(4):
        for j in range(4):
            result.SetElement(i,j,float(values[i,j]))
    return result


def sphere(center,radius=1.,resolution=40):
    source=vtkSphereSource()
    source.SetCenter(*center)
    source.SetRadius(radius)
    source.SetThetaResolution(resolution)
    source.SetPhiResolution(resolution)
    source.Update()
    mesh=source.GetOutput()
    mesh.n_cells=mesh.GetNumberOfCells()
    return mesh


class FinishPerformanceTests(unittest.TestCase):
    def test_collision_filter_reuse_and_invalidation(self):
        check=method("_interactive_check_gun_collision")
        viewer=SimpleNamespace(_interactive_spray_surface=sphere((0,0,0)),
            _interactive_spray_transform=np.eye(4),
            _interactive_sprayer_profile={"gun_collision_clearance_mm":.001},
            _get_source_mm_factor=lambda:1.,_interactive_matrix4x4=matrix)
        previous=None
        for i,x in enumerate((.95,3.,.95,3.)):
            self.assertEqual(check(viewer,sphere((x,0,0),.3,20)),i%2==0)
            current=viewer._interactive_spray_collision_filter
            if previous is not None:self.assertIs(current,previous)
            previous=current
        viewer._interactive_spray_transform[0,3]=3.
        self.assertTrue(check(viewer,sphere((3.95,0,0),.3,20)))
        self.assertIsNot(viewer._interactive_spray_collision_filter,previous)
        previous=viewer._interactive_spray_collision_filter
        viewer._interactive_sprayer_profile["gun_collision_clearance_mm"]=.002
        self.assertTrue(check(viewer,sphere((3.95,0,0),.3,20)))
        self.assertIsNot(viewer._interactive_spray_collision_filter,previous)
        previous=viewer._interactive_spray_collision_filter
        viewer._interactive_spray_surface.Modified()
        self.assertTrue(check(viewer,sphere((3.95,0,0),.3,20)))
        self.assertIsNot(viewer._interactive_spray_collision_filter,previous)
        previous=viewer._interactive_spray_collision_filter
        viewer._interactive_spray_surface=sphere((8,0,0))
        self.assertFalse(check(viewer,sphere((3.95,0,0),.3,20)))
        self.assertIsNot(viewer._interactive_spray_collision_filter,previous)

    def test_route_preview_uses_saved_cruise(self):
        metrics=method("_build_interactive_route_metrics")
        records=[dict(nozzle_point_product=np.array([x,0,0]),stroke_id=1,
                      _atx_target_speed_mm_s=50.) for x in (0,10,20)]
        viewer=SimpleNamespace(_get_source_mm_factor=lambda:1.,
                               _robot_motion_settings={"painting_speed_mm_s":150.})
        result=metrics(viewer,records)
        self.assertEqual(result["atx_speeds_mm_s"],[50.])
        self.assertAlmostEqual(result["estimated_duration_s"],.4)
        self.assertAlmostEqual(result["spray_distance_mm"],20.)


if __name__=="__main__":unittest.main()
