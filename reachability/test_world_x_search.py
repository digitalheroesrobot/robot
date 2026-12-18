"""ROS-independent regression tests for World-X and minimum gap policy."""
import csv
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import importlib.util
import unittest
import numpy as np
from Coordinate_Transform import coordinate_transform
from Standoff_Search import distance_bounds
from World_X_Search import (WorldXContext, context_from_rows, grid_offsets,
                            hand_reach_bound, search_world_x)

@dataclass
class Target:
    row_index: int
    x: float
    y: float = 0.
    z: float = 0.
    qx: float = 0.
    qy: float = 0.
    qz: float = 0.
    qw: float = 1.

class Model:
    def __init__(self):
        self.chain = [(np.zeros(3), np.eye(3), 0, np.array([0,0,1])),
                      (np.array([1.,0,0]), np.eye(3), None, None)]
        self.queries = []
    def seeds(self, current, count):
        return iter([np.array([0.])])
    def solve(self,p,r,seed):
        self.queries.append(tuple(p))
        return (np.array([p[0]]),0.,0.,0.) if p[0]>=.109-1e-9 else None

class WorldXTests(unittest.TestCase):
    def test_nearest_grid_and_geometric_interval(self):
        np.testing.assert_allclose(list(grid_offsets(-.011,.016)),[.005,-.005,.01,-.01,.015])
        np.testing.assert_allclose(list(grid_offsets(.01,.021)),[.01,.015,.02])
        self.assertEqual(list(grid_offsets(.006,.009)),[])

    def test_world_direction_and_all_points_preserve_floor(self):
        model=Model()
        targets=[Target(1,.1),Target(2,.099)]
        result,status=search_world_x(model,targets,{1:0,2:0},
                                          WorldXContext(.59,(-1.,0.,0.)),[0.])
        self.assertEqual(status,"KINEMATIC_CANDIDATE_ONLY")
        self.assertAlmostEqual(result.offset,-.01)
        self.assertAlmostEqual(result.world_x,.58)
        self.assertEqual(result.advance,0.)
        self.assertTrue(all(p[1:]==(0.,0.) for p in model.queries))
        self.assertEqual(targets[0].x,.1)

    def test_partial_is_not_accepted_and_budget_is_explicit(self):
        model=Model()
        targets=[Target(1,.1),Target(2,.099)]
        self.assertEqual(search_world_x(model,targets,{},WorldXContext(.59,(-1.,0.,0.)),[0.],budget_s=0),
                         (None,"X_SEARCH_TIME_BUDGET_EXCEEDED"))
        def stop(): raise InterruptedError
        with self.assertRaises(InterruptedError):
            search_world_x(model,targets,{},WorldXContext(.59,(-1.,0.,0.)),[0.],stop=stop)

    def test_no_candidate_when_any_waypoint_cannot_solve(self):
        model=Model()
        original=model.solve
        model.solve=lambda p,r,seed: None if p[1]>0 else original(p,r,seed)
        targets=[Target(1,.1),Target(2,.099,.01)]
        result,status=search_world_x(model,targets,{},WorldXContext(.59,(-1.,0.,0.)),[0.])
        self.assertIsNone(result)
        self.assertEqual(status,"NO_X_CANDIDATE_FOUND")

    def test_projection_of_axial_tcp_extension(self):
        m=Model()
        m.chain[-1]=(np.array([0.,0.,.2]),np.eye(3),None,None)
        center,radius,axial=hand_reach_bound(m)
        self.assertEqual(axial,.2)
        self.assertEqual(radius,0.)
        np.testing.assert_allclose(center,[0,0,0])

    def test_bridge_metadata_and_floor_survive_transform(self):
        path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/core/trajectory_reachability.py"
        spec=importlib.util.spec_from_file_location("bridge",path)
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        records=[{"nozzle_point_product":[0,0,0],"surface_point_product":[0,0,50],
                  "quaternion_product_xyzw":[0,0,0,1],"group_id":1} for _ in range(2)]
        class Captured(Exception): pass
        def capture(command,**kwargs):
            inp=command[command.index("--input-csv")+1]
            out=command[command.index("--transformed-csv")+1]
            coordinate_transform(inp,out,[.35,.65,.4],[10,20,30])
            with open(out,newline="") as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(context_from_rows(rows),WorldXContext(.59,(-1.,0.,0.)))
            self.assertEqual(list(distance_bounds(rows).values()),[0.,0.])
            raise Captured
        with TemporaryDirectory() as tmp:
            directory=Path(tmp)
            for name in ("Main.py","Cartesian_Analysis.py","Config.py"):
                (directory/name).touch()
            kwargs=dict(robot_product_transform=np.eye(4),working_distance_mm=75,
                        product_world_x_m=.59,world_x_robot_direction=[-1.,0.,0.])
            with patch.object(module.subprocess,"Popen",side_effect=capture) as proc:
                with self.assertRaises(Captured):
                    module.analyze_interactive_trajectory(records,np.eye(4),"mm",directory,**kwargs)
                records[0]["surface_point_product"]=[0,0,49]
                with self.assertRaisesRegex(ValueError,"below the 50 mm minimum"):
                    module.analyze_interactive_trajectory(records,np.eye(4),"mm",directory,**kwargs)
                self.assertEqual(proc.call_count,1)

    def test_metadata_must_be_consistent(self):
        self.assertIsNone(context_from_rows([{}]))
        row=dict(product_world_x_m=".59",world_x_robot_dx="-1",world_x_robot_dy="0",world_x_robot_dz="0")
        with self.assertRaises(ValueError):
            context_from_rows([row,{**row,"product_world_x_m":".6"}])
