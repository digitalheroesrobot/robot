"""Offline contracts and math, no ROS, controller or hardware."""
import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"openarmx-painting-robot"))
from core.painting_plan_export import write_plan
from Painting_Timing import retime,validation_samples,validate_paint_geometry,PlanRejected
spec=importlib.util.spec_from_file_location("validated",ROOT/"openarmx-control/scripts/openarmx_validated_painting.py")
control=importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)


class LinearModel:
    lower=np.full(7,-2.)
    upper=np.full(7,2.)
    def fk(self,q):
        jac=np.zeros((3,7))
        jac[:3,:3]=np.eye(3)
        return np.asarray(q[:3]),np.eye(3),jac,np.zeros((3,7))


def path(x):
    return np.column_stack([np.asarray(x),np.zeros((len(x),6))])


def poses(x):
    return [[float(v),0.,0.,0.,0.,0.,1.] for v in x]


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.model=LinearModel()
        self.v=np.ones(7)
        self.a=np.ones(7)*2
        self.q=path(np.linspace(0.,.3,61))
        self.poses=poses(np.linspace(0.,.3,61))
    def test_cruise_speed_and_zero_endpoints(self):
        p=retime(self.q,self.model,self.v,self.a,paint_speed=.15)
        self.assertTrue(np.allclose(p["velocities"][[0,-1]],0.))
        self.assertTrue(np.allclose(p["accelerations"][[0,-1]],0.))
        samples=list(validation_samples(p))
        validate_paint_geometry(p,self.model,self.poses,samples)
    def test_velocity_limit_rejects_not_slows(self):
        with self.assertRaises(PlanRejected):
            retime(self.q,self.model,self.v*.05,self.a,paint_speed=.15)
    def test_acceleration_limit_rejects_not_slows(self):
        with self.assertRaises(PlanRejected):
            retime(self.q,self.model,self.v,self.a*.00001,paint_speed=.15)
    def test_short_stroke_rejects_impossible_ramp(self):
        with self.assertRaises(PlanRejected):
            retime(path([0,.001]),self.model,self.v,self.a,paint_speed=.15)
    def test_bad_geometric_path_rejects(self):
        p=retime(self.q,self.model,self.v,self.a,paint_speed=.15)
        wrong=np.asarray(self.poses)
        wrong[20,1]=.02
        with self.assertRaises(PlanRejected):
            validate_paint_geometry(p,self.model,wrong,list(validation_samples(p)))
    def test_wrong_orientation_rejects(self):
        p=retime(self.q,self.model,self.v,self.a,paint_speed=.15)
        wrong=np.asarray(self.poses)
        wrong[20,3:]=Rotation.from_euler("z",90,degrees=True).as_quat()
        with self.assertRaises(PlanRejected):
            validate_paint_geometry(p,self.model,wrong,list(validation_samples(p)))
    def test_transfer_may_retime_without_paint_target(self):
        p=retime(path([0,.01,.02]),self.model,self.v*.1,self.a)
        self.assertIsNotNone(p)
        self.assertFalse(p["paint"])
    def test_joint_limit_rejection(self):
        with self.assertRaises(PlanRejected):
            retime(path([2.1,2.2]),self.model,self.v,self.a,paint_speed=.15)


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.csv=Path(self.tmp.name)/"route.csv"
        self.rows=[dict(zip(("x","y","z","qx","qy","qz","qw"),pose),t=i*.01,group_id="1") for i,pose in enumerate(poses([0,.1]))]
        with self.csv.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=["t","x","y","z","qx","qy","qz","qw","group_id"])
            writer.writeheader();writer.writerows(self.rows)
        self.data={"schema":1,"status":"JOINT_GEOMETRY_ONLY","robot":"robot1","frame":control.FRAME,
                   "joint_names":control.JOINTS,"model_signature":"test","world_x_m":.59,
                   "sections":[{"section":7,"poses":poses([0,.1]),"segments":[{"kind":"paint","positions":path([0,.1]).tolist()}]}]}
        self.mesh=SimpleNamespace(vertices=[[0,0,0],[1,0,0],[0,1,0],[0,0,1]],
             faces=[[0,1,2],[0,3,1],[1,3,2],[2,3,0]],is_watertight=True)
        self.records=[{},{}]
    def export(self):
        return write_plan(self.csv,self.rows,self.data,self.records,self.mesh,1.,np.eye(4),150.)
    def test_export_and_load(self):
        self.export()
        plan=control.load_job(self.csv)
        self.assertEqual(plan["sections"][0]["group_id"],"1")
        self.assertEqual(plan["painting_speed_mm_s"],150.)
    def test_csv_edit_invalidates_plan(self):
        self.export()
        self.csv.write_text(self.csv.read_text()+"\n")
        with self.assertRaises(PlanRejected):
            control.load_job(self.csv)
    def test_repeat_not_approved(self):
        self.records[0]["_repeat_count"]=2
        with self.assertRaises(ValueError): self.export()
    def test_open_mesh_not_approved(self):
        self.mesh.is_watertight=False
        with self.assertRaises(ValueError): self.export()
    def test_pose_edit_rejected(self):
        self.rows[0]["x"]=.02
        with self.assertRaises(ValueError): self.export()
    def test_quaternion_sign_equivalent(self):
        self.rows[0]["qw"]=-1.
        self.export()
    def test_queue_no_replan_for_matching_start(self):
        self.export()
        job=control.load_job(self.csv)
        def forbidden(*a): self.fail("Unexpected replan")
        queue=control.make_queue(job,np.zeros(7),forbidden,
            lambda p,pose: {"positions":np.asarray(p)})
        self.assertEqual([x[0] for x in queue],["paint"])
    def test_new_start_only_joint_approach(self):
        self.export()
        job=control.load_job(self.csv)
        calls=[]
        def approach(a,b):
            calls.append((a,b))
            return [a,b]
        queue=control.make_queue(job,path([-.1])[0],approach,
            lambda p,pose: {"positions":np.asarray(p)})
        self.assertEqual([x[0] for x in queue],["approach","paint"])
        self.assertEqual(len(calls),1)
        np.testing.assert_array_equal(calls[0][1],np.zeros(7))
    def test_disconnected_second_group_blocks_job(self):
        self.export()
        job=control.load_job(self.csv)
        second=json.loads(json.dumps(job["sections"][0]))
        second["group_id"]="2"
        job["sections"].append(second)
        with self.assertRaises(PlanRejected):
            control.make_queue(job,np.zeros(7),lambda a,b:[a,b],
                lambda p,pose: {"positions":np.asarray(p)})
    def test_missing_paint_blocks_job(self):
        self.export()
        job=control.load_job(self.csv)
        with self.assertRaises(PlanRejected):
            control.make_queue(job,np.zeros(7),lambda a,b:[a,b],lambda p,pose:None)


if __name__=="__main__":
    unittest.main()
