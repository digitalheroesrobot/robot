"""Exercise the real export handlers and controller contracts without Qt/ROS."""
import ast
import copy
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from test_validated_painting import (ROOT, control, LinearModel, path, poses,
                                    retime, validation_samples, validate_paint_geometry, PlanRejected)
from core.conveyor_group_report import route_signature, fixed_x_route_signature
from core.painting_plan_export import expand_fixed_x_repeats
from core.trajectory_csv_transform import transform_csv_rows


def handler(filename, name, **namespace):
    # Extract the actual production Python method rather than reproducing it.
    # Only Qt dialog/display calls are stubbed; the exporter and controller run.
    tree=ast.parse((ROOT/"openarmx-painting-robot"/filename).read_text())
    method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[method],type_ignores=[]),filename,"exec"),namespace)
    return namespace[name]


class RepeatExportTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.csv=Path(temp.name)/"final.csv"
        self.popup=SimpleNamespace(warning=Mock(),critical=Mock(),information=Mock())
        self.viewer_export=handler("ui/viewer_3d.py","_export_interactive_trajectory_csv",
            np=np,csv=csv,QMessageBox=self.popup,transform_csv_rows=transform_csv_rows,
            QFileDialog=SimpleNamespace(getSaveFileName=lambda *_:(str(self.csv),"")))
        self.main_export=handler("app/main_window.py","_export_analysis_route_csv",
            np=np,QMessageBox=self.popup,fixed_x_tilt_limit=lambda settings:settings["tilt"])
        self.records=[]
        self.candidate=dict(schema=1,status="JOINT_GEOMETRY_ONLY",robot="robot1",
            frame=control.FRAME,joint_names=control.JOINTS,model_signature="test",world_x_m=.59,
            internal_bore_speed_policy="configured_first_v1",sections=[])

    def add_group(self,points,repeat,internal=False):
        points=np.array(points,float)
        n=len(points); gid=len(self.candidate["sections"])+1
        q=np.c_[points,np.zeros((n,4))]
        p=np.c_[points,np.tile([0.,0.,0.,1.],(n,1))].tolist()
        for point in points:
            self.records.append(dict(group_id=gid,stroke_id=gid-1,_repeat_count=repeat,
                nozzle_point_product=point*1000.,surface_point_product=point*1000.+[0,0,-50.],
                spray_direction_product=np.array([0.,0.,-1.]),
                quaternion_product_xyzw=np.array([0.,0.,0.,1.]),spray_on=True,
                surface_point_source="INTERNAL_BORE_SURFACE" if internal else "EXTERIOR"))
        self.candidate["sections"].append(dict(section=gid,poses=p,source_rows=list(range(n)),
            internal_bore=internal,painting_speed_mm_s=75. if internal else 150.,
            segments=[dict(kind="paint",positions=q.tolist())]))

    def viewer(self):
        viewer=SimpleNamespace(_interactive_spray_records=self.records,
            _robot_motion_settings={"painting_speed_mm_s":150.},_selected_robot_name="robot1",
            _get_source_mm_factor=lambda:1.,get_robot_product_transform=lambda:np.eye(4),
            recorded_path_status_label=SimpleNamespace(setText=Mock()))
        viewer._export_interactive_trajectory_csv=lambda **kw:self.viewer_export(viewer,**kw)
        return viewer

    def export(self):
        self.assertTrue(self.viewer_export(self.viewer(),painting_plan=self.candidate))
        self.popup.critical.assert_not_called()
        with self.csv.open() as f: rows=list(csv.DictReader(f))
        job=control.load_job(self.csv)
        joint=json.loads(Path(str(self.csv)+".joints.json").read_text())
        self.assertEqual(job["csv_sha256"],hashlib.sha256(self.csv.read_bytes()).hexdigest())
        return rows,job,joint

    def test_open_3x_actual_export_and_controller_math(self):
        self.add_group(np.c_[np.linspace(0.,.3,61),np.zeros((61,2))],3)
        candidate_before=copy.deepcopy(self.candidate)
        rows,job,joint=self.export()
        self.assertEqual(len(rows),181)
        self.assertEqual({r["group_id"] for r in rows},{"1"})
        self.assertEqual([s["group_id"] for s in job["sections"]],["1"])
        q=self.candidate["sections"][0]["segments"][0]["positions"]
        self.assertEqual(joint,[dict(group_id="1",velocity="0.15",joints=q+q[::-1][1:]+q[1:])])
        self.assertEqual(self.candidate,candidate_before)
        model=LinearModel(); v=np.ones(7); a=np.ones(7)*2
        def prepare(points,targets):
            self.assertIsNotNone(targets) # exact reversal needs no connector
            result=retime(points,model,v,a,paint_speed=.15)
            validate_paint_geometry(result,model,targets,list(validation_samples(result)))
            return result
        queue=control.make_queue(job,np.zeros(7),lambda *_:self.fail("unexpected transfer"),prepare)
        self.assertEqual([(k,g) for k,g,_ in queue],[("paint","1")]*3)
        for _,_,plan in queue:
            np.testing.assert_allclose(plan["velocities"][[0,-1]],0.)
            np.testing.assert_allclose(plan["accelerations"][[0,-1]],0.)
        runtime=SimpleNamespace(model=model,velocity=v,acceleration=a,jerk=None,
            args=SimpleNamespace(spray_off_speed_factor=.1),checked=set(),check_cancel=lambda:None,
            validity=Mock(),real_motion=False)
        physical=control.Runtime.prepare_physical_queue(runtime,queue,job["sections"])
        self.assertEqual([gid for _,gid,_ in physical],["1"]*3)

    def test_closed_and_mixed_speed_groups(self):
        theta=np.linspace(0,2*np.pi,65)
        self.add_group(np.c_[.1*np.cos(theta),.1*np.sin(theta),np.zeros(len(theta))],3)
        self.add_group([[0,0,.1],[0,0,.2]],2,internal=True)
        rows,job,joint=self.export()
        self.assertEqual(len(rows),65*3-2+3)
        self.assertEqual([j["velocity"] for j in joint],["0.15","0.075"])
        q=self.candidate["sections"][0]["segments"][0]["positions"]
        self.assertEqual(joint[0]["joints"],q+q[1:]+q[1:])
        self.assertEqual(joint[1]["joints"],self.candidate["sections"][1]["segments"][0]["positions"]+
                         [self.candidate["sections"][1]["segments"][0]["positions"][0]])
        self.assertTrue(all(s.get("entry_policy")=="plan_at_runtime" for s in job["sections"][1:]))
        self.assertTrue(all(len(s["segments"])==1 for s in job["sections"][1:]))
        self.assertEqual([s["internal_bore"] for s in job["sections"]],[False,True])
        self.assertEqual(len(control.painting_passes(job["sections"][0])),1)
        self.assertEqual(len(control.painting_passes(job["sections"][1])),2)

    def test_closed_3x_continuous_retime(self):
        theta=np.linspace(0,2*np.pi,201)
        self.add_group(np.c_[.1*np.cos(theta),.1*np.sin(theta),np.zeros(len(theta))],3)
        rows,job,joint=self.export()
        self.assertEqual(len(rows),601)
        self.assertEqual(len(job["sections"]),1)
        self.assertEqual(len(joint[0]["joints"]),601)
        model=LinearModel(); v=np.ones(7)*2; a=np.ones(7)*10
        def prepare(points,targets):
            result=retime(points,model,v,a,paint_speed=.15)
            validate_paint_geometry(result,model,targets,list(validation_samples(result)))
            return result
        start=job["sections"][0]["segments"][0]["positions"][0]
        queue=control.make_queue(job,start,lambda *_:self.fail("unexpected transfer"),prepare)
        self.assertEqual([(kind,gid) for kind,gid,_ in queue],[("paint","1")])

    def test_circular_seam_must_close_in_pose_and_joint_state(self):
        theta=np.linspace(0,2*np.pi,65)
        self.add_group(np.c_[.1*np.cos(theta),.1*np.sin(theta),np.zeros(len(theta))],3)
        section=self.candidate["sections"][0]
        section["segments"][0]["positions"][-1][6]=.01
        with self.assertRaisesRegex(ValueError,"seam does not close"):
            expand_fixed_x_repeats(self.candidate,self.records)
        self.assertFalse(self.viewer_export(self.viewer(),painting_plan=self.candidate))
        self.assertFalse(self.csv.exists())
        section["segments"][0]["positions"][-1][6]=0.
        section["poses"][-1][0]+=.00001
        with self.assertRaisesRegex(ValueError,"seam does not close"):
            expand_fixed_x_repeats(self.candidate,self.records)

    def test_reversal_metadata_cannot_hide_unanalysed_motion(self):
        self.add_group([[0,0,0],[.1,0,0]],3)
        _,job,_=self.export()
        section=job["sections"][0]
        section["segments"][0]["positions"][-1][6]=.1
        with self.assertRaisesRegex(PlanRejected,"differs from analysed geometry"):
            control.painting_passes(section)
        section["segments"][0]["positions"][-1][6]=0.
        section["repeat_reversal"]["count"]=2
        with self.assertRaisesRegex(PlanRejected,"count mismatch"):
            control.painting_passes(section)

    def test_changing_repeat_keeps_fixed_x_state_but_not_moving_state(self):
        self.add_group([[0,0,0],[.1,0,0]],1)
        mesh=object(); settings=("mm",50.,150.,5.)
        state=dict(mesh=mesh,robot="robot1",settings=settings,tilt_setting=45.,
                   signature=fixed_x_route_signature(self.records),transform=np.eye(4),
                   complete=True,painting_plan=self.candidate)
        moving=route_signature(self.records)
        viewer=self.viewer()
        app=SimpleNamespace(viewer=viewer,_operation_running=False,_fixed_x_export_requested=True,
            current_mesh=mesh,selected_robot="robot1",robot_settings={"tilt":45.},
            _fixed_x_export_state=state,_conveyor_motion_settings_snapshot=lambda:settings,
            _get_selected_robot_product_transform=lambda:np.eye(4),_export_current_route_csv=Mock())
        for r in self.records: r["_repeat_count"]=3
        self.assertEqual(fixed_x_route_signature(self.records),state["signature"])
        self.assertNotEqual(route_signature(self.records),moving)
        self.assertTrue(self.main_export(app,offer_revalidation=False))
        self.assertEqual(len(control.load_job(self.csv)["sections"]),1)
        app._export_current_route_csv.assert_not_called()
        # Geometry, repeat inconsistency, changed settings and pose all block reuse.
        self.records[0]["nozzle_point_product"][0]+=1
        self.main_export(app,offer_revalidation=False)
        app._export_current_route_csv.assert_called_once()
        self.records[0]["nozzle_point_product"][0]-=1
        self.records[0]["_repeat_count"]=2
        with self.assertRaises(ValueError): fixed_x_route_signature(self.records)
        self.records[0]["_repeat_count"]=3
        app._get_selected_robot_product_transform=lambda:np.diag([1.,1.,1.,2.])
        self.main_export(app,offer_revalidation=False)
        self.assertEqual(app._export_current_route_csv.call_count,2)

    def test_mismatched_geometry_rejected_and_no_sidecars(self):
        self.add_group([[0,0,0],[.1,0,0]],3)
        self.records[0]["nozzle_point_product"][0]+=10
        self.viewer_export(self.viewer(),painting_plan=self.candidate)
        self.assertFalse(Path(str(self.csv)+".plan.json").exists())
        self.assertFalse(Path(str(self.csv)+".joints.json").exists())

    def test_repeat_counts_and_off_rows_rejected(self):
        self.add_group([[0,0,0],[.1,0,0]],3)
        for bad in (0,100,True,2.5,"3"):
            self.records[0]["_repeat_count"]=bad
            with self.assertRaises(ValueError): expand_fixed_x_repeats(self.candidate,self.records)
        self.records[0]["_repeat_count"]=3
        self.records[0]["spray_on"]=False
        with self.assertRaises(ValueError): expand_fixed_x_repeats(self.candidate,self.records)

    def test_repeat_preflight_does_not_ignore_rejection(self):
        self.add_group(np.c_[np.linspace(0.,.3,61),np.zeros((61,2))],3)
        _,job,_=self.export()
        calls=[]
        def prepare(points,targets):
            calls.append(points)
            if len(calls)==2: raise PlanRejected("simulated invalid reversed path")
            return dict(positions=points)
        with self.assertRaisesRegex(PlanRejected,"invalid reversed path"):
            control.make_queue(job,np.zeros(7),lambda *_:self.fail("unexpected transfer"),prepare)
        self.assertEqual(len(calls),2)

if __name__=="__main__": unittest.main()
