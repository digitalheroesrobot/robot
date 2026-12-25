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
        with self.csv.open() as f:
            reader=csv.DictReader(f)
            self.assertEqual(reader.fieldnames,["t","x","y","z","qx","qy","qz","qw","group_id"])
            rows=list(reader)
        job=control.load_job(self.csv)
        self.assertEqual(job["schema"],3)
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

    def make_reset_circle(self, count=3):
        theta=np.linspace(0,2*np.pi,201)
        self.add_group(np.c_[.1*np.cos(theta),.1*np.sin(theta),np.zeros(len(theta))],count)
        section=self.candidate["sections"][0]
        # Simulate a redundant joint branch that changes smoothly through
        # one full circle despite identical Cartesian start and end poses.
        for row,value in zip(section["segments"][0]["positions"],np.linspace(0,.05,len(theta))):
            row[6]=float(value)

    def circle_runtime(self, validity=None):
        runtime=SimpleNamespace(model=LinearModel(),velocity=np.ones(7)*2,
            acceleration=np.ones(7)*10,jerk=None,speed=.15,checked=set(),
            check_cancel=lambda:None,validity=validity or Mock(),
            args=SimpleNamespace(spray_off_speed_factor=.1),real_motion=False)
        runtime.prepare=lambda *args,**kwargs:control.Runtime.prepare(runtime,*args,**kwargs)
        runtime.prepare_paint=lambda *args:control.Runtime.prepare_paint(runtime,*args)
        return runtime

    def test_near_closed_circle_repeats_in_one_live_preflight_trajectory(self):
        theta=np.linspace(0,2*np.pi,200,endpoint=False)
        self.add_group(np.c_[.1*np.cos(theta),.1*np.sin(theta),np.zeros(len(theta))],3)
        before=copy.deepcopy(self.candidate)
        rows,job,joint=self.export()
        self.assertEqual(len(rows),600)
        self.assertEqual({r["group_id"] for r in rows},{"1"})
        self.assertEqual(len(job["sections"]),1)
        self.assertEqual(job["sections"][0]["repeat_reset"]["count"],3)
        q=before["sections"][0]["segments"][0]["positions"]
        self.assertEqual(joint,[dict(group_id="1",velocity="0.15",joints=q*3,
                                     pass_start_indices=[0,200,400])])
        self.assertEqual(self.candidate,before)
        runtime=self.circle_runtime()
        def forbidden(*_): self.fail("No seam transfer or MoveIt reanalysis allowed")
        queue=control.make_queue(job,np.array(q[0]),forbidden,runtime.prepare,
            intergroup_optimizer=forbidden,paint_prepare=runtime.prepare_paint)
        self.assertEqual([(kind,gid) for kind,gid,_ in queue],[("paint","1")])
        plan=queue[0][2]
        self.assertEqual(plan["cruise_speed"],.15)
        np.testing.assert_allclose(plan["velocities"][[0,-1]],0.)
        np.testing.assert_allclose(plan["accelerations"][[0,-1]],0.)
        # The retimer includes every copy's joint knots with nonzero speed at
        # both internal start points. No second action, dwell, or return move.
        indices=np.flatnonzero(np.max(np.abs(plan["positions"]-q[0]),axis=1)<1e-8)
        self.assertEqual(len(indices),3)
        np.testing.assert_allclose(np.linalg.norm(plan["velocities"][indices[1:],:3],axis=1),
                                   .15,rtol=.05)
        self.assertGreater(runtime.validity.call_count,0)
        physical=control.Runtime.prepare_physical_queue(runtime,queue,job["sections"])
        self.assertEqual([(kind,gid) for kind,gid,_ in physical],[("paint","1")])

    def test_coincident_tcp_different_joint_branch_rejected_without_motion(self):
        self.make_reset_circle(3)
        rows,job,joint=self.export()
        self.assertEqual(len(rows),603)
        self.assertEqual(len(joint[0]["joints"]),603)
        self.assertEqual(len(control.painting_passes(job["sections"][0])),3)
        start=job["sections"][0]["segments"][0]["positions"][0]
        approach,prepare,optimizer=Mock(),Mock(),Mock()
        with self.assertRaisesRegex(PlanRejected,"coincident TCP endpoints"):
            control.make_queue(job,start,approach,prepare,intergroup_optimizer=optimizer)
        approach.assert_not_called()
        prepare.assert_not_called()
        optimizer.assert_not_called()

    def test_collision_on_closing_edge_blocks_continuous_trajectory(self):
        theta=np.linspace(0,2*np.pi,200,endpoint=False)
        self.add_group(np.c_[.1*np.cos(theta),.1*np.sin(theta),np.zeros(len(theta))],2)
        _,job,_=self.export()
        checked=[]
        def validity(q,label,**kwargs):
            checked.append(q)
            # Obstacles only on the new closing edge; original spray pass
            # contains no samples here. Runtime calls the normal validity hook.
            if q[0]>.0999 and -.0024<q[1]<-.0007:
                raise PlanRejected("simulated collision at circular seam")
        runtime=self.circle_runtime(validity)
        start=job["sections"][0]["segments"][0]["positions"][0]
        approach,optimizer=Mock(),Mock()
        with self.assertRaisesRegex(PlanRejected,"continuous circular repeat rejected.*collision"):
            control.make_queue(job,start,approach,runtime.prepare,intergroup_optimizer=optimizer,
                               paint_prepare=runtime.prepare_paint)
        self.assertTrue(checked)
        approach.assert_not_called()
        optimizer.assert_not_called()

    def test_abrupt_circle_seam_orientation_rejected(self):
        theta=np.linspace(0,2*np.pi,200,endpoint=False)
        self.add_group(np.c_[.1*np.cos(theta),.1*np.sin(theta),np.zeros(len(theta))],2)
        _,job,_=self.export()
        section=job["sections"][0]
        for index in (0,200):
            for i in range(index,index+100):
                section["poses"][i][3:]=[0.,0.,1.,0.]
        with self.assertRaisesRegex(PlanRejected,"orientation change"):
            control.execution_painting_passes(section)

    def make_overlap_circle(self, count=3, roll_deg=1.8):
        # A nearly closed circle that overshoots ~0.2 mm, with a different
        # axial roll at the duplicated endpoint. A duplicate initial joint
        # knot reproduces the real capture_section output.
        from scipy.spatial.transform import Rotation
        theta=np.linspace(0,2*np.pi+.002,201)
        self.add_group(np.c_[.1*np.cos(theta),.1*np.sin(theta),np.zeros(len(theta))],count)
        section=self.candidate["sections"][0]
        for i,(p,q) in enumerate(zip(section["poses"],section["segments"][0]["positions"])):
            a=np.radians(roll_deg)*i/(len(theta)-1)
            quat=Rotation.from_euler("z",a).as_quat()
            p[3:]=quat.tolist()
            self.records[i]["quaternion_product_xyzw"]=quat
            q[6]=float(a/10.)
        q=section["segments"][0]["positions"]
        q.insert(0,list(q[0]))

    def overlap_model(self):
        from scipy.spatial.transform import Rotation
        class RollModel(LinearModel):
            def fk(self,q):
                p,_,jac,axis=super().fk(q)
                return p,Rotation.from_euler("z",10*q[6]).as_matrix(),jac,axis
        return RollModel()

    def test_overlapping_circle_local_simulation_repair(self):
        self.make_overlap_circle()
        _,job,_=self.export()
        before=copy.deepcopy(job)
        runtime=self.circle_runtime()
        runtime.model=self.overlap_model()
        section=job["sections"][0]
        start=section["segments"][-1]["positions"][0]
        with self.assertRaisesRegex(PlanRejected,"not a short forward"):
            control.execution_painting_passes(section)
        repaired=control.execution_painting_passes(section,seam_model=runtime.model)[0]
        # All interior knots and original group entry/exit are retained.
        original=control.clean_positions(control.painting_passes(section)[0]["segments"][-1]["positions"])
        q=np.asarray(repaired["segments"][-1]["positions"])
        self.assertEqual(len(q),3*len(original)-2)
        np.testing.assert_array_equal(q[:len(original)-1],original[:-1])
        np.testing.assert_array_equal(q[len(original):2*len(original)-2],original[1:-1])
        np.testing.assert_array_equal(q[-(len(original)-1):],original[1:])
        def forbidden(*_): self.fail("Unexpected seam transfer/reanalysis")
        queue=control.make_queue(job,start,forbidden,runtime.prepare,
            intergroup_optimizer=forbidden,paint_prepare=runtime.prepare_paint,seam_model=runtime.model)
        self.assertEqual([(k,g) for k,g,_ in queue],[("paint","1")])
        plan=queue[0][2]
        seam_indices=np.flatnonzero(np.max(np.abs(plan["positions"]-q[len(original)-1]),axis=1)<1e-8)
        self.assertEqual(len(seam_indices),2)
        np.testing.assert_allclose(np.linalg.norm(plan["velocities"][seam_indices,:3],axis=1),.15,rtol=.05)
        self.assertEqual(job,before)
        self.assertGreater(runtime.validity.call_count,0)

    def test_overlapping_circle_near_limit_seed_remains_local(self):
        self.make_overlap_circle(3,roll_deg=0.2)
        section=self.candidate["sections"][0]
        q=section["segments"][-1]["positions"]
        # A redundant joint approaches a bound at the first two source
        # waypoints, with a slightly different endpoint on the last edge.
        from scipy.interpolate import PchipInterpolator
        n=len(q)-1
        profile=PchipInterpolator([0,1,2,5,100,n-3,n-2,n-1],
                                  [.019999,.01996,.01988,.018,.010,.016,.017,.0175])(np.arange(n))
        for row,value in zip(q[1:],profile):
            row[5]=float(value)
        q[0][5]=q[1][5]
        _,job,_=self.export()
        section=job["sections"][0]
        model=self.overlap_model()
        model.upper=model.upper.copy()
        model.upper[5]=.02
        before=copy.deepcopy(section)
        part=control.execution_painting_passes(section,seam_model=model)[0]
        repaired=np.asarray(part["segments"][-1]["positions"])
        original=control.clean_positions(control.painting_passes(section)[0]["segments"][-1]["positions"])
        np.testing.assert_array_equal(repaired[[0,-1]],original[[0,-1]])
        self.assertTrue(np.all(repaired<=model.upper))
        self.assertLessEqual(repaired[len(original),5],model.upper[5]-.0008+1e-10)
        self.assertEqual(section,before)
        # Nonlocal positions remain exact; the two closure points can change.
        np.testing.assert_array_equal(repaired[10:100],original[10:100])

    def test_overlapping_circle_repair_rejects_large_roll_change_and_bore(self):
        self.make_overlap_circle(2,roll_deg=4.)
        _,job,_=self.export()
        section=job["sections"][0]
        with self.assertRaises(PlanRejected):
            control.execution_painting_passes(section,seam_model=self.overlap_model())
        section["internal_bore"]=True
        with self.assertRaisesRegex(PlanRejected,"bore surface"):
            control.execution_painting_passes(section,seam_model=self.overlap_model())

    def test_overlapping_circle_repair_collision_blocks_job(self):
        self.make_overlap_circle()
        _,job,_=self.export()
        model=self.overlap_model()
        def blocked(q,label,**kwargs):
            if q[0]>.0999 and abs(q[1]-.0001)<.00008:
                raise PlanRejected("simulated collision at repaired seam")
        runtime=self.circle_runtime(blocked)
        runtime.model=model
        start=job["sections"][0]["segments"][-1]["positions"][0]
        with self.assertRaisesRegex(PlanRejected,"collision at repaired seam"):
            control.make_queue(job,start,Mock(),runtime.prepare,
                paint_prepare=runtime.prepare_paint,seam_model=model)

    def test_near_closed_pose_and_mixed_groups_export(self):
        theta=np.linspace(0,2*np.pi-.02,201)
        self.add_group(np.c_[.1*np.cos(theta),.1*np.sin(theta),np.zeros(len(theta))],2)
        self.add_group([[0,0,.1],[0,0,.2]],2,internal=True)
        rows,job,joint=self.export()
        self.assertEqual(job["schema"],3)
        self.assertEqual([s["group_id"] for s in job["sections"]],["1","2"])
        self.assertEqual([len(s["poses"]) for s in job["sections"]],[402,3])
        self.assertEqual([j["velocity"] for j in joint],["0.15","0.075"])
        self.assertEqual(joint[0]["pass_start_indices"],[0,201])
        self.assertNotIn("pass_start_indices",joint[1])
        self.assertNotIn("repeat_reset",job["sections"][1])
        self.assertTrue(job["sections"][1]["internal_bore"])
        self.assertEqual(job["sections"][1]["painting_speed_mm_s"],75.)

    def test_sidecar_metadata_and_csv_integrity(self):
        self.make_reset_circle(2)
        rows,job,_=self.export()
        plan=Path(str(self.csv)+".plan.json")
        job["schema"]=1
        plan.write_text(json.dumps(job))
        with self.assertRaisesRegex(PlanRejected,"schema"):
            control.load_job(self.csv)
        job["schema"]=3
        section=job["sections"][0]
        section["segments"][0]["positions"][-1][6]=.3
        plan.write_text(json.dumps(job))
        with self.assertRaisesRegex(PlanRejected,"integrity checksum"):
            control.load_job(self.csv)
        # Even a recomputed checksum cannot bypass structural copy validation.
        job.pop("plan_sha256")
        job["plan_sha256"]=hashlib.sha256(json.dumps(job,sort_keys=True,
            separators=(",",":"),allow_nan=False).encode()).hexdigest()
        plan.write_text(json.dumps(job))
        with self.assertRaisesRegex(PlanRejected,"differs from analysed geometry"):
            control.load_job(self.csv)
        self.export()
        self.csv.write_text(self.csv.read_text()+"\n")
        with self.assertRaisesRegex(PlanRejected,"Stale or incompatible"):
            control.load_job(self.csv)

    def test_clean_csv_bore_speed_metadata_and_provenance(self):
        self.add_group([[0,0,0],[.1,0,0]],1,internal=True)
        _,job,joint=self.export()
        self.assertTrue(job["sections"][0]["internal_bore"])
        self.assertEqual(joint[0]["velocity"],"0.075")
        plan=Path(str(self.csv)+".plan.json")
        job["sections"][0]["painting_speed_mm_s"]=150.
        plan.write_text(json.dumps(job))
        with self.assertRaisesRegex(PlanRejected,"integrity checksum"):
            control.load_job(self.csv)
        self.records[0]["surface_point_source"]="EXTERIOR"
        self.viewer_export(self.viewer(),painting_plan=self.candidate)
        self.assertFalse(plan.exists())
        self.assertFalse(Path(str(self.csv)+".joints.json").exists())

    def test_stationary_plain_csv_cannot_fall_back_to_legacy(self):
        self.add_group([[0,0,0],[.1,0,0]],2)
        self.export()
        plan=Path(str(self.csv)+".plan.json")
        original=plan.read_bytes()
        station_run=handler("../controlstation/control_station/pages/painting_work.py",
            "run_original_csv",QMessageBox=self.popup,Path=Path,csv=csv,translate=lambda x:x)
        station=SimpleNamespace(_product_wait_armed=False,_product_arrival_pending=False,
            _live_trajectory_process=None,csv_path=self.csv,_source_csv_path=self.csv,
            _conveyor_sequence=None,_conveyor_job_config=None,product_stl_path=None,
            _validate_csv=lambda _: (3,1,1.))
        for mode in ("simulation","real"):
            station._environment_mode=mode
            plan.unlink(missing_ok=True)
            self.popup.warning.reset_mock()
            station_run(station)
            self.assertIn("matching .plan.json",self.popup.warning.call_args.args[-1])
            plan.write_bytes(original)
            self.popup.warning.reset_mock()
            station_run(station)
            self.assertIn("Load the product STL",self.popup.warning.call_args.args[-1])
        station._conveyor_sequence={}
        self.popup.warning.reset_mock()
        station_run(station)
        self.assertIn("No legacy fallback",self.popup.warning.call_args.args[-1])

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
