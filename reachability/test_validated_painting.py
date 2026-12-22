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
from Painting_Timing import (retime,validation_samples,validate_paint_geometry,PlanRejected,
                             TransferPathRejected,retime_transfer_exact,retime_transfer_scurve,retime_transfer_blended,tighten_transfer_timing,checked_transfer,validate_bounds)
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


class ExactTransferTests(unittest.TestCase):
    def setUp(self):
        self.model=LinearModel()
        self.velocity=np.full(7,2.)
        self.acceleration=np.full(7,2.)
        self.jerk=np.full(7,10.)
        self.corner=np.zeros((3,7))
        self.corner[1:,0]=.4
        self.corner[-1,1]=.4

    def test_shared_scalar_never_cuts_corner_and_all_dynamic_bounds_pass(self):
        plan=retime_transfer_exact(self.corner,self.model,self.velocity,self.acceleration,jerk=self.jerk)
        np.testing.assert_array_equal(plan["positions"][::4],self.corner)
        np.testing.assert_array_equal(plan["velocities"][::4],np.zeros_like(self.corner))
        np.testing.assert_array_equal(plan["accelerations"][::4],np.zeros_like(self.corner))
        validate_bounds(plan["spline"],self.model.lower,self.model.upper,
                        self.velocity,self.acceleration,self.jerk)
        for _,q in validation_samples(plan):
            self.assertGreaterEqual(q[0],-1e-12)
            self.assertGreaterEqual(q[1],-1e-12)
            self.assertLessEqual(q[0],.4+1e-12)
            self.assertLessEqual(q[1],.4+1e-12)
            self.assertTrue(abs(q[1])<1e-12 or abs(q[0]-.4)<1e-12)

    def test_synchronized_scurve_is_faster_and_stays_on_joint_edge(self):
        q=np.zeros((2,7)); q[1]=[.4,-.1,.2,0,0,0,0]
        old=retime_transfer_exact(q,self.model,self.velocity,self.acceleration,jerk=self.jerk)
        new=retime_transfer_scurve(q,self.model,self.velocity,self.acceleration,jerk=self.jerk)
        self.assertLess(new["duration"],old["duration"]*.9)
        np.testing.assert_array_equal(new["positions"][[0,-1]],q)
        np.testing.assert_array_equal(new["velocities"][[0,-1]],np.zeros((2,7)))
        np.testing.assert_array_equal(new["accelerations"][[0,-1]],np.zeros((2,7)))
        validate_bounds(new["spline"],self.model.lower,self.model.upper,
                        self.velocity,self.acceleration,self.jerk)
        last=-1.
        for _,point in validation_samples(new):
            progress=point[0]/.4
            self.assertGreaterEqual(progress,last-1e-10)
            np.testing.assert_allclose(point,q[1]*progress,atol=1e-10)
            last=progress

    def test_scurve_short_acceleration_and_velocity_limited_cases(self):
        for distance,v,a,j in [(.001,2,2,10),(.4,2,2,10),(1.8,.3,2,10),
                               (1.2,2,.3,10),(.4,2,2,np.inf)]:
            q=np.zeros((2,7)); q[1,2]=-distance
            with self.subTest(distance=distance,v=v,a=a,j=j):
                vel=np.full(7,v); acc=np.full(7,a); jerk=np.full(7,j)
                plan=retime_transfer_scurve(q,self.model,vel,acc,jerk=jerk)
                validate_bounds(plan["spline"],self.model.lower,self.model.upper,vel,acc,jerk)
                np.testing.assert_array_equal(plan["positions"][-1],q[-1])

    def test_runtime_direct_scurve_uses_full_collision_gate(self):
        seen=[]
        runtime=SimpleNamespace(model=self.model,velocity=self.velocity,acceleration=self.acceleration,
                jerk=self.jerk,checked=set(),check_cancel=lambda:None,
                validity=lambda q,label,**kw:seen.append(q.copy()))
        q=path([0.,.4])
        plan=control.Runtime.prepare(runtime,q,None,fast_intergroup=True)
        self.assertEqual(plan["transfer_mode"],"SYNC_SCURVE")
        self.assertGreater(len(seen),10)
        np.testing.assert_array_equal(seen[-1],q[-1])
        def reject(q,label,**kw):
            if .19<q[0]<.21:
                raise control.ApproachCandidateRejected("collision")
        runtime.checked=set(); runtime.validity=reject
        with self.assertRaisesRegex(control.ApproachCandidateRejected,"collision"):
            control.Runtime.prepare(runtime,q,None,fast_intergroup=True)

    def test_smooth_interpolation_collision_uses_exact_edge_fallback(self):
        attempts=[]
        def check(plan):
            attempts.append(plan.get("transfer_mode","SMOOTH"))
            for _,q in validation_samples(plan):
                if q[1]<-.001 or q[0]>.401:
                    raise TransferPathRejected("simulated corner collision")
        result=checked_transfer(self.corner,self.model,self.velocity,self.acceleration,
                                jerk=self.jerk,check=check)
        self.assertEqual(attempts,["SMOOTH","EXACT_JOINT_EDGES"])
        self.assertEqual(result["transfer_mode"],"EXACT_JOINT_EDGES")

    def test_controller_uses_exact_fallback_for_transfer_only(self):
        visits=[]
        def validity(q,label,*,candidate=False):
            self.assertTrue(candidate)
            visits.append(q)
            if q[1]<-.001 or q[0]>.401 or (q[0]<.4-1e-10 and q[1]>1e-10):
                raise control.ApproachCandidateRejected("simulated STL collision")
        runtime=SimpleNamespace(model=self.model,velocity=self.velocity,acceleration=self.acceleration,
                                jerk=self.jerk,checked=set(),check_cancel=lambda:None,validity=validity)
        plan=control.Runtime.prepare(runtime,self.corner,None)
        self.assertEqual(plan["transfer_mode"],"EXACT_JOINT_EDGES")
        self.assertTrue(visits)
        np.testing.assert_array_equal(plan["positions"][[0,-1]],self.corner[[0,-1]])

    def test_local_blend_is_c2_bounded_and_faster_than_stopping_at_corner(self):
        exact=retime_transfer_exact(self.corner,self.model,self.velocity,self.acceleration,jerk=self.jerk)
        plan=retime_transfer_blended(self.corner,self.model,self.velocity,self.acceleration,jerk=self.jerk)
        self.assertLess(plan["duration"],exact["duration"])
        np.testing.assert_array_equal(plan["positions"][[0,-1]],self.corner[[0,-1]])
        np.testing.assert_array_equal(plan["velocities"][[0,-1]],np.zeros((2,7)))
        np.testing.assert_array_equal(plan["accelerations"][[0,-1]],np.zeros((2,7)))
        self.assertTrue(np.all(np.linalg.norm(plan["velocities"][1:-1],axis=1)>0))
        validate_bounds(plan["spline"],self.model.lower,self.model.upper,
                        self.velocity,self.acceleration,self.jerk)
        for _,q in validation_samples(plan):
            self.assertTrue(-1e-10<=q[1]<=.4+1e-10)
            self.assertTrue(-1e-10<=q[0]<=.4+1e-10)
            self.assertLessEqual(min(abs(q[1]),abs(q[0]-.4)),.12+1e-10)
        for t in plan["times"][1:-1]:
            for derivative in (0,1,2):
                np.testing.assert_allclose(plan["spline"](t-1e-8,derivative),
                    plan["spline"](t+1e-8,derivative),atol=1e-6)

    def test_tighten_transfer_uses_dynamic_headroom_without_changing_knots(self):
        base=retime_transfer_exact(path([0.,.4]),self.model,self.velocity,self.acceleration,jerk=self.jerk)
        # Model a deliberately conservative controller candidate.
        from scipy.interpolate import BPoly
        times=base["times"]*2
        v=base["velocities"]/2
        a=base["accelerations"]/4
        slow=dict(base,times=times,velocities=v,accelerations=a,duration=times[-1],
                  spline=BPoly.from_derivatives(times,np.stack((base["positions"],v,a),axis=1)))
        faster=tighten_transfer_timing(slow,self.model,self.velocity,self.acceleration,jerk=self.jerk)
        self.assertLess(faster["duration"],slow["duration"]*.55)
        np.testing.assert_array_equal(faster["positions"],slow["positions"])
        validate_bounds(faster["spline"],self.model.lower,self.model.upper,self.velocity,self.acceleration,self.jerk)
        self.assertIs(tighten_transfer_timing(dict(slow,paint=True),self.model,
                    self.velocity,self.acceleration,jerk=self.jerk)["spline"],slow["spline"])

    def test_controller_uses_local_blend_when_natural_spline_collides(self):
        def validity(q,label,*,candidate=False):
            self.assertTrue(candidate)
            if q[1]<-.001 or q[0]>.401:
                raise control.ApproachCandidateRejected("simulated STL collision")
        runtime=SimpleNamespace(model=self.model,velocity=self.velocity,acceleration=self.acceleration,
                                jerk=self.jerk,checked=set(),check_cancel=lambda:None,validity=validity)
        plan=control.Runtime.prepare(runtime,self.corner,None)
        self.assertEqual(plan["transfer_mode"],"LOCAL_C2_BLEND")
        np.testing.assert_array_equal(plan["positions"][[0,-1]],self.corner[[0,-1]])

    def test_runtime_blend_shrinks_when_clearance_is_tight(self):
        attempts=[]
        def check(plan):
            attempts.append(plan.get("transfer_mode","SMOOTH"))
            for _,q in validation_samples(plan):
                if q[1]<-.001 or q[0]>.401 or min(.4-q[0],q[1])>.02:
                    raise TransferPathRejected("tight corner")
        plan=checked_transfer(self.corner,self.model,self.velocity,self.acceleration,jerk=self.jerk,
                            check=check,smooth_corners=True)
        self.assertEqual(attempts,["SMOOTH","LOCAL_C2_BLEND","LOCAL_C2_BLEND"])
        self.assertEqual(plan["blend_radius"],.04)

    def test_runtime_blend_does_not_retry_service_failure(self):
        attempts=[]
        def check(plan):
            attempts.append(plan)
            if len(attempts)==1:
                raise TransferPathRejected("natural collision")
            raise PlanRejected("Service timeout")
        with self.assertRaisesRegex(PlanRejected,"Service timeout"):
            checked_transfer(self.corner,self.model,self.velocity,self.acceleration,jerk=self.jerk,
                             check=check,smooth_corners=True)
        self.assertEqual(len(attempts),2)

    def test_actual_collision_on_joint_edges_still_rejects(self):
        def check(plan):
            for _,q in validation_samples(plan):
                if .19<q[0]<.21:
                    raise TransferPathRejected("actual obstacle")
        with self.assertRaisesRegex(TransferPathRejected,"actual obstacle"):
            checked_transfer(self.corner,self.model,self.velocity,self.acceleration,check=check)

    def test_cancel_or_service_failure_does_not_trigger_fallback(self):
        for reason in ["Cancelled","Service timeout"]:
            calls=[]
            def check(plan):
                calls.append(plan)
                raise PlanRejected(reason)
            with self.assertRaisesRegex(PlanRejected,reason):
                checked_transfer(self.corner,self.model,self.velocity,self.acceleration,check=check)
            self.assertEqual(len(calls),1)

    def test_smooth_valid_path_is_not_replaced(self):
        attempts=[]
        plan=checked_transfer(self.corner,self.model,self.velocity,self.acceleration,
                             check=lambda p:attempts.append(p))
        self.assertEqual(len(attempts),1)
        self.assertNotIn("transfer_mode",plan)


class HardwareCompatibilityTests(unittest.TestCase):
    def component(self, **identity):
        return SimpleNamespace(name="openarmx_hardware_interface",
            state=SimpleNamespace(label="active"),
            command_interfaces=[SimpleNamespace(name=j+"/position") for j in control.JOINTS],
            **identity)

    def test_humble_class_type_only(self):
        c=self.component(class_type="fake_components/GenericSystem")
        control.verify_fake_hardware_components([c])

    def test_newer_plugin_name_only(self):
        c=self.component(plugin_name="mock_components/GenericSystem")
        control.verify_fake_hardware_components([c])

    def test_jazzy_with_deprecated_empty_field(self):
        c=self.component(plugin_name="mock_components/GenericSystem",class_type="")
        control.verify_fake_hardware_components([c])

    def test_unknown_and_real_hardware_fail_closed(self):
        for c in [self.component(),self.component(class_type="openarmx/RealSystem"),
                  self.component(plugin_name="openarmx/RealSystem"),
                  self.component(plugin_name="",class_type="fake_components/GenericSystem"),
                  self.component(plugin_name="mock_components/GenericSystem",class_type="openarmx/RealSystem")]:
            with self.subTest(component=c),self.assertRaises(PlanRejected):
                control.verify_fake_hardware_components([c])
        with self.assertRaises(PlanRejected):
            control.verify_fake_hardware_components([])

    def test_inactive_or_missing_joint_rejected(self):
        c=self.component(class_type="fake_components/GenericSystem")
        c.state.label="inactive"
        with self.assertRaises(PlanRejected):
            control.verify_fake_hardware_components([c])
        c.state.label="active"
        c.command_interfaces.pop()
        with self.assertRaises(PlanRejected):
            control.verify_fake_hardware_components([c])

    def test_mixed_fake_and_real_rejected(self):
        fake=self.component(class_type="fake_components/GenericSystem")
        real=self.component(class_type="openarmx/RealSystem")
        with self.assertRaises(PlanRejected):
            control.verify_fake_hardware_components([fake,real])


class RealPreflightTests(unittest.TestCase):
    def component(self,plugin="vendor/ActualDriver",state="active",joints=None):
        return SimpleNamespace(name="robot1",class_type=plugin,
            state=SimpleNamespace(label=state),
            command_interfaces=[SimpleNamespace(name=j+"/position") for j in
                (control.JOINTS if joints is None else joints)])

    def test_expected_driver_and_all_position_interfaces(self):
        self.assertEqual(control.verify_real_preflight_hardware(
            [self.component()],"vendor/ActualDriver"),("robot1",))

    def test_real_preflight_rejects_fake_wrong_inactive_missing_and_duplicate(self):
        for components,expected in [
            ([self.component("fake_components/GenericSystem")],"fake_components/GenericSystem"),
            ([self.component("mock_components/GenericSystem")],"vendor/ActualDriver"),
            ([self.component()],"other/Driver"),
            ([self.component(state="inactive")],"vendor/ActualDriver"),
            ([self.component(joints=control.JOINTS[:-1])],"vendor/ActualDriver"),
            ([self.component(),self.component()],"vendor/ActualDriver"),
            ([],"vendor/ActualDriver"),
        ]:
            with self.subTest(expected=expected,components=components),self.assertRaises(PlanRejected):
                control.verify_real_preflight_hardware(components,expected)

    def test_stationary_feedback_must_be_complete_finite_and_match(self):
        msg=SimpleNamespace(name=control.JOINTS,position=[0.]*7,velocity=[0.]*7)
        control.validate_stationary_feedback(msg,np.zeros(7))
        for field,bad in [("velocity",[]),("velocity",[.1]*7),
                          ("position",[.01]*7),("position",[float("nan")]*7)]:
            original=getattr(msg,field)
            setattr(msg,field,bad)
            with self.subTest(field=field,bad=bad),self.assertRaises(PlanRejected):
                control.validate_stationary_feedback(msg,np.zeros(7))
            setattr(msg,field,original)

    def test_feedback_diagnostics_distinguish_motion_and_joint_position_mismatch(self):
        msg=SimpleNamespace(name=control.JOINTS,position=[0.]*7,velocity=[0.]*7)
        msg.velocity[2]=-.02
        with self.assertRaisesRegex(PlanRejected,"joint3=-0.02000000 rad/s") as motion:
            control.validate_stationary_feedback(msg,np.zeros(7))
        self.assertNotIn("measured position differs",str(motion.exception))
        msg.position[4]=.002
        with self.assertRaises(PlanRejected) as both:
            control.validate_stationary_feedback(msg,np.zeros(7))
        self.assertIn("joint3=-0.02000000 rad/s",str(both.exception))
        self.assertIn("joint5 measured=+0.00200000",str(both.exception))
        msg.velocity[2]=0.
        with self.assertRaises(PlanRejected) as position:
            control.validate_stationary_feedback(msg,np.zeros(7))
        self.assertNotIn("measured velocity above",str(position.exception))
        msg.position[4]=.0005
        self.assertEqual(control.validate_stationary_feedback(msg,np.zeros(7)),(.0005,0.))

    def feedback_window(self):
        return [(i/40.,np.full(7,.0003836*(i%2)),
                 np.full(7,.19*(-1)**i)) for i in range(161)]

    def test_readonly_bounded_position_noisy_velocity_remains_unresolved(self):
        result=control.analyze_readonly_feedback_window(self.feedback_window(),np.zeros(7))
        self.assertTrue(result["velocity_unresolved"])
        self.assertAlmostEqual(result["max_span"],.0003836)
        self.assertAlmostEqual(result["max_velocity"],.19)
        self.assertAlmostEqual(result["max_mean_velocity"],0.)
        quiet=[(t,p,np.zeros(7)) for t,p,v in self.feedback_window()]
        self.assertFalse(control.analyze_readonly_feedback_window(quiet,np.zeros(7))["velocity_unresolved"])

    def test_readonly_window_rejects_sustained_velocity_or_position_change(self):
        samples=self.feedback_window()
        sustained=[(t,p,np.full(7,.02)) for t,p,v in samples]
        with self.assertRaisesRegex(PlanRejected,"sustained reported velocity"):
            control.analyze_readonly_feedback_window(sustained,np.zeros(7))
        drifting=[(t,p+np.full(7,t*.001),v) for t,p,v in samples]
        with self.assertRaisesRegex(PlanRejected,"positions changed"):
            control.analyze_readonly_feedback_window(drifting,np.zeros(7))
        # Both endpoints are individually within START_TOL; excursion is not.
        excursion=[(t,np.full(7,.0009*(-1)**i),v)
                   for i,(t,p,v) in enumerate(samples)]
        with self.assertRaisesRegex(PlanRejected,"positions changed"):
            control.analyze_readonly_feedback_window(excursion,np.zeros(7))

    def test_readonly_window_rejects_missing_duplicate_and_nonfinite_feedback(self):
        samples=self.feedback_window()
        for bad in (samples[:80],samples[:80]+samples[90:],samples[:80]+[samples[79]]+samples[80:],
                    samples[:80]+[(samples[80][0],np.full(7,np.nan),np.zeros(7))]+samples[81:]):
            with self.assertRaises(PlanRejected):
                control.analyze_readonly_feedback_window(bad,np.zeros(7))

    def test_readonly_adaptive_window_retains_all_samples_and_original_threshold(self):
        # Reproduce the reported 4s mean, then opposite/quiet feedback.
        samples=[(i/40.,np.full(7,.0003836*(i%2)),
                  np.full(7,.01292861 if i<=160 else 0.)) for i in range(241)]
        logs=[]
        self.assertIsNone(control.readonly_feedback_checkpoint(samples[:161],np.zeros(7),
                                                               final=False,log=logs.append))
        self.assertIn("continuing the same continuous",logs[0])
        result=control.readonly_feedback_checkpoint(samples,np.zeros(7),final=False)
        self.assertEqual(result["sample_count"],241)
        self.assertLess(result["max_mean_velocity"],.01)
        self.assertTrue(result["velocity_unresolved"])

    def test_readonly_adaptive_window_never_extends_other_failures_or_clears_persistent_velocity(self):
        samples=[(i/40.,np.zeros(7),np.full(7,.01292861)) for i in range(321)]
        with self.assertRaisesRegex(PlanRejected,"sustained reported velocity"):
            control.readonly_feedback_checkpoint(samples,np.zeros(7),final=True)
        # Excursion in the earlier samples cannot be discarded during extension.
        samples[10]=(samples[10][0],np.full(7,.002),samples[10][2])
        with self.assertRaisesRegex(PlanRejected,"positions changed"):
            control.readonly_feedback_checkpoint(samples,np.zeros(7),final=False)
        with self.assertRaisesRegex(PlanRejected,"insufficient"):
            control.readonly_feedback_checkpoint(samples[:12],np.zeros(7),final=False)

    def test_real_graph_retries_missing_nodes_but_requires_stable_unique_counts(self):
        required=[("move_group","/"),("controller_manager","/"),
                  ("left_joint_trajectory_controller","/")]
        clock=[0.]
        def wait():
            clock[0]+=.1
        def read():
            if clock[0]<.3:
                return required[:1]
            if clock[0]<.5:
                return required
            if clock[0]<.6:
                return required[:2]
            return required+[("move_group","/robot2")]
        result=control.wait_for_real_robot_graph(read,wait,clock=lambda:clock[0])
        self.assertGreaterEqual(clock[0],.9-1e-12)
        self.assertIn("/controller_manager=1",result)

    def test_real_graph_duplicate_and_missing_counts_are_reported(self):
        required=[("move_group","/"),("controller_manager","/"),
                  ("left_joint_trajectory_controller","/")]
        clock=[0.]
        def wait():
            clock[0]+=.1
        with self.assertRaisesRegex(PlanRejected,"/controller_manager=2"):
            control.wait_for_real_robot_graph(lambda:required+[required[1]],wait,
                                             clock=lambda:clock[0])
        self.assertEqual(clock[0],0.)
        with self.assertRaisesRegex(PlanRejected,"/left_joint_trajectory_controller=0"):
            control.wait_for_real_robot_graph(lambda:required[:2],wait,
                                             clock=lambda:clock[0],timeout=.5)

    def test_real_controller_requires_closed_loop_wall_time_and_unique_nodes(self):
        from unittest.mock import patch
        from types import ModuleType
        controller_srv=ModuleType("controller_manager_msgs.srv")
        controller_srv.ListControllers=SimpleNamespace(Request=SimpleNamespace)
        parameter_srv=ModuleType("rcl_interfaces.srv")
        parameter_srv.GetParameters=SimpleNamespace(Request=SimpleNamespace)
        parameter_msg=ModuleType("rcl_interfaces.msg")
        parameter_msg.ParameterType=SimpleNamespace(PARAMETER_BOOL=1)
        nodes=[("move_group","/"),("controller_manager","/"),
               ("left_joint_trajectory_controller","/")]
        config={"open_loop_control":False,"use_sim_time":False}
        def call(name,req):
            if name.endswith("list_controllers"):
                return SimpleNamespace(controller=[SimpleNamespace(
                    name="left_joint_trajectory_controller",state="active",
                    type="joint_trajectory_controller/JointTrajectoryController")])
            if req.names==["interpolation_method"]:
                return SimpleNamespace(values=[SimpleNamespace(string_value="splines")])
            return SimpleNamespace(values=[SimpleNamespace(type=1,bool_value=config[n]) for n in req.names])
        import time
        runtime=SimpleNamespace(real_preflight=True,call=call,check_cancel=lambda:None,
            ros=SimpleNamespace(spin_once=lambda *a,**k:time.sleep(.05)),
            node=SimpleNamespace(get_node_names_and_namespaces=lambda:nodes))
        with patch.dict(sys.modules,{"controller_manager_msgs.srv":controller_srv,
                "rcl_interfaces.srv":parameter_srv,"rcl_interfaces.msg":parameter_msg}):
            control.Runtime.verify_trajectory_controller(runtime)
            for key in config:
                config[key]=True
                with self.assertRaises(PlanRejected):
                    control.Runtime.verify_trajectory_controller(runtime)
                config[key]=False
            nodes.append(("controller_manager","/"))
            with self.assertRaisesRegex(PlanRejected,"ambiguous"):
                control.Runtime.verify_trajectory_controller(runtime)

    def test_real_start_bound_rejects_reported_joint4_offset_without_clipping(self):
        model=LinearModel()
        model.lower=model.lower.copy()
        model.lower[3]=0.
        q=np.zeros(7)
        q[3]=-.00019180589879397303
        original=q.copy()
        with self.assertRaisesRegex(PlanRejected,
                r"joint4 position=-0.000191806 rad, allowed=\[\+0.000000000"):
            control.assert_real_position_bounds(model,q,"Initial planning-scene state")
        np.testing.assert_array_equal(q,original)
        q[3]=0.
        control.assert_real_position_bounds(model,q,"Initial planning-scene state")
        q[3]=.00019180589879397303
        control.assert_real_position_bounds(model,q,"Measured joint feedback")

    def test_real_run_rejects_outside_start_before_any_approach(self):
        from unittest.mock import Mock,patch
        q=np.zeros(7)
        q[3]=-.00019180589879397303
        model=LinearModel()
        model.lower=model.lower.copy()
        model.lower[3]=0.
        job={"painting_speed_mm_s":150,"sections":[{"segments":[{"positions":[np.zeros(7),np.zeros(7)]}]}]}
        runtime=SimpleNamespace(real_preflight=True,model=model,args=SimpleNamespace(ready_position_only=False),
            verify_real_preflight=Mock(),load_model=Mock(),
            verify_product_mesh=Mock(return_value=SimpleNamespace(robot_state=None)),
            scene_signature=Mock(),joint_state=Mock(return_value=q),
            verify_measured_stationary=Mock(),validity=Mock(),approach=Mock())
        with patch.object(control,"make_queue") as queue:
            with self.assertRaisesRegex(PlanRejected,"Initial planning-scene state outside"):
                control.Runtime.run(runtime,job)
            queue.assert_not_called()
        runtime.approach.assert_not_called()
        runtime.verify_measured_stationary.assert_not_called()

    def test_ready_pose_requires_interior_margin_without_modifying_bounds(self):
        model=LinearModel()
        model.lower=model.lower.copy()
        model.lower[3]=0.
        q=np.zeros(7)
        q[3]=.005
        with self.assertRaisesRegex(PlanRejected,"joint4 margin"):
            control.assert_ready_position_margin(model,q)
        q[3]=.02
        self.assertAlmostEqual(control.assert_ready_position_margin(model,q),.02)
        self.assertEqual(model.lower[3],0.)

    def test_ready_check_uses_current_state_only_and_never_plans_or_executes(self):
        from unittest.mock import Mock,patch
        q=np.zeros(7)
        runtime=SimpleNamespace(real_preflight=True,model=LinearModel(),
            args=SimpleNamespace(ready_position_only=True,execute_simulation=True),
            feedback_velocity_unresolved=True,verify_real_preflight=Mock(),
            verify_simulation=Mock(),load_model=Mock(),
            verify_product_mesh=Mock(return_value=SimpleNamespace(robot_state=None)),
            scene_signature=Mock(),joint_state=Mock(return_value=q),
            verify_measured_stationary=Mock(),validity=Mock(),recheck=Mock(),
            approach=Mock(),prepare=Mock(),execute=Mock())
        with patch.object(control,"make_queue") as queue:
            control.Runtime.run(runtime,{"painting_speed_mm_s":150,"sections":[]})
            queue.assert_not_called()
        runtime.validity.assert_called_once_with(q,"Measured ready-position state")
        runtime.recheck.assert_called_once_with(q)
        runtime.execute.assert_not_called()
        runtime.approach.assert_not_called()

    def test_real_execution_guard_is_independent_of_ros(self):
        with self.assertRaisesRegex(PlanRejected,"cannot execute"):
            control.Runtime.execute(SimpleNamespace(real_preflight=True),None)

    def test_real_preflight_never_executes_even_if_internal_flag_is_true(self):
        from unittest.mock import Mock,patch
        q=np.zeros(7)
        job={"painting_speed_mm_s":150,"sections":[{"segments":[{"positions":[q,q]}]}]}
        runtime=SimpleNamespace(real_preflight=True,model=LinearModel(),args=SimpleNamespace(execute_simulation=True),
            verify_real_preflight=Mock(),verify_simulation=Mock(),load_model=Mock(),
            verify_product_mesh=Mock(return_value=SimpleNamespace(robot_state=None)),
            scene_signature=Mock(),joint_state=Mock(return_value=q),
            verify_measured_stationary=Mock(),validity=Mock(),
            approach=Mock(),prepare=Mock(),optimized_intergroup=Mock(),recheck=Mock(),
            emit=Mock(),execute=Mock())
        with patch.object(control,"make_queue",return_value=[("paint",1,{})]):
            control.Runtime.run(runtime,job)
        runtime.verify_real_preflight.assert_called_once()
        runtime.verify_simulation.assert_not_called()
        runtime.verify_measured_stationary.assert_called_once()
        runtime.execute.assert_not_called()
        self.assertEqual(runtime.emit.call_args.args[0],"JOB_PREFLIGHT_COMPLETED")


class JointLimitCompatibilityTests(unittest.TestCase):
    PT=SimpleNamespace(PARAMETER_NOT_SET=0,PARAMETER_BOOL=1,
                       PARAMETER_INTEGER=2,PARAMETER_DOUBLE=3)

    def setUp(self):
        self.model=SimpleNamespace(lower=np.full(7,-2.),upper=np.full(7,2.))
        self.configs=[dict(has_velocity_limits=True,max_velocity=4.,
                           has_acceleration_limits=True,max_acceleration=2.,
                           has_position_limits=True) for _ in control.JOINTS]

    def params(self):
        def param(v):
            if v is None: return SimpleNamespace(type=0)
            if isinstance(v,bool): return SimpleNamespace(type=1,bool_value=v)
            if isinstance(v,int): return SimpleNamespace(type=2,integer_value=v)
            if isinstance(v,float): return SimpleNamespace(type=3,double_value=v)
            return SimpleNamespace(type=4,string_value=v)
        return [param(conf.get(k)) for conf in self.configs for k in control.LIMIT_KEYS]

    def resolve(self):
        return control.resolve_joint_limits(self.model,self.params(),self.PT,.5,.8)

    def test_humble_yaml_without_min_max_uses_urdf(self):
        v,a,j,inherited=self.resolve()
        np.testing.assert_array_equal(self.model.lower,np.full(7,-2.))
        np.testing.assert_array_equal(self.model.upper,np.full(7,2.))
        np.testing.assert_allclose(v,2.)
        np.testing.assert_allclose(a,1.6)
        self.assertTrue(np.isinf(j).all())
        self.assertEqual(inherited,control.JOINTS)

    def test_one_sided_and_wider_override(self):
        self.configs[0].update(min_position=-1.5)
        self.configs[1].update(max_position=1.)
        self.configs[2].update(min_position=-4.,max_position=4.)
        self.resolve()
        np.testing.assert_array_equal(self.model.lower,[-1.5,-2,-2,-2,-2,-2,-2])
        np.testing.assert_array_equal(self.model.upper,[2,1,2,2,2,2,2])

    def test_explicit_override_without_flag(self):
        del self.configs[0]["has_position_limits"]
        self.configs[0]["max_position"]=1.5
        self.resolve()
        self.assertEqual(self.model.upper[0],1.5)

    def test_missing_dynamics_still_rejected_with_exact_field(self):
        del self.configs[2]["max_acceleration"]
        with self.assertRaisesRegex(PlanRejected,"openarmx_left_joint3.max_acceleration"):
            self.resolve()

    def test_missing_velocity_still_rejected(self):
        del self.configs[0]["max_velocity"]
        with self.assertRaisesRegex(PlanRejected,"openarmx_left_joint1.max_velocity"):
            self.resolve()

    def test_invalid_override_and_dynamics_rejected(self):
        for key,value in [("max_position","wrong"),("min_position",float("nan")),
                          ("max_position",-3.),("max_velocity",0.),
                          ("max_acceleration",float("inf"))]:
            with self.subTest(key=key,value=value):
                original=self.configs[0].copy()
                self.configs[0][key]=value
                with self.assertRaisesRegex(PlanRejected,"openarmx_left_joint1"):
                    self.resolve()
                self.configs[0]=original

    def test_enabled_jerk_requires_value(self):
        self.configs[0]["has_jerk_limits"]=True
        with self.assertRaisesRegex(PlanRejected,"openarmx_left_joint1.max_jerk"):
            self.resolve()
        self.configs[0]["max_jerk"]=3
        _,_,j,_=self.resolve()
        self.assertEqual(j[0],3.)

    def test_disabled_acceleration_still_rejected(self):
        self.configs[1]["has_acceleration_limits"]=False
        with self.assertRaisesRegex(PlanRejected,"openarmx_left_joint2"):
            self.resolve()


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
        return write_plan(self.csv,self.rows,self.data,self.records,np.eye(4),150.)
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
    def test_export_does_not_depend_on_step_mesh(self):
        self.mesh.faces=self.mesh.faces[:-1]
        plan=json.loads(self.export().read_text())
        self.assertEqual(plan["collision_source"],"control_station_stl")
        self.assertNotIn("product_mesh",plan)

    def test_stl_geometry_units_pose_and_closed_gate(self):
        import trimesh
        stl=Path(self.tmp.name)/"product.stl"
        mesh=trimesh.Trimesh(vertices=np.asarray(self.mesh.vertices)*100,
                             faces=self.mesh.faces)
        mesh.export(stl)
        self.export()
        job=control.load_job(self.csv)
        job["robot_product_transform"][0][3]=.42
        vertices,faces=control.expected_stl(stl,job)
        np.testing.assert_allclose(vertices.min(axis=0),[.42,0,0])
        np.testing.assert_allclose(vertices.max(axis=0),[.52,.1,.1])
        self.assertEqual(len(faces),4)
        self.assertTrue(control.meshes_match(vertices,faces,vertices,faces))
        # The same geometry with reordered vertices and triangles is accepted.
        order=np.array([3,2,1,0])
        inverse=np.argsort(order)
        self.assertTrue(control.meshes_match(vertices[order],inverse[faces[::-1,::-1]],vertices,faces))
        self.assertFalse(control.meshes_match(vertices+[.001,0,0],faces,vertices,faces))
        self.assertFalse(control.meshes_match(vertices*.001,faces,vertices,faces))
        mesh.update_faces([True,True,True,False])
        mesh.export(stl)
        with self.assertRaises(PlanRejected): control.expected_stl(stl,job)

    def test_mesh_permutation_with_nearly_equal_coordinates(self):
        # Lexicographic float sorting can reorder triangles when a shared
        # coordinate changes by floating-point noise. Match integer topology.
        v=np.asarray(self.mesh.vertices,dtype=float)*.1
        f=np.asarray(self.mesh.faces)
        order=np.array([3,1,2,0])
        inverse=np.argsort(order)
        actual=v[order].copy()
        actual[0,0]+=2e-9
        actual[2,0]-=2e-9
        ok,detail=control.compare_meshes(actual,inverse[f[::-1,::-1]],v,f)
        self.assertTrue(ok,detail)

    def test_mesh_same_vertices_wrong_triangle_rejected(self):
        v=np.asarray(self.mesh.vertices,dtype=float)*.1
        f=np.asarray(self.mesh.faces)
        wrong=f.copy()
        wrong[0]=wrong[1] # duplicates one triangle and removes another
        ok,detail=control.compare_meshes(v,wrong,v,f)
        self.assertFalse(ok)
        self.assertIn("connectivity/multiplicity",detail)

    def test_mesh_translation_rejected_with_quantified_error(self):
        v=np.asarray(self.mesh.vertices,dtype=float)*.1
        f=np.asarray(self.mesh.faces)
        ok,detail=control.compare_meshes(v+[.0005,0,0],f,v,f)
        self.assertFalse(ok)
        self.assertIn("0.500000 mm",detail)

    def test_pose_diagnostics_reports_rotation_and_translation(self):
        expected=np.eye(4)
        actual=np.eye(4)
        actual[:3,:3]=Rotation.from_euler("z",.25,degrees=True).as_matrix()
        actual[0,3]=.001
        out=control.product_pose_diagnostics(expected,actual)
        self.assertIn("translation delta=1.000000 mm",out)
        self.assertIn("rotation delta=0.250000 deg",out)

    def test_runtime_checks_live_stl_and_rejects_wrong_pose_or_exemption(self):
        import trimesh
        stl=Path(self.tmp.name)/"product.stl"
        trimesh.Trimesh(vertices=np.asarray(self.mesh.vertices)*100,
                        faces=self.mesh.faces).export(stl)
        self.export()
        job=control.load_job(self.csv)
        vertices,faces=control.expected_stl(stl,job)
        point=lambda v: SimpleNamespace(x=v[0],y=v[1],z=v[2])
        pose=SimpleNamespace(position=point([0,0,0]),
                             orientation=SimpleNamespace(x=0,y=0,z=0,w=1))
        obj=SimpleNamespace(id=control.MESH_ID,header=SimpleNamespace(frame_id=control.FRAME),
                            meshes=[SimpleNamespace(vertices=[point(v) for v in vertices],
                                triangles=[SimpleNamespace(vertex_indices=f) for f in faces])],
                            mesh_poses=[pose],primitives=[],planes=[])
        acm=SimpleNamespace(entry_names=[],entry_values=[],default_entry_values=[])
        scene=SimpleNamespace(world=SimpleNamespace(collision_objects=[obj]),
                              allowed_collision_matrix=acm)
        runtime=SimpleNamespace(args=SimpleNamespace(product_stl=stl),scene=lambda:scene)
        self.assertIs(control.Runtime.verify_product_mesh(runtime,job),scene)
        pose.position.x=.001
        with self.assertRaises(PlanRejected): control.Runtime.verify_product_mesh(runtime,job)
        pose.position.x=0
        acm.entry_names=[control.MESH_ID]
        acm.entry_values=[SimpleNamespace(enabled=[True])]
        with self.assertRaises(PlanRejected): control.Runtime.verify_product_mesh(runtime,job)
        scene.world.collision_objects=[]
        with self.assertRaises(PlanRejected): control.Runtime.verify_product_mesh(runtime,job)

    def test_stl_missing_rejected(self):
        self.export()
        with self.assertRaises(PlanRejected):
            control.expected_stl(Path(self.tmp.name)/"missing.stl",control.load_job(self.csv))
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
    def recorded_entry_job(self):
        self.export()
        job=control.load_job(self.csv)
        job["sections"][0]["segments"][:0]=[
            {"kind":"transfer","positions":path([-.3,-.2,-.1]).tolist()},
            {"kind":"transfer","positions":path([-.1,0.]).tolist()}]
        return job

    def test_saved_approach_reused_without_replan(self):
        job=self.recorded_entry_job()
        queue=control.make_queue(job,path([-.3])[0],lambda *_:self.fail("Unexpected replan"),
                                  lambda p,pose: {"positions":np.asarray(p)})
        self.assertEqual([x[0] for x in queue],["transfer","transfer","paint"])
        np.testing.assert_allclose(queue[0][2]["positions"],path([-.3,-.2,-.1]))

    def test_saved_approach_resumes_at_recorded_point(self):
        job=self.recorded_entry_job()
        queue=control.make_queue(job,path([-.2])[0],lambda *_:self.fail("Unexpected replan"),
                                  lambda p,pose: {"positions":np.asarray(p)})
        np.testing.assert_allclose(queue[0][2]["positions"],path([-.2,-.1]))

    def test_near_start_bridge_is_validated(self):
        job=self.recorded_entry_job()
        current=path([-.3005])[0]
        queue=control.make_queue(job,current,lambda *_:self.fail("Unexpected replan"),
                                  lambda p,pose: {"positions":np.asarray(p)})
        np.testing.assert_allclose(queue[0][2]["positions"],path([-.3005,-.3,-.2,-.1]))

    def test_new_start_connects_to_saved_entry(self):
        job=self.recorded_entry_job()
        queue=control.make_queue(job,path([-.4])[0],lambda a,b:[a,b],
                                  lambda p,pose: {"positions":np.asarray(p)})
        self.assertEqual([x[0] for x in queue],["approach","transfer","transfer","paint"])
        np.testing.assert_allclose(queue[0][2]["positions"][-1],path([-.3])[0])

    def test_rejected_saved_transfer_falls_back_to_exact_target(self):
        job=self.recorded_entry_job()
        def prepare(p,pose):
            if pose is None and len(p)==3:
                raise control.ApproachCandidateRejected("test collision")
            return {"positions":np.asarray(p)}
        queue=control.make_queue(job,path([-.3])[0],lambda a,b:[a,b],prepare)
        self.assertEqual([x[0] for x in queue],["approach","paint"])
        np.testing.assert_allclose(queue[0][2]["positions"][-1],path([0.])[0])

    def test_direct_approach_retries_infeasible_candidate_without_changing_paint(self):
        self.export()
        job=control.load_job(self.csv)
        calls=[]
        def approach(a,b):
            calls.append(np.asarray(b).copy())
            return [a,b]
        def prepare(p,pose):
            if pose is None and len(calls)==1:
                raise control.ApproachCandidateRejected("infeasible first transfer")
            return {"positions":np.asarray(p)}
        queue=control.make_queue(job,path([-.2])[0],approach,prepare)
        self.assertEqual(len(calls),2)
        np.testing.assert_array_equal(calls[0],np.zeros(7))
        np.testing.assert_array_equal(calls[1],path([-.2])[0])
        np.testing.assert_array_equal(queue[0][2]["positions"][[0,-1]],path([-.2,0.]))
        self.assertEqual([k for k,_,_ in queue],["approach","paint"])

    def test_reverse_candidate_still_requires_forward_collision_validation(self):
        self.export()
        job=control.load_job(self.csv)
        calls=[]
        checked=[]
        initial=path([-.2])[0]
        target=np.zeros(7)
        def approach(a,b):
            calls.append((a.copy(),b.copy()))
            return [a,b]
        def prepare(p,pose):
            if pose is None:
                checked.append(np.asarray(p))
                if len(checked)<3:
                    raise control.ApproachCandidateRejected("collision in actual forward path")
            return {"positions":np.asarray(p)}
        queue=control.make_queue(job,initial,approach,prepare)
        self.assertEqual(len(calls),3)
        np.testing.assert_array_equal(calls[1][0],target)
        np.testing.assert_array_equal(calls[1][1],initial)
        for candidate in checked:
            np.testing.assert_array_equal(candidate,path([-.2,0.]))
        self.assertEqual([k for k,_,_ in queue],["approach","paint"])

    def test_service_or_cancel_error_is_not_retried(self):
        job=self.recorded_entry_job()
        def prepare(*_):
            raise PlanRejected("Service timeout")
        with self.assertRaisesRegex(PlanRejected,"Service timeout"):
            control.make_queue(job,path([-.3])[0],lambda *_:self.fail("Unexpected replan"),prepare)

    def test_both_approaches_fail_safely(self):
        job=self.recorded_entry_job()
        def prepare(*_):
            raise control.ApproachCandidateRejected("test collision")
        with self.assertRaisesRegex(PlanRejected,"Initial joint-space approach failed"):
            control.make_queue(job,path([-.3])[0],lambda a,b:None,prepare)

    def two_group_transfer_job(self):
        self.export()
        job=control.load_job(self.csv)
        first=job["sections"][0]
        end=np.asarray(first["segments"][-1]["positions"][-1])
        mid=end.copy(); mid[1]=.10
        target=end.copy(); target[0]+=.15
        finish=target.copy(); finish[0]+=.05
        second={"group_id":"2","poses":first["poses"],
                "segments":[{"kind":"transfer","positions":[end.tolist(),mid.tolist()]},
                            {"kind":"transfer","positions":[mid.tolist(),target.tolist()]},
                            {"kind":"paint","positions":[target.tolist(),finish.tolist()]}]}
        job["sections"].append(second)
        return job,end,mid,target

    def export_two_groups_without_connections(self):
        self.data["sections"][0]["segments"].insert(0,
            {"kind":"transfer","positions":path([-.1,0.]).tolist()})
        self.data["sections"].append({"section":8,"poses":poses([.3,.4]),
            "segments":[{"kind":"transfer","positions":path([.1,.2,.3]).tolist()},
                        {"kind":"paint","positions":path([.3,.4]).tolist()}]})
        self.rows.extend(dict(zip(("x","y","z","qx","qy","qz","qw"),p),
            t=(i+2)*.01,group_id="2") for i,p in enumerate(poses([.3,.4])))
        self.records.extend([{},{}])
        with self.csv.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=["t","x","y","z","qx","qy","qz","qw","group_id"])
            writer.writeheader();writer.writerows(self.rows)
        return self.export()

    def test_export_omits_intergroup_transfer_and_keeps_initial_approach(self):
        plan=json.loads(self.export_two_groups_without_connections().read_text())
        self.assertEqual([s["kind"] for s in plan["sections"][0]["segments"]],["transfer","paint"])
        second=plan["sections"][1]
        self.assertEqual(second["entry_policy"],"plan_at_runtime")
        self.assertEqual(second["segments"],[self.data["sections"][1]["segments"][-1]])
        self.assertEqual(len(self.data["sections"][1]["segments"]),2) # no mutation
        job=control.load_job(self.csv)
        calls=[]
        def approach(a,b):
            calls.append((a.copy(),b.copy()))
            return [a,b]
        queue=control.make_queue(job,path([-.1])[0],approach,
                                  lambda p,pose: {"positions":np.asarray(p)})
        self.assertEqual([k for k,_,_ in queue],["transfer","paint","transfer","paint"])
        self.assertEqual(len(calls),1)
        np.testing.assert_array_equal(calls[0],path([.1,.3]))
        np.testing.assert_array_equal(queue[-1][2]["positions"],path([.3,.4]))

    def test_runtime_transfer_still_fails_closed(self):
        self.export_two_groups_without_connections()
        job=control.load_job(self.csv)
        def prepare(p,pose):
            if pose is None and p[0][0]>=.1:
                raise control.ApproachCandidateRejected("collision")
            return {"positions":np.asarray(p)}
        with self.assertRaisesRegex(PlanRejected,"Group 2 spray-off transfer failed"):
            control.make_queue(job,path([-.1])[0],lambda a,b:[a,b],prepare)

    def test_runtime_entry_policy_rejects_embedded_transfer(self):
        exported=self.export_two_groups_without_connections()
        data=json.loads(exported.read_text())
        data["sections"][1]["segments"].insert(0,self.data["sections"][1]["segments"][0])
        exported.write_text(json.dumps(data))
        with self.assertRaisesRegex(PlanRejected,"Invalid inter-group entry policy"):
            control.load_job(self.csv)

    def test_new_group_uses_optimizer_without_touching_paint_or_initial_approach(self):
        self.export_two_groups_without_connections()
        job=control.load_job(self.csv)
        calls=[]
        def optimizer(a,b):
            calls.append((a.copy(),b.copy()))
            return {"positions":np.asarray([a,b])}
        queue=control.make_queue(job,path([-.1])[0],lambda *_:self.fail("Unexpected legacy planning"),
            lambda p,pose:{"positions":np.asarray(p)},intergroup_optimizer=optimizer)
        self.assertEqual([k for k,_,_ in queue],["transfer","paint","transfer","paint"])
        np.testing.assert_array_equal(calls[0],path([.1,.3]))
        np.testing.assert_array_equal(queue[-1][2]["positions"],path([.3,.4]))

    def test_valid_intergroup_transfer_is_reused(self):
        job,_,_,_=self.two_group_transfer_job()
        queue=control.make_queue(job,np.zeros(7),lambda *_:self.fail("Unexpected replan"),
                                  lambda p,pose: {"positions":np.asarray(p)})
        self.assertEqual([kind for kind,_,_ in queue],["paint","transfer","transfer","paint"])

    def test_intergroup_replan_discards_partial_recorded_transfer(self):
        job,end,mid,target=self.two_group_transfer_job()
        calls=[]
        def approach(a,b):
            calls.append((a.copy(),b.copy()))
            return [a,b]
        def prepare(p,pose):
            if pose is None and np.array_equal(p[0],mid):
                raise control.ApproachCandidateRejected("collision at saved intergroup edge")
            return {"positions":np.asarray(p)}
        queue=control.make_queue(job,np.zeros(7),approach,prepare)
        self.assertEqual([kind for kind,_,_ in queue],["paint","transfer","paint"])
        self.assertEqual(len(calls),1)
        np.testing.assert_array_equal(calls[0][0],end)
        np.testing.assert_array_equal(calls[0][1],target)
        np.testing.assert_array_equal(queue[1][2]["positions"],[end,target])
        for item,section in [(queue[0],job["sections"][0]),(queue[2],job["sections"][1])]:
            np.testing.assert_array_equal(item[2]["positions"],section["segments"][-1]["positions"])

    def test_intergroup_reverse_retry_is_validated_forward(self):
        job,end,_,target=self.two_group_transfer_job()
        calls=[]; checked=[]
        def approach(a,b):
            calls.append((a.copy(),b.copy()))
            return [a,b]
        def prepare(p,pose):
            if pose is None:
                checked.append(np.asarray(p))
                if len(calls)<2:
                    raise control.ApproachCandidateRejected("collision")
            return {"positions":np.asarray(p)}
        queue=control.make_queue(job,np.zeros(7),approach,prepare)
        self.assertEqual(len(calls),2)
        np.testing.assert_array_equal(calls[1],[target,end])
        np.testing.assert_array_equal(checked[-1],[end,target])
        self.assertEqual([kind for kind,_,_ in queue],["paint","transfer","paint"])

    def test_all_intergroup_replans_fail_closed(self):
        job,_,_,_=self.two_group_transfer_job()
        calls=[]
        def approach(a,b):
            calls.append((a,b))
            return [a,b]
        def prepare(p,pose):
            if pose is None:
                raise control.ApproachCandidateRejected("collision")
            return {"positions":np.asarray(p)}
        with self.assertRaisesRegex(PlanRejected,"Group 2 spray-off transfer failed"):
            control.make_queue(job,np.zeros(7),approach,prepare)
        self.assertEqual(len(calls),3)

    def test_intergroup_service_failure_is_not_replanned(self):
        job,_,_,_=self.two_group_transfer_job()
        def prepare(p,pose):
            if pose is None:
                raise PlanRejected("Service timeout")
            return {"positions":np.asarray(p)}
        with self.assertRaisesRegex(PlanRejected,"Service timeout"):
            control.make_queue(job,np.zeros(7),lambda *_:self.fail("Unexpected replan"),prepare)

    def test_intergroup_paint_failure_is_not_replanned(self):
        job,_,_,_=self.two_group_transfer_job()
        def prepare(p,pose):
            if pose is not None and np.array_equal(p[0],job["sections"][1]["segments"][-1]["positions"][0]):
                raise PlanRejected("Acceleration limit exceeded")
            return {"positions":np.asarray(p)}
        with self.assertRaisesRegex(PlanRejected,"Acceleration limit exceeded"):
            control.make_queue(job,np.zeros(7),lambda *_:self.fail("Unexpected replan"),prepare)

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


class IntergroupOptimizationTests(unittest.TestCase):
    def setUp(self):
        self.q=np.zeros((5,7))
        self.q[:,0]=[0,.1,.2,.3,.4]
        self.q[:,1]=[0,.3,.2,.3,0]
        self.velocity=np.ones(7)
        self.logs=[]
    def prepare(self,q,pose):
        return dict(positions=q,velocities=np.zeros_like(q),
                    duration=float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum()))
    def test_direct_success_avoids_rrt(self):
        plan=control.optimize_group_transfer(self.q[0],self.q[-1],
            lambda *_:self.fail("Unexpected RRT"),self.prepare,self.velocity,log=self.logs.append)
        np.testing.assert_array_equal(plan["positions"],self.q[[0,-1]])
    def test_shortcuts_preserve_endpoints_and_reduce_travel(self):
        candidates=control.shortcut_variants(self.q,self.velocity)
        self.assertTrue(1<=len(candidates)<=3)
        for candidate in candidates:
            np.testing.assert_array_equal(candidate[[0,-1]],self.q[[0,-1]])
            self.assertLess(len(candidate),len(self.q))
            self.assertLess(self.prepare(candidate,None)["duration"],self.prepare(self.q,None)["duration"])
    def test_chooses_fastest_valid_detour_not_rejected_candidate(self):
        calls=[]
        def prepare(q,pose):
            calls.append(q.copy())
            if len(q)==2 or (len(calls)==3):
                raise control.ApproachCandidateRejected("obstacle")
            return self.prepare(q,pose)
        plan=control.optimize_group_transfer(self.q[0],self.q[-1],lambda *_:self.q,
                                               prepare,self.velocity,log=self.logs.append)
        self.assertLess(plan["duration"],self.prepare(self.q,None)["duration"])
        self.assertFalse(np.array_equal(plan["positions"],calls[2]))
        np.testing.assert_array_equal(plan["positions"][[0,-1]],self.q[[0,-1]])
    def test_fatal_service_error_does_not_trigger_any_detour(self):
        def prepare(*_):
            raise PlanRejected("Service timeout")
        with self.assertRaisesRegex(PlanRejected,"Service timeout"):
            control.optimize_group_transfer(self.q[0],self.q[-1],
                lambda *_:self.fail("Unexpected RRT"),prepare,self.velocity,log=self.logs.append)
    def test_all_candidates_fail_closed(self):
        def prepare(*_):
            raise control.ApproachCandidateRejected("collision")
        calls=[]
        def approach(a,b):
            calls.append((a.copy(),b.copy()))
            return self.q if np.array_equal(a,self.q[0]) else self.q[::-1]
        with self.assertRaisesRegex(control.ApproachCandidateRejected,"No collision-valid"):
            control.optimize_group_transfer(self.q[0],self.q[-1],approach,prepare,self.velocity,log=self.logs.append)
        self.assertEqual(len(calls),3)
        np.testing.assert_array_equal(calls[1],[self.q[-1],self.q[0]])


class SceneFingerprintTests(unittest.TestCase):
    """Representative ROS messages, exercising real field-based comparison."""
    class Msg(SimpleNamespace):
        def get_fields_and_field_types(self):
            return dict.fromkeys(vars(self),"mock")

    def fixture(self):
        M=self.Msg
        header=lambda: M(frame_id="base",stamp=M(sec=1,nanosec=2))
        mesh=lambda: M(vertices=[M(x=0.0,y=0.0,z=0.0),M(x=1.0,y=0.0,z=0.0)],
                       triangles=[M(vertex_indices=[0,1,0])])
        obj=lambda name: M(id=name,header=header(),meshes=[mesh()],mesh_poses=[M(x=0.0)])
        return M(world=M(collision_objects=[obj("pump_collision"),obj("fixture")],
                         octomap=M(header=header(),origin=M(x=0.0),octomap=M(
                             header=header(),data=[1,2],resolution=.01))),
                 allowed_collision_matrix=M(entry_names=["a","b"],
                     entry_values=[M(enabled=[True,False]),M(enabled=[False,False])],
                     default_entry_names=["a","b"],default_entry_values=[False,False]),
                 fixed_frame_transforms=[M(header=header(),child_frame_id="world",
                                           transform=M(x=0.0))],
                 link_padding=[M(link_name="a",padding=.01),M(link_name="b",padding=.02)],
                 link_scale=[M(link_name="a",scale=1.0)],
                 robot_state=M(joint_state=M(name=[*control.JOINTS,"other"],
                                            position=[0.0]*8,header=header()),
                     multi_dof_joint_state=M(header=header(),joint_names=["floating"],
                                             transforms=[M(x=0.0)],twist=[M(x=0.0)],wrench=[]),
                     attached_collision_objects=[M(object=obj("tool"),link_name="hand")]))

    def test_timestamps_order_and_controlled_motion_do_not_change_fingerprint(self):
        scene=self.fixture()
        before=control.scene_fingerprints(scene)
        world=scene.world
        world.collision_objects.reverse()
        world.collision_objects[0].header.stamp.sec=123
        world.octomap.octomap.header.stamp.nanosec=500
        scene.fixed_frame_transforms[0].header.stamp.sec=42
        scene.link_padding.reverse()
        acm=scene.allowed_collision_matrix
        acm.entry_names.reverse()
        acm.entry_values.reverse()
        for row in acm.entry_values:
            row.enabled.reverse()
        acm.default_entry_names.reverse()
        acm.default_entry_values.reverse()
        scene.robot_state.joint_state.position[0]=.25
        scene.robot_state.multi_dof_joint_state.twist[0].x=.1
        scene.robot_state.multi_dof_joint_state.header.stamp.sec=99
        self.assertEqual(before,control.scene_fingerprints(scene))
        control.assert_scene_unchanged(before,control.scene_fingerprints(scene),"since preflight")

    def test_physical_and_safety_changes_detected_and_named(self):
        cases=[
            ("world object pump_collision",lambda s:setattr(s.world.collision_objects[0].mesh_poses[0],"x",.001)),
            ("world object pump_collision",lambda s:setattr(s.world.collision_objects[0].meshes[0].vertices[0],"x",.000001)),
            ("world object pump_collision",lambda s:s.world.collision_objects[0].meshes[0].triangles[0].vertex_indices.__setitem__(0,1)),
            ("world object pump_collision",lambda s:setattr(s.world.collision_objects[0].header,"frame_id","other")),
            ("world object fixture",lambda s:s.world.collision_objects.pop()),
            ("octomap",lambda s:s.world.octomap.octomap.data.append(3)),
            ("allowed collision matrix",lambda s:s.allowed_collision_matrix.entry_values[0].enabled.__setitem__(1,True)),
            ("allowed collision matrix",lambda s:s.allowed_collision_matrix.default_entry_values.__setitem__(0,True)),
            ("fixed transform base -> world",lambda s:setattr(s.fixed_frame_transforms[0].transform,"x",.001)),
            ("link padding a",lambda s:setattr(s.link_padding[0],"padding",0.0)),
            ("link scale a",lambda s:setattr(s.link_scale[0],"scale",.99)),
            ("attached object tool",lambda s:setattr(s.robot_state.attached_collision_objects[0],"link_name","other")),
            ("other joint other",lambda s:s.robot_state.joint_state.position.__setitem__(-1,.001)),
            ("multi-DOF joint floating",lambda s:setattr(s.robot_state.multi_dof_joint_state.transforms[0],"x",.001))]
        for label,change in cases:
            with self.subTest(label=label):
                scene=self.fixture()
                before=control.scene_fingerprints(scene)
                change(scene)
                for context in ("since preflight","during simulated execution"):
                    with self.assertRaises(PlanRejected) as caught:
                        control.assert_scene_unchanged(before,control.scene_fingerprints(scene),context)
                    self.assertIn(label,str(caught.exception))
                    self.assertIn(context,str(caught.exception))

    def test_malformed_or_duplicate_scene_fails_closed(self):
        for change in [
                lambda s:s.world.collision_objects.append(s.world.collision_objects[0]),
                lambda s:s.robot_state.joint_state.position.pop(),
                lambda s:s.robot_state.multi_dof_joint_state.transforms.clear(),
                lambda s:s.allowed_collision_matrix.entry_values[0].enabled.pop(),
                lambda s:setattr(s.world.octomap.origin,"x",float("nan"))]:
            scene=self.fixture()
            change(scene)
            with self.assertRaises(PlanRejected):
                control.scene_fingerprints(scene)


class DenseApproachTests(unittest.TestCase):
    def params(self,values=None):
        values=control.APPROACH_CONFIG if values is None else values
        return SimpleNamespace(keys=list(values),values=list(values.values()))

    def test_config_readback_is_strict(self):
        self.assertTrue(control.approach_config_matches(self.params()))
        for key,value in (("type","geometric::RRT"),("range","bad"),
                          ("longest_valid_segment_fraction","0.01"),
                          ("enforce_joint_model_state_space","false"),
                          ("enforce_joint_model_state_space","true")):
            self.assertFalse(control.approach_config_matches(self.params(
                dict(control.APPROACH_CONFIG,**{key:value}))))
        self.assertFalse(control.approach_config_matches(self.params({})))

    def test_register_only_named_fake_hardware_planner_and_read_back(self):
        from unittest.mock import patch
        from types import ModuleType
        srv=ModuleType("moveit_msgs.srv")
        srv.GetPlannerParams=SimpleNamespace(Request=lambda: SimpleNamespace())
        srv.SetPlannerParams=SimpleNamespace(Request=lambda: SimpleNamespace(params=SimpleNamespace()))
        live={}
        events=[]
        def call(name,req):
            events.append(name)
            self.assertEqual(req.pipeline_id,"ompl")
            self.assertEqual(req.group,control.GROUP)
            self.assertEqual(req.planner_config,control.APPROACH_PLANNER)
            if name=="/set_planner_params":
                self.assertTrue(req.replace)
                live.update(zip(req.params.keys,req.params.values))
                return SimpleNamespace()
            return SimpleNamespace(params=self.params(live))
        runtime=SimpleNamespace(call=call,verify_simulation=lambda:events.append("fake hardware verified"))
        with patch.dict(sys.modules,{"moveit_msgs.srv":srv}):
            control.Runtime.ensure_approach_planner(runtime)
            control.Runtime.ensure_approach_planner(runtime)
        self.assertEqual(events,["/get_planner_params","fake hardware verified",
                                "/set_planner_params","/get_planner_params","/get_planner_params"])
        self.assertEqual(live,control.APPROACH_CONFIG)

    def test_missing_readback_fails_before_planning(self):
        from unittest.mock import patch
        from types import ModuleType
        srv=ModuleType("moveit_msgs.srv")
        srv.GetPlannerParams=SimpleNamespace(Request=lambda: SimpleNamespace())
        srv.SetPlannerParams=SimpleNamespace(Request=lambda: SimpleNamespace(params=SimpleNamespace()))
        runtime=SimpleNamespace(call=lambda *_:SimpleNamespace(params=self.params({})),
                                verify_simulation=lambda:None)
        with patch.dict(sys.modules,{"moveit_msgs.srv":srv}):
            with self.assertRaisesRegex(PlanRejected,"not accepted"):
                control.Runtime.ensure_approach_planner(runtime)

    def test_dense_straight_segments_compressed_without_cutting_corners(self):
        left=path(np.linspace(0.,.5,101))
        right=left[-1]+np.column_stack([np.zeros(101),np.linspace(0.,.4,101),np.zeros((101,5))])
        dense=np.vstack([left,right[1:]])
        expected=np.vstack([left[0],left[-1],right[-1]])
        np.testing.assert_array_equal(control.compress_collinear_edges(dense),expected)

    def test_backtracking_and_deviation_preserved(self):
        q=path([0.,.2,.1,.4])
        np.testing.assert_array_equal(control.compress_collinear_edges(q),q)
        q=path([0.,.1,.2])
        q[1,1]=1e-5
        np.testing.assert_array_equal(control.compress_collinear_edges(q),q)

    def test_named_planner_selected_with_exact_target(self):
        from unittest.mock import patch
        from types import ModuleType
        srv=ModuleType("moveit_msgs.srv")
        msg=ModuleType("moveit_msgs.msg")
        msg.Constraints=msg.JointConstraint=SimpleNamespace
        srv.GetMotionPlan=SimpleNamespace(Request=lambda:SimpleNamespace(motion_plan_request=SimpleNamespace()))
        a,b=path([0.,.4])
        events=[]
        def call(name,req,timeout):
            events.append(name)
            m=req.motion_plan_request
            self.assertEqual(m.planner_id,control.APPROACH_PLANNER)
            self.assertEqual(m.pipeline_id,"ompl")
            np.testing.assert_array_equal([j.position for j in m.goal_constraints[0].joint_constraints],b)
            jt=SimpleNamespace(joint_names=control.JOINTS,
                               points=[SimpleNamespace(positions=q) for q in path([0.,.1,.2,.4])])
            return SimpleNamespace(motion_plan_response=SimpleNamespace(error_code=SimpleNamespace(val=1),
                trajectory=SimpleNamespace(joint_trajectory=jt)))
        runtime=SimpleNamespace(ensure_approach_planner=lambda:events.append("verified"),
                                state_with=lambda q:q,call=call,args=SimpleNamespace(velocity_scale=.5,acceleration_scale=.8))
        with patch.dict(sys.modules,{"moveit_msgs.srv":srv,"moveit_msgs.msg":msg}):
            result=control.Runtime.approach(runtime,a,b)
        self.assertEqual(events,["verified","/plan_kinematic_path"])
        np.testing.assert_array_equal(result,path([0.,.4]))


class LiveParameterSnapshotTests(unittest.TestCase):
    PT=SimpleNamespace(PARAMETER_NOT_SET=0,PARAMETER_BOOL=1,PARAMETER_INTEGER=2,
                       PARAMETER_DOUBLE=3,PARAMETER_STRING=4)

    def setUp(self):
        self.names=["joint.has_acceleration_limits","joint.max_acceleration",
                    "joint.min_position","joint.max_velocity","joint.max_jerk"]
        self.urdf="<robot name='robot'><link name='base'/></robot>"

    def values(self):
        N=SimpleNamespace
        return [N(type=4,string_value=self.urdf,double_value=0.0),
                N(type=1,bool_value=True,double_value=0.0),
                N(type=3,double_value=2.0,integer_value=0),
                N(type=0,double_value=0.0,bool_value=False),
                N(type=2,integer_value=4,double_value=0.0),
                N(type=0,double_value=0.0)]

    def snapshot(self,values):
        return control.robot_parameter_snapshot(self.names,values,self.PT)

    def test_unselected_variant_storage_does_not_change_model(self):
        first=self.values()
        second=self.values()
        second[0].double_value=float("nan")
        second[1].double_value=float("nan")
        second[2].integer_value=42
        second[3].double_value=123.0
        second[3].bool_value=True
        second[4].double_value=-9.0
        second[5].double_value=float("nan")
        self.assertNotEqual(first,second)
        self.assertEqual(self.snapshot(first),self.snapshot(second))
        control.assert_robot_parameters_unchanged(*self.snapshot(first),*self.snapshot(second))

    def test_every_real_limit_change_is_rejected_with_parameter_name_and_values(self):
        for index,typ,field,new in [(1,1,"bool_value",False),(2,3,"double_value",1.9),
                                    (3,3,"double_value",-1.1),(4,2,"integer_value",3),
                                    (5,3,"double_value",1.0),(2,2,"integer_value",2)]:
            with self.subTest(index=index,typ=typ):
                changed=self.values()
                changed[index].type=typ
                setattr(changed[index],field,new)
                with self.assertRaises(PlanRejected) as caught:
                    control.assert_robot_parameters_unchanged(*self.snapshot(self.values()),*self.snapshot(changed))
                self.assertIn(self.names[index-1],str(caught.exception))
                self.assertIn(" -> ",str(caught.exception))

    def test_full_robot_description_not_just_tcp_chain(self):
        changed=self.values()
        changed[0].string_value=self.urdf.replace("base","base2")
        with self.assertRaisesRegex(PlanRejected,"robot_description changed.*SHA256"):
            control.assert_robot_parameters_unchanged(*self.snapshot(self.values()),*self.snapshot(changed))

    def test_missing_invalid_parameter_response_rejected(self):
        variants=[self.values()[:-1],self.values(),self.values(),self.values()]
        variants[1][0].type=0
        variants[2][0].string_value=""
        variants[3][2].type=4
        for values in variants:
            with self.assertRaises(PlanRejected):
                self.snapshot(values)

    def test_nonfinite_active_payload_is_not_equivalent_to_valid_limit(self):
        changed=self.values()
        changed[2].double_value=float("nan")
        with self.assertRaisesRegex(PlanRejected,"max_acceleration"):
            control.assert_robot_parameters_unchanged(*self.snapshot(self.values()),*self.snapshot(changed))
        # Stable NaN representations are relevant for disabled, unused jerk
        # parameters only; resolve_joint_limits still rejects active NaN.
        disabled1=self.values()
        disabled2=self.values()
        for values in (disabled1,disabled2):
            values[-1].type=3
            values[-1].double_value=float("nan")
        self.assertEqual(self.snapshot(disabled1),self.snapshot(disabled2))

    def test_runtime_recheck_uses_single_read_and_rejects_real_changes(self):
        from unittest.mock import patch
        from types import ModuleType
        msg=ModuleType("rcl_interfaces.msg")
        msg.ParameterType=self.PT
        expected=self.snapshot(self.values())
        current=self.values()
        calls=[]
        def parameters(names):
            calls.append(names)
            return current
        runtime=SimpleNamespace(verify_simulation=lambda:None,scene=lambda:None,
                    scene_signature=lambda _:{"world":"same"},initial_scene_signature={"world":"same"},
                    joint_state=lambda _:np.zeros(7),parameter_names=self.names,
                    robot_description=expected[0],limit_parameters=expected[1],parameters=parameters)
        with patch.dict(sys.modules,{"rcl_interfaces.msg":msg}):
            current[3].double_value=10.0
            control.Runtime.recheck(runtime,np.zeros(7))
            self.assertEqual(calls,[["robot_description",*self.names]])
            current[2].double_value=1.0
            with self.assertRaisesRegex(PlanRejected,"max_acceleration"):
                control.Runtime.recheck(runtime,np.zeros(7))




class RealDryRunTests(unittest.TestCase):
    def setUp(self):
        self.model=LinearModel()
        self.velocity=np.full(7,2.)
        self.acceleration=np.full(7,2.)
        self.jerk=np.full(7,10.)
        self.original=retime(path([0.,.05,.1]),self.model,self.velocity,self.acceleration,
                             paint_speed=.15,jerk=self.jerk)
        self.plan=control.dry_run_plan(self.original,self.model,self.velocity,self.acceleration,self.jerk)

    def test_uniform_dilation_preserves_spline_and_source_speed(self):
        factor=self.plan["dry_run_factor"]
        self.assertGreaterEqual(factor,10)
        self.assertAlmostEqual(self.original["cruise_speed"],.15)
        self.assertAlmostEqual(self.plan["cruise_speed"],.15/factor)
        np.testing.assert_array_equal(self.plan["positions"],self.original["positions"])
        for t in np.linspace(0,self.original["duration"],101):
            np.testing.assert_allclose(self.plan["spline"](factor*t),self.original["spline"](t),atol=1e-12)
        validate_bounds(self.plan["spline"],self.model.lower,self.model.upper,
                        np.minimum(self.velocity,control.DRY_RUN_MAX_JOINT_VELOCITY),
                        np.minimum(self.acceleration,control.DRY_RUN_MAX_JOINT_ACCELERATION),self.jerk)
        validate_paint_geometry(self.plan,self.model,poses([0.,.05,.1]),list(validation_samples(self.plan)))

    def test_position_margin_does_not_widen_original_limits(self):
        self.model.lower=self.model.lower.copy()
        self.model.lower[0]=0.
        with self.assertRaisesRegex(PlanRejected,"Position limit"):
            control.dry_run_plan(self.original,self.model,self.velocity,self.acceleration,self.jerk)
        self.assertEqual(self.model.lower[0],0.)

    def test_one_group_and_300_or_lower_only(self):
        for count,speed in [(0,150),(2,150),(1,300.01),(1,0),(1,-1),
                            (1,float("nan")),(1,float("inf")),(1,True)]:
            with self.subTest(count=count,speed=speed):
                with self.assertRaises(PlanRejected):
                    control.require_one_dry_run_group({"sections":[{}]*count,"painting_speed_mm_s":speed})
        for speed in (50,150,250,300):
            with self.subTest(speed=speed):
                self.assertEqual(control.require_one_dry_run_group({"sections":[{"group_id":1}],"painting_speed_mm_s":speed}),
                                 {"group_id":1})

    def test_physical_nominal_speed_policy_checks_every_section(self):
        job={"sections":[{"painting_speed_mm_s":250},{"painting_speed_mm_s":300}],
             "painting_speed_mm_s":300}
        control.require_physical_painting_speed(job)
        job["sections"][1]["painting_speed_mm_s"]=301
        with self.assertRaises(PlanRejected):
            control.require_physical_painting_speed(job)
        job["sections"][1]["painting_speed_mm_s"]=300
        job["painting_speed_mm_s"]=301
        with self.assertRaises(PlanRejected):
            control.require_physical_painting_speed(job)

    def test_real_motion_300_reaches_preflight_but_above_300_does_not(self):
        from unittest.mock import Mock
        runtime=SimpleNamespace(real_motion=True,real_preflight=True,
            verify_real_preflight=Mock(side_effect=PlanRejected("preflight sentinel")))
        for speed in (250,300):
            job={"sections":[{"painting_speed_mm_s":speed}],"painting_speed_mm_s":speed}
            with self.assertRaisesRegex(PlanRejected,"preflight sentinel"):
                control.Runtime.run(runtime,job)
        self.assertEqual(runtime.verify_real_preflight.call_count,2)
        runtime.verify_real_preflight.reset_mock()
        with self.assertRaisesRegex(PlanRejected,"300 mm/s"):
            control.Runtime.run(runtime,{"sections":[{}],"painting_speed_mm_s":301})
        runtime.verify_real_preflight.assert_not_called()

    def tracking(self):
        t=self.plan["duration"]/2
        ns=round(t*1e9)
        q=self.plan["spline"](ns/1e9)
        stamp=SimpleNamespace(sec=ns//10**9,nanosec=ns%10**9)
        return SimpleNamespace(joint_names=list(control.JOINTS),
            desired=SimpleNamespace(positions=q.copy(),time_from_start=stamp),
            actual=SimpleNamespace(positions=q.copy(),velocities=np.zeros(7)))

    def test_tracking_rejects_missing_nonfinite_or_wrong_desired_and_actual(self):
        self.assertEqual(len(control.check_dry_run_tracking(self.tracking(),self.plan,self.model,self.velocity)[0]),7)
        for modify in [
            lambda f:f.joint_names.pop(),
            lambda f:f.actual.positions.__setitem__(3,float("nan")),
            lambda f:f.actual.positions.__setitem__(3,.005),
            lambda f:f.desired.positions.__setitem__(3,.005),
            lambda f:setattr(f.actual,"velocities",np.full(7,1.)),
            lambda f:setattr(f.desired.time_from_start,"sec",-1)]:
            f=self.tracking()
            modify(f)
            with self.assertRaises(PlanRejected):
                control.check_dry_run_tracking(f,self.plan,self.model,self.velocity)

    def runtime(self):
        from unittest.mock import Mock
        q=np.zeros(7)
        r=SimpleNamespace(real_preflight=True,real_dry_run=True,dry_run_authorized=False,
            model=self.model,args=SimpleNamespace(ready_position_only=False),
            feedback_velocity_unresolved=False,stationary_feedback_verified=True,verify_real_preflight=Mock(),verify_simulation=Mock(),
            load_model=Mock(),verify_product_mesh=Mock(return_value=SimpleNamespace(robot_state=None)),
            scene_signature=Mock(),joint_state=Mock(return_value=q),verify_measured_stationary=Mock(),
            validity=Mock(),approach=Mock(),prepare=Mock(),optimized_intergroup=Mock(),recheck=Mock(),
            emit=Mock(),execute=Mock(),prepare_real_dry_run=Mock(),authorize_real_dry_run=Mock(),
            execute_real_segment=Mock())
        r.require_real_dry_run_clearance=lambda:control.Runtime.require_real_dry_run_clearance(r)
        return r

    def job(self):
        return {"painting_speed_mm_s":150,"sections":[{"group_id":1,
                "segments":[{"positions":self.original["positions"]}]}]}

    def test_no_motion_when_velocity_unresolved_or_start_outside(self):
        from unittest.mock import patch
        r=self.runtime()
        r.feedback_velocity_unresolved=True
        with patch.object(control,"make_queue") as queue:
            with self.assertRaisesRegex(PlanRejected,"velocity feedback"):
                control.Runtime.run(r,self.job())
            queue.assert_not_called()
        r.execute_real_segment.assert_not_called()
        r.authorize_real_dry_run.assert_not_called()
        r=self.runtime()
        r.model.lower=r.model.lower.copy()
        r.model.lower[3]=0.
        q=np.zeros(7);q[3]=-.0001918058988
        r.joint_state.return_value=q
        with patch.object(control,"make_queue") as queue:
            with self.assertRaisesRegex(PlanRejected,"outside joint position"):
                control.Runtime.run(r,self.job())
            queue.assert_not_called()
        r.execute_real_segment.assert_not_called()

    def test_confirmation_and_final_recheck_before_dispatch(self):
        from unittest.mock import patch
        r=self.runtime()
        queue=[("transfer",1,self.plan),("paint",1,self.plan)]
        r.prepare_real_dry_run.return_value=queue
        r.authorize_real_dry_run.side_effect=PlanRejected("Declined")
        with patch.object(control,"make_queue",return_value=queue):
            with self.assertRaisesRegex(PlanRejected,"Declined"):
                control.Runtime.run(r,self.job())
        r.execute_real_segment.assert_not_called()
        r=self.runtime()
        r.prepare_real_dry_run.return_value=queue
        r.recheck.side_effect=[None,None,PlanRejected("Changed")]
        with patch.object(control,"make_queue",return_value=queue):
            with self.assertRaisesRegex(PlanRejected,"Changed"):
                control.Runtime.run(r,self.job())
        r.execute_real_segment.assert_not_called()

    def test_only_real_dry_run_dispatch_and_no_fallback_after_failure(self):
        from unittest.mock import patch
        r=self.runtime()
        queue=[("transfer",1,self.plan),("paint",1,self.plan)]
        r.prepare_real_dry_run.return_value=queue
        def fail(plan):
            self.assertTrue(r.dry_run_authorized)
            raise PlanRejected("Tracking failed")
        r.execute_real_segment.side_effect=fail
        with patch.object(control,"make_queue",return_value=queue):
            with self.assertRaisesRegex(PlanRejected,"Tracking failed"):
                control.Runtime.run(r,self.job())
        r.execute_real_segment.assert_called_once()
        self.assertFalse(r.dry_run_authorized)
        r.execute.assert_not_called()
        r.verify_simulation.assert_not_called()

    def test_real_segment_requires_operator_authorization_before_ros_import(self):
        r=self.runtime()
        with self.assertRaisesRegex(PlanRejected,"operator authorization"):
            control.Runtime.execute_real_segment(r,self.plan)

    def test_noninteractive_or_declined_confirmation_fails(self):
        from unittest.mock import patch
        r=self.runtime()
        with patch.object(control.sys.stdin,"isatty",return_value=False):
            with self.assertRaisesRegex(PlanRejected,"interactive"):
                control.Runtime.authorize_real_dry_run(r)
        with patch.object(control.sys.stdin,"isatty",return_value=True),patch("builtins.input",return_value="yes"):
            with self.assertRaisesRegex(PlanRejected,"not authorized"):
                control.Runtime.authorize_real_dry_run(r)


    def test_scheduled_feedback_timestamp_supports_humble_zero_time_field(self):
        f=self.tracking()
        t=f.desired.time_from_start.sec+f.desired.time_from_start.nanosec/1e9
        start=100.
        ns=round((start+t)*1e9)
        f.header=SimpleNamespace(stamp=SimpleNamespace(sec=ns//10**9,nanosec=ns%10**9))
        f.desired.time_from_start=SimpleNamespace(sec=0,nanosec=0)
        _,elapsed=control.check_dry_run_tracking(f,self.plan,self.model,self.velocity,
                        scheduled_start=start,now=start+t+.01)
        self.assertAlmostEqual(elapsed,t)
        with self.assertRaisesRegex(PlanRejected,"timestamp"):
            control.check_dry_run_tracking(f,self.plan,self.model,self.velocity,
                            scheduled_start=start,now=start+t+1.)

    def test_dry_run_rechecks_collision_and_does_not_reuse_a_failed_segment(self):
        from unittest.mock import Mock
        runtime=SimpleNamespace(model=self.model,velocity=self.velocity,acceleration=self.acceleration,
                                jerk=self.jerk,checked=set(),check_cancel=Mock(),
                                validity=Mock(side_effect=PlanRejected("collision")))
        with self.assertRaisesRegex(PlanRejected,"collision"):
            control.Runtime.prepare_real_dry_run(runtime,[("paint",1,self.original)],
                                                 {"poses":poses([0.,.05,.1])})
        runtime.validity.assert_called_once()
        self.assertEqual(runtime.checked,set())

    def test_single_group_success_is_only_reported_after_both_segments(self):
        from unittest.mock import patch
        r=self.runtime()
        queue=[("transfer",1,self.plan),("paint",1,self.plan)]
        r.prepare_real_dry_run.return_value=queue
        with patch.object(control,"make_queue",return_value=queue):
            control.Runtime.run(r,self.job())
        self.assertEqual(r.execute_real_segment.call_count,2)
        r.execute.assert_not_called()
        self.assertFalse(r.dry_run_authorized)

    def test_close_requests_cancel_for_pending_accepted_real_goal(self):
        from unittest.mock import Mock
        accepted=SimpleNamespace(accepted=True,cancel_goal_async=Mock(),
                                 get_result_async=Mock())
        reply=Mock()
        reply.done.return_value=True
        reply.result.return_value=SimpleNamespace(goals_canceling=[1])
        accepted.cancel_goal_async.return_value=reply
        accepted.get_result_async.return_value=reply
        pending=Mock()
        pending.done.return_value=True
        pending.result.return_value=accepted
        r=SimpleNamespace(real_dry_run=True,active=None,pending_real_goal=pending,
                          ros=SimpleNamespace(spin_until_future_complete=Mock()),
                          node=SimpleNamespace(destroy_node=Mock()))
        control.Runtime.close(r)
        accepted.cancel_goal_async.assert_called_once()
        r.node.destroy_node.assert_called_once()


    def test_dry_run_never_widens_controller_tolerances(self):
        PT=SimpleNamespace(PARAMETER_DOUBLE=3,PARAMETER_INTEGER=2)
        values=[SimpleNamespace(type=3,double_value=v) for v in
                [.0005]+[.1]*6+[.0002]+[0.]*6+[.005,.2]]
        path_tol,goal_tol,stop_tol,goal_time=control.dry_run_controller_tolerances(values,PT)
        self.assertEqual(path_tol,[.0005]+[.001]*6)
        self.assertEqual(goal_tol,[.0002]+[.001]*6)
        self.assertEqual(stop_tol,.005)
        self.assertEqual(goal_time,.2)
        values[0].double_value=-1.
        with self.assertRaises(PlanRejected):
            control.dry_run_controller_tolerances(values,PT)

    def test_real_controller_goal_preserves_derivatives_and_rejection_stops_sequence(self):
        from unittest.mock import Mock,patch
        from types import ModuleType
        def stamp():
            return SimpleNamespace(sec=0,nanosec=0)
        def goal():
            return SimpleNamespace(trajectory=SimpleNamespace(joint_names=[],points=[],
                    header=SimpleNamespace(stamp=stamp())),goal_time_tolerance=stamp())
        def point(**kw):
            return SimpleNamespace(time_from_start=stamp(),**kw)
        modules={}
        for name,symbols in {
            "control_msgs.action":{"FollowJointTrajectory":SimpleNamespace(Goal=goal)},
            "control_msgs.msg":{"JointTolerance":SimpleNamespace},
            "trajectory_msgs.msg":{"JointTrajectoryPoint":point},
            "action_msgs.msg":{"GoalStatus":SimpleNamespace()},
            "rclpy.action":{"ActionClient":Mock()},
            "moveit_msgs.srv":{"GetPlanningScene":Mock(),"GetStateValidity":Mock()},
            "moveit_msgs.msg":{"PlanningSceneComponents":Mock()},
            "rcl_interfaces.srv":{"GetParameters":Mock()},
            "rcl_interfaces.msg":{"ParameterType":Mock()}}.items():
            modules[name]=ModuleType(name)
            for symbol,value in symbols.items():
                setattr(modules[name],symbol,value)
        runtime=self.runtime()
        runtime.dry_run_authorized=True
        runtime.dry_run_tolerances=([.0005]*7,[.0004]*7,.005,.5)
        runtime.node=SimpleNamespace(get_clock=lambda:SimpleNamespace(
            now=lambda:SimpleNamespace(nanoseconds=100_000_000_000)))
        runtime.executor=Mock()
        runtime.executor.wait_for_server.return_value=True
        runtime.check_cancel=Mock()
        future=Mock()
        future.done.return_value=True
        future.result.return_value=SimpleNamespace(accepted=False)
        runtime.executor.send_goal_async.return_value=future
        with patch.dict(sys.modules,modules):
            with self.assertRaisesRegex(PlanRejected,"rejected goal"):
                control.Runtime.execute_real_segment(runtime,self.plan)
        sent=runtime.executor.send_goal_async.call_args.args[0]
        self.assertEqual(sent.trajectory.joint_names,control.JOINTS)
        self.assertEqual(sent.trajectory.header.stamp.sec,100)
        self.assertEqual(sent.trajectory.header.stamp.nanosec,500_000_000)
        self.assertEqual(len(sent.trajectory.points),len(self.plan["times"]))
        np.testing.assert_array_equal(sent.trajectory.points[1].positions,self.plan["positions"][1])
        np.testing.assert_array_equal(sent.trajectory.points[1].velocities,self.plan["velocities"][1])
        np.testing.assert_array_equal(sent.trajectory.points[1].accelerations,self.plan["accelerations"][1])
        self.assertEqual(sent.path_tolerance[0].position,.0005)
        self.assertEqual(sent.goal_tolerance[0].velocity,.005)
        self.assertIsNone(runtime.active)
        self.assertIsNone(runtime.pending_real_goal)

    def test_all_groups_physical_motion_uses_only_real_executor_in_order(self):
        from unittest.mock import Mock, patch
        r=self.runtime()
        r.real_dry_run=False
        r.real_motion=True
        r.physical_execution=True
        r.prepare_physical_queue=Mock()
        r.authorize_real_motion=Mock()
        job=self.job()
        job["sections"].append({**job["sections"][0],"group_id":2})
        queue=[("paint",1,self.plan),("transfer",2,self.plan),("paint",2,self.plan)]
        r.prepare_physical_queue.return_value=queue
        with patch.object(control,"make_queue",return_value=queue):
            control.Runtime.run(r,job)
        r.prepare_physical_queue.assert_called_once_with(queue,job["sections"])
        r.authorize_real_motion.assert_called_once()
        self.assertEqual(r.execute_real_segment.call_count,3)
        r.execute.assert_not_called()
        r.authorize_real_dry_run.assert_not_called()
        self.assertFalse(r.dry_run_authorized)

    def test_multi_group_motion_declined_or_failed_stops_entire_queue(self):
        from unittest.mock import Mock, patch
        for declined in (True,False):
            r=self.runtime()
            r.real_dry_run=False
            r.real_motion=True
            r.physical_execution=True
            job=self.job()
            job["sections"].append({**job["sections"][0],"group_id":2})
            queue=[("paint",1,self.plan),("paint",2,self.plan)]
            r.prepare_physical_queue=Mock(return_value=queue)
            r.authorize_real_motion=Mock(side_effect=PlanRejected("declined") if declined else None)
            r.execute_real_segment.side_effect=PlanRejected("tracking failure")
            with patch.object(control,"make_queue",return_value=queue):
                with self.assertRaises(PlanRejected):
                    control.Runtime.run(r,job)
            self.assertEqual(r.execute_real_segment.call_count,0 if declined else 1)
            self.assertFalse(r.dry_run_authorized)
            r.execute.assert_not_called()

    def test_physical_queue_uses_each_groups_own_poses_and_separate_transfer_factor(self):
        from unittest.mock import Mock
        first=self.original
        second=retime(path([.15,.20,.25]),self.model,self.velocity,self.acceleration,
                      paint_speed=.15,jerk=self.jerk)
        transfer=retime_transfer_exact(path([.1,.15]),self.model,self.velocity,self.acceleration,jerk=self.jerk)
        runtime=SimpleNamespace(real_motion=True,args=SimpleNamespace(spray_off_speed_factor=.05),
                    model=self.model,velocity=self.velocity,acceleration=self.acceleration,
                    jerk=self.jerk,checked=set(),check_cancel=Mock(),validity=Mock())
        queue=[("paint",1,first),("transfer",2,transfer),("paint",2,second)]
        result=control.Runtime.prepare_physical_queue(runtime,queue,
                    [{"group_id":1,"poses":poses([0.,.05,.1])},
                     {"group_id":2,"poses":poses([.15,.20,.25])}])
        self.assertEqual([(k,g) for k,g,_ in result],[(k,g) for k,g,_ in queue])
        self.assertGreaterEqual(result[1][2]["dry_run_factor"],20)
        self.assertGreaterEqual(result[0][2]["dry_run_factor"],10)
        runtime.validity.assert_called()
        with self.assertRaises(PlanRejected):
            control.dry_run_plan(transfer,self.model,self.velocity,self.acceleration,self.jerk,speed_factor=.11)

    def test_physical_motion_still_blocks_unresolved_velocity(self):
        from unittest.mock import Mock, patch
        r=self.runtime()
        r.real_dry_run=False
        r.real_motion=True
        r.physical_execution=True
        r.feedback_velocity_unresolved=True
        r.authorize_real_motion=Mock()
        with patch.object(control,"make_queue") as queue:
            with self.assertRaisesRegex(PlanRejected,"velocity feedback"):
                control.Runtime.run(r,self.job())
            queue.assert_not_called()
        r.authorize_real_motion.assert_not_called()
        r.execute_real_segment.assert_not_called()

    def test_physical_action_result_diagnoses_status_and_error_string(self):
        result=SimpleNamespace(status=6,result=SimpleNamespace(error_code=-4,error_string="path tolerance violated"))
        with self.assertRaisesRegex(PlanRejected,"status=6; error_code=-4; error_string='path tolerance violated'"):
            control.real_action_result_details(result,succeeded_status=4,successful_code=0)
        for response in (None,SimpleNamespace(status=4,result=None)):
            with self.assertRaisesRegex(PlanRejected,"missing controller action result"):
                control.real_action_result_details(response,succeeded_status=4,successful_code=0)
        result.status=4
        result.result.error_code=0
        result.result.error_string=""
        self.assertIn("error_code=0",control.real_action_result_details(result,succeeded_status=4,successful_code=0))

    def test_terminal_result_does_not_prove_tracking_coverage(self):
        self.assertIn("no validated",control.physical_tracking_completion_issue(None,-1.,10.,100.))
        self.assertIn("incomplete",control.physical_tracking_completion_issue((99.9,None),9.,10.,100.))
        self.assertIn("stale",control.physical_tracking_completion_issue((99.7,None),10.,10.,100.))
        self.assertIsNone(control.physical_tracking_completion_issue((99.9,None),9.9,10.,100.))

    def test_terminal_callback_order_allows_only_fresh_covered_feedback(self):
        current=[100.]
        feedback=[(99.9,None),9.6]
        def clock():
            return current[0]
        def spin_once(timeout):
            current[0]+=timeout
            feedback[:]=[(current[0],None),9.99]
        control.finish_physical_tracking(lambda:tuple(feedback),lambda:None,duration=10.,
                    spin_once=spin_once,check_cancel=lambda:None,clock=clock)
        self.assertGreater(feedback[1],9.75)

    def test_terminal_callback_wait_cannot_turn_stale_or_partial_into_success(self):
        for tracking,last_t,error in [((99.6,None),10.,None),
                                      ((99.9,None),8.,None),
                                      (None,-1.,None),
                                      ((99.9,None),10.,PlanRejected("tracking error"))]:
            current=[100.]
            def spin_once(timeout):
                current[0]+=timeout
            with self.assertRaises(PlanRejected):
                control.finish_physical_tracking(lambda:(tracking,last_t),lambda:error,duration=10.,
                            spin_once=spin_once,check_cancel=lambda:None,clock=lambda:current[0])

    def test_physical_clearance_requires_completed_stationary_feedback(self):
        r=self.runtime()
        r.stationary_feedback_verified=False
        with self.assertRaisesRegex(PlanRejected,"verified stationary position and velocity feedback"):
            r.require_real_dry_run_clearance()
        r.stationary_feedback_verified=True
        r.require_real_dry_run_clearance()


if __name__=="__main__":
    unittest.main()
