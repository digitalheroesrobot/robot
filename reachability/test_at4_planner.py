import copy
"""Headless moving-conveyor numerical simulation; no ROS or real hardware."""
import csv
import tempfile
import unittest
from unittest.mock import Mock
from pathlib import Path

import numpy as np
from AT4_Planner import (PlanRejected, Cancelled, prepare, export_csv,
                         sample_times, transfer, full_pose_ik, schedule_atx, _continuation_ik)


class LinearRobot:
    lower=np.full(7,-3.)
    upper=np.full(7,3.)
    def fk(self,q):
        jac=np.zeros((3,7)); jac[:3,:3]=np.eye(3)
        return np.asarray(q[:3]),np.eye(3),jac,np.zeros((3,7))


def exact_ik(model,p,r,seed):
    q=seed.copy(); q[:3]=p
    return q


class AT4Tests(unittest.TestCase):
    def setUp(self):
        self.model=LinearRobot()
        self.limits=(np.full(7,2.),np.full(7,10.),np.full(7,np.inf))
        self.settings=dict(conveyor=.03,current_x=.59,axis=[1.,0.,0.],
            x_min=.59,x_max=1.2,resolution=.005,paint_speed=.3,nominal_mm=50.,scale=1.)
        self.initial=np.array([0.,0.,.2,0.,0.,0.,0.])

    def group(self,gid,x,y):
        q=np.zeros((21,7)); q[:,0]=np.linspace(0.,.15,21); q[:,1]=y; q[:,2]=.2
        poses=np.c_[q[:,:3],np.tile([0.,0.,0.,1.],(len(q),1))]
        source=[dict(nozzle_point_product=p[:3],quaternion_product_xyzw=p[3:],
                     surface_point_product=p[:3]+[0,0,.05]) for p in poses]
        section=dict(poses=poses,source_rows=list(range(1,len(q)+1)),section=1,internal_bore=False,
            painting_speed_mm_s=150.,segments=[dict(kind="paint",positions=q)])
        return dict(group_id=gid,selected_x_m=x,validated_job=dict(
            source_records=source,approved_tilt_deg=10.,robot_product_transform=np.eye(4),
            plan=dict(world_x_m=x,sections=[section])))

    def test_side_gap_is_fixed_virtual_aim_not_hole_or_picked_surface(self):
        from AT4_Planner import surface_check
        from Waypoint_Alternatives import constraints_from_rows
        g=self.group(1,.72,.02)["validated_job"]
        source=g["source_records"]
        row=source[1]
        row.update(surface_point_source="SIDE_SPRAY_ON_CONNECTOR",face_index=-1,
                   _atx_side_gap_connector=True,_atx_side_source_group=1)
        section=g["plan"]["sections"][0]
        check=surface_check(section,source,np.eye(4),1.,50.,10.,self.model,lambda:None)
        p=(section["poses"][0,:3]+section["poses"][1,:3])/2
        q=np.r_[p,np.zeros(4)]
        check(0,.5,q,p,np.eye(3))
        virtual=dict(route_method="SIDE_SURFACE",surface_point_source="SIDE_SPRAY_ON_CONNECTOR",
                     surface_tool_x_m="0",surface_tool_y_m="0",surface_tool_z_m=".05")
        c=constraints_from_rows([virtual],{1:.01})[1]
        self.assertEqual(c.minimum_m,c.maximum_m)
        row.pop("_atx_side_gap_connector")
        with self.assertRaisesRegex(PlanRejected,"Invalid side spray-on gap"):
            surface_check(section,source,np.eye(4),1.,50.,10.,self.model,lambda:None)
        with self.assertRaisesRegex(ValueError,"Invalid side connector"):
            constraints_from_rows([dict(virtual,route_method="SURFACE")],{1:0.})

    def inputs(self,x2=.82):
        return prepare([self.atx_group(1,.72),self.atx_group(2,x2)],self.model,self.limits,self.settings,lambda:None)

    def run_schedule(self,items,collision=lambda x,q:True,**kwargs):
        return schedule_atx(items,self.model,self.limits,self.initial,self.settings,collision,ik=exact_ik,**kwargs)

    def atx_group(self,gid,x,speed=200.,window=None):
        group=self.group(gid,x,.01*gid)
        job=group["validated_job"]
        duration=150./speed
        window=duration if window is None else window
        for row in job["source_records"]:
            row.update(_atx_target_speed_mm_s=speed,_atx_end_x_m=x+.03*window,
                       _atx_window_s=window,_atx_painting_time_s=duration)
        job["plan"]["at2_speed_range_mm_s"]=[speed,speed]
        job["plan"]["sections"][0]["painting_speed_mm_s"]=speed
        return group

    def test_baseline_first_provenance_survives_at4_and_preserves_clock(self):
        from core.trajectory_4 import at4_source_records
        group=self.atx_group(1,.72)
        job=group["validated_job"]
        for r in job["source_records"]:
            r.update(_atx_side_source_group=1,_atx_side_baseline_first=True,
                _atx_side_baseline_world_x_m=.8,_atx_side_corridor_mm=500.,
                _atx_side_area_start_x_m=.72,_atx_side_area_end_x_m=r["_atx_end_x_m"],
                _atx_calculated_speed=True)
        job["source_records"]=at4_source_records(job["source_records"])
        self.assertTrue(all(r["_atx_side_baseline_first"] for r in job["source_records"]))
        item=prepare([group],self.model,self.limits,self.settings,lambda:None)[0]
        self.assertAlmostEqual(item["ref"]["duration"],.75)
        bad=copy.deepcopy(group)
        bad["validated_job"]["plan"]["sections"][0]["poses"][3,0]+=.001
        with self.assertRaisesRegex(PlanRejected,"baseline-first TCP"):
            prepare([bad],self.model,self.limits,self.settings,lambda:None)
        bad=copy.deepcopy(group)
        for r in bad["validated_job"]["source_records"]:r["_atx_side_area_end_x_m"]+=.005
        with self.assertRaisesRegex(PlanRejected,"complete selected conveyor"):
            prepare([bad],self.model,self.limits,self.settings,lambda:None)

    def test_exterior_adaptive_profile_preserves_clock_and_rejects_other_modes(self):
        from Painting_Timing import (retime_exterior_window,validate_paint_geometry,validation_samples,
                                    paint_timing_summary,EXTERIOR_ADAPTIVE_PROFILE)
        from core.trajectory_4 import at4_source_records
        g=self.atx_group(1,.72,30.)
        job=g["validated_job"];section=job["plan"]["sections"][0]
        q=section["segments"][0]["positions"]
        q[10,6]=.05
        for r in job["source_records"]:
            r.update(_atx_curvature_surface=True,_atx_calculated_speed=True,surface_point_source="PICKED_SURFACE")
        job["source_records"]=at4_source_records(job["source_records"])
        def geometry(plan):
            validate_paint_geometry(plan,self.model,section["poses"],list(validation_samples(plan)))
        plan=retime_exterior_window(q,self.model,*self.limits[:2],paint_speed=.03,
                                   window=5.,geometry_check=geometry,maximum_speed=.3)
        section["timing"]=paint_timing_summary(plan)
        item=prepare([g],self.model,self.limits,self.settings,lambda:None)[0]
        self.assertEqual(item["ref"]["speed_profile"],EXTERIOR_ADAPTIVE_PROFILE)
        self.assertAlmostEqual(item["ref"]["duration"],5.)
        np.testing.assert_allclose(item["ref"]["_at4_ordered_source_times"],plan["side_source_times_s"])
        phases,_=self.run_schedule([item])
        paint=[p for _,p,i in phases if i][0]
        self.assertEqual(paint["speed_profile"],EXTERIOR_ADAPTIVE_PROFILE)
        self.assertAlmostEqual(paint["duration"],5.)
        self.assertLessEqual(paint["max_cruise_speed"],.3+1e-8)
        for field,value in (("_atx_curvature_surface",False),("_hole_route",True),
                            ("surface_point_source","INTERNAL_BORE_SURFACE"),("_atx_side_source_group",1)):
            bad=copy.deepcopy(g)
            for r in bad["validated_job"]["source_records"]:r[field]=value
            with self.assertRaises(PlanRejected):
                prepare([bad],self.model,self.limits,self.settings,lambda:None)
        bad=copy.deepcopy(g);bad["validated_job"]["plan"]["sections"][0]["timing"]["duration_s"]=4.
        with self.assertRaisesRegex(PlanRejected,"exterior clock"):
            prepare([bad],self.model,self.limits,self.settings,lambda:None)
        bad=copy.deepcopy(g);bad["validated_job"]["plan"]["sections"][0]["timing"]["side_speed_limit_mm_s"]=351.
        with self.assertRaisesRegex(PlanRejected,"exterior clock"):
            prepare([bad],self.model,self.limits,self.settings,lambda:None)

    def test_at4_simulation_acceleration_25_preserves_live_limits(self):
        from unittest.mock import patch
        from AT4_Simulation import simulation_limits
        live=np.full(7,10.); velocity=np.arange(1.,8.); jerk=np.full(7,40.)
        with patch("AT4_Simulation.resolve_joint_limits",
                   return_value=(velocity,live,jerk,[])) as resolve:
            for mode in ("hardware_free","fake_hardware"):
                limits,original=simulation_limits(self.model,[],None,mode)
                np.testing.assert_array_equal(limits[0],velocity)
                np.testing.assert_array_equal(limits[1],np.full(7,25.))
                np.testing.assert_array_equal(limits[2],jerk)
                np.testing.assert_array_equal(original,np.full(7,10.))
                self.assertFalse(np.shares_memory(limits[1],live))
            with self.assertRaisesRegex(PlanRejected,"verified offline runtime"):
                simulation_limits(self.model,[],None,"real")
            self.assertEqual(resolve.call_count,2)

    def test_atx_fixed_start_speed_time_and_moving_compensation(self):
        settings=dict(self.settings,paint_speed=.3,current_x=.9)
        groups=[self.atx_group(1,.72),self.atx_group(2,.82,175.)]
        items=prepare(groups,self.model,self.limits,settings,lambda:None)
        checked=[]
        phases,chosen=schedule_atx(items,self.model,self.limits,self.initial,settings,
            lambda x,q:checked.append(x) or True,ik=exact_ik)
        painting=[(t,p,i) for t,p,i in phases if i]
        for (t,p,i),g in zip(painting,groups):
            x=g["selected_x_m"]
            self.assertAlmostEqual(chosen["current_x"]+.03*t,x)
            self.assertAlmostEqual(i["speed"],g["validated_job"]["source_records"][0]["_atx_target_speed_mm_s"]/1000)
            self.assertAlmostEqual(p["duration"],.15/i["speed"])
            self.assertAlmostEqual(p["spline"](p["duration"])[0],.15+.03*p["duration"])
            for sample in sample_times(p,.03):
                self.assertAlmostEqual(p["spline"](sample,1)[0]-.03,i["speed"],places=7)
        for (t,a,_),(u,b,_) in zip(phases,phases[1:]):
            self.assertAlmostEqual(t+a["duration"],u)
            for n in range(3):
                np.testing.assert_allclose(a["spline"](a["duration"],n),b["spline"](0.,n),atol=1e-8)
        self.assertTrue(checked)

    def test_at4_never_inserts_transfer_inside_group(self):
        g=self.atx_group(1,.72,window=4.)
        g["validated_job"]["plan"]["sections"]*=2
        with self.assertRaisesRegex(PlanRejected,"one continuous spray-on"):
            prepare([g],self.model,self.limits,self.settings,lambda:None)

    def test_atx_circle_511_8_mm_in_original_window(self):
        settings=dict(self.settings,x_min=.2,x_max=.7,current_x=.405)
        duration=.095/.03
        speed=.5118/duration
        g=self.atx_group(1,.405,speed*1000.)
        job=g["validated_job"]; section=job["plan"]["sections"][0]
        q=np.zeros((104,7)); angles=np.linspace(0,2*np.pi,len(q))
        q[:,0]=np.cos(angles); q[:,1]=np.sin(angles)
        q[:,:2]*=.5118/np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).sum()
        q[:,2]=.2
        poses=np.c_[q[:,:3],np.tile([0.,0.,0.,1.],(len(q),1))]
        source=[dict(nozzle_point_product=p[:3],quaternion_product_xyzw=p[3:],
            surface_point_product=p[:3]+[0,0,.05],_atx_target_speed_mm_s=speed*1000.,
            _atx_end_x_m=.5,_atx_window_s=duration,_atx_painting_time_s=duration) for p in poses]
        job["source_records"]=source
        section.update(poses=poses,source_rows=list(range(1,len(q)+1)),
                       segments=[dict(kind="paint",positions=q)])
        items=prepare([g],self.model,self.limits,settings,lambda:None)
        phases,chosen=schedule_atx(items,self.model,self.limits,self.initial,settings,
            lambda *_:True,ik=exact_ik)
        t,paint,item=next(phase for phase in phases if phase[2])
        self.assertAlmostEqual(chosen["current_x"]+.03*t,.405)
        self.assertAlmostEqual(chosen["current_x"]+.03*(t+paint["duration"]),.5)
        self.assertAlmostEqual(paint["duration"],duration)
        self.assertAlmostEqual(item["speed"],speed)
        np.testing.assert_allclose(paint["spline"](duration)[:3],q[-1,:3]+[.095,0,0],atol=1e-8)

    def test_atx_reference_failure_recovers_in_moving_frame(self):
        settings=dict(self.settings,paint_speed=.3,current_x=.9)
        g=self.atx_group(1,.72)
        q=g["validated_job"]["plan"]["sections"][0]["segments"][0]["positions"]
        # A redundant joint can make the stationary ref timing invalid;
        # direct moving IK may choose a smoother redundant configuration.
        q[:,6]=.1*np.sin(np.arange(len(q))*np.pi/2.)
        logs=[]
        items=prepare([g],self.model,self.limits,settings,lambda:None,logs.append)
        self.assertTrue(items[0]["ref"]["_at4_pose_proposal"])
        self.assertTrue(any("conveyor compensation only" in line for line in logs))
        phases,chosen=schedule_atx(items,self.model,self.limits,self.initial,settings,
            lambda x,q:True,ik=exact_ik,log=logs.append)
        self.assertTrue(any("[AT4 SMOOTH]" in line or "[AT4 CONSTRAINED]" in line for line in logs))
        start,p,item=next(phase for phase in phases if phase[2])
        self.assertAlmostEqual(chosen["current_x"]+.03*start,.72)
        self.assertAlmostEqual(p["duration"],.75)
        # Constrained recovery already permits a 2 micrometre endpoint residual.
        # Keep the regression stricter than the unchanged production certificate.
        self.assertAlmostEqual(p["spline"](.75)[0],.15+.03*.75,delta=2.1e-6)
        # Proposals may never pass on IK alone.
        with self.assertRaisesRegex(PlanRejected,"Moving scene rejected"):
            schedule_atx(items,self.model,self.limits,self.initial,settings,
                lambda x,q:x<.72,ik=exact_ik)

    def test_clustered_waypoints_and_redundant_branch_jump_at_300(self):
        g=self.atx_group(1,.72,300.)
        job=g["validated_job"]; section=job["plan"]["sections"][0]
        q=np.zeros((21,7)); q[:,0]=np.linspace(0.,.15,21)
        # Two almost coincident CAD targets, but discontinuous redundant IK.
        q[11,0]=q[10,0]+1e-6
        q[:,1]=.01; q[:,2]=.2
        q[11,6]=.6
        poses=np.c_[q[:,:3],np.tile([0.,0.,0.,1.],(len(q),1))]
        for row,pose in zip(job["source_records"],poses):
            row.update(nozzle_point_product=pose[:3],surface_point_product=pose[:3]+[0,0,.05])
        section.update(poses=poses,segments=[dict(kind="paint",positions=q)])
        items=prepare([g],self.model,self.limits,self.settings,lambda:None)
        logs=[]
        def unstable_ik(model,p,r,seed):
            solved=exact_ik(model,p,r,seed)
            # A discrete IK branch change at the clustered target, even
            # when all local seed variants are attempted.
            if abs(p[0]-q[11,0]*1.1)<1e-9: solved[6]=.6
            return solved
        phases,chosen=schedule_atx(items,self.model,self.limits,self.initial,self.settings,
            lambda x,q:True,ik=unstable_ik,log=logs.append)
        start,plan,item=next(phase for phase in phases if phase[2])
        self.assertEqual(item["speed"],.3)
        self.assertAlmostEqual(plan["duration"],.5)
        self.assertAlmostEqual(chosen["current_x"]+.03*start,.72)
        self.assertTrue(any("global fixed-time spline" in line for line in logs))
        from AT4_Planner import check_bounds
        check_bounds(plan["spline"],self.model,self.limits)
        self.assertAlmostEqual(plan["spline"](.5)[0],.165,places=5)

    def test_clustered_ordered_witnesses_do_not_skip_later_waypoint(self):
        from Painting_Timing import validate_paint_geometry
        from scipy.interpolate import BPoly,CubicSpline
        # Greedy closest match for source 2 consumes the only sample for
        # source 3, even though both have distinct valid time witnesses.
        ts=np.array([0.,.006,.0065,.0115])
        q=np.zeros((4,7)); q[:,0]=.1*ts-.00005
        poses=np.c_[np.zeros((4,3)),np.tile([0.,0.,0.,1.],(4,1))]
        poses[:,0]=.1*ts
        spline=BPoly.from_power_basis(CubicSpline(ts,q,axis=0))
        plan=dict(spline=spline,cruise_speed=.1,ramp=0.,duration=ts[-1])
        samples=list(zip(ts,q))
        with self.assertRaisesRegex(PlanRejected,"Missing ordered source waypoint"):
            validate_paint_geometry(plan,self.model,poses,samples)
        witness=[]
        validate_paint_geometry(plan,self.model,poses,samples,source_times=ts,
            sample_validator=lambda i,*_:witness.append(i))
        self.assertEqual(set(witness),{0,1,2})
        bad=poses.copy(); bad[2,1]=.01
        with self.assertRaises(PlanRejected):
            validate_paint_geometry(plan,self.model,bad,samples,source_times=ts)

    def test_constrained_spline_derivative_hulls_and_clock(self):
        from scipy.interpolate import BSpline
        from AT4_Constrained_Recovery import derivative_control_matrix, warp_clock
        knots=np.r_[[0.]*4,[.1,.35,.7],[1.]*4]
        c=np.random.default_rng(41).uniform(-.3,.3,(7,7))
        for d in (1,2,3):
            np.testing.assert_allclose(derivative_control_matrix(knots,3,d)@c,
                BSpline(knots,c,3).derivative(d).c[:len(c)-d],atol=1e-10)
        ts=np.r_[np.linspace(0,1,100),1.000001,2.]
        for fraction in (-.03,.03):
            warped=warp_clock(ts,fraction)
            self.assertEqual(warped[0],ts[0])
            self.assertEqual(warped[-1],ts[-1])
            self.assertTrue(np.all(np.diff(warped)>0))
            ratios=np.diff(warped)/np.diff(ts)
            self.assertGreaterEqual(ratios.min(),.97-1e-9)
            self.assertLessEqual(ratios.max(),1.03+1e-9)

    def test_constrained_optimizer_recovers_nonlinear_redundant_joint_peak(self):
        import time
        from scipy.spatial.transform import Rotation
        from AT4_Constrained_Recovery import constrained_spline_candidates
        from AT4_Planner import check_bounds, RelativeModel, RelativeSpline
        from Painting_Timing import validate_paint_geometry
        class RedundantRobot(LinearRobot):
            def fk(self,q):
                p=np.array(q[:3],float)
                p[0]+=.04*np.sin(q[3])
                jp=np.zeros((3,7)); jp[:3,:3]=np.eye(3)
                jp[0,3]=.04*np.cos(q[3])
                r=Rotation.from_rotvec([0.,0.,q[4]+q[5]]).as_matrix()
                return p,r,jp,np.zeros((3,7))
        robot=RedundantRobot()
        ts=np.linspace(0.,1.,81)
        targets=np.c_[.17*ts,np.full(len(ts),.01),np.full(len(ts),.2)]
        # Preserve selected poses, but deliberately begin with a bad
        # redundant branch and a 1-radian jump at the 79th source pose.
        seed=np.zeros((len(ts),7))
        seed[:,:3]=targets
        seed[78,3]=1.
        seed[78,0]-=.04*np.sin(1.)
        seed[78,4]=.8; seed[78,5]=-.8
        velocity=np.array([.03,0.,0.])
        moving=targets+ts[:,None]*velocity
        limits=(np.full(7,2.),np.full(7,25.),np.full(7,np.inf))
        candidates=constrained_spline_candidates(ts,list(zip(moving,[np.eye(3)]*len(ts))),
            seed,robot,limits,velocity,np.zeros(3),.17,lambda:None,lambda _:None,
            time.monotonic()+25.,source_times=ts,
            surface=(targets+[0,0,.05],np.full(len(ts),.05)))
        accepted=None
        poses=np.c_[targets,np.tile([0,0,0,1.],(len(ts),1))]
        def check(i,alpha,q,p,r):
            hit=(1-alpha)*targets[i]+alpha*targets[i+1]+[0,0,.05]
            if np.linalg.norm(p+.05*r[:,2]-hit)>.0001:
                raise PlanRejected("Aim violation")
        for curve in candidates:
            try:
                check_bounds(curve,robot,limits)
                plan=dict(spline=RelativeSpline(curve),cruise_speed=.17,ramp=0.,duration=1.)
                grid=np.unique(np.r_[ts,np.linspace(0,1,501)])
                validate_paint_geometry(plan,RelativeModel(robot,np.zeros(3),velocity),poses,
                    [(t,np.r_[curve(t),t]) for t in grid],
                    source_times=ts,sample_validator=lambda i,a,q,p,r:check(i,a,q[:-1],p,r))
                accepted=curve
                break
            except PlanRejected:
                continue
        self.assertIsNotNone(accepted)
        self.assertLessEqual(np.max(np.abs(accepted(np.linspace(0,1,501),2))),25.+1e-8)

    def test_full_orientation_batch_jacobian_matches_scalar_fk(self):
        from Compute_Backend import optimizer_fk_batch,ComputeBackend
        from Axial_IK import AxialIK
        axes=("0 0 1","0 1 0","1 0 0","0 1 0","0 0 1","1 0 0","0 1 0")
        names=[f"j{i}" for i in range(7)]
        xml="<robot name='test'>"+ "".join(
            f"<joint name='{name}' type='revolute'><parent link='l{i}'/><child link='l{i+1}'/>"
            f"<origin xyz='0.1 0.01 0.02'/><axis xyz='{axes[i]}'/>"
            "<limit lower='-3' upper='3'/></joint>" for i,name in enumerate(names))+"</robot>"
        model=AxialIK(xml,"l0","l7",names)
        rng=np.random.default_rng(7); q=rng.uniform(-1,1,(20,7))
        backend=ComputeBackend("cpu",log=lambda _:None)
        p,r,jp,jr=optimizer_fk_batch(model,q,backend,full_orientation=True)
        for i,point in enumerate(q):
            a,b,c,d=model.fk(point)
            np.testing.assert_allclose(p[i],a,atol=1e-12)
            np.testing.assert_allclose(r[i],b,atol=1e-12)
            np.testing.assert_allclose(jp[i],c,atol=1e-12)
            eps=1e-6
            fd=np.column_stack([((model.fk(point+eps*e)[1]-model.fk(point-eps*e)[1])/(2*eps)).ravel() for e in np.eye(7)])
            np.testing.assert_allclose(jr[i],fd,atol=1e-8)
        _,_,_,axis=optimizer_fk_batch(model,q,backend)
        np.testing.assert_allclose(axis,jr.reshape(-1,3,3,7)[:,:,2,:],atol=1e-12)

    def test_manual_hole_timing_audit_uses_final_nozzle_length(self):
        for speed,window in ((150.,1.),(30.,8.),(150.,2.)):
            group=self.atx_group(1,.72,speed,window)
            job=group["validated_job"]
            for row in job["source_records"]:
                row.update(_hole_route=True,surface_point_source="HOLE_INSERTION_PLANE",
                           face_index=-1,surface_point_product=row["nozzle_point_product"].copy())
            logs=[]
            item=prepare([group],self.model,self.limits,self.settings,lambda:None,logs.append)[0]
            self.assertAlmostEqual(item["ref"]["duration"],150./speed)
            self.assertAlmostEqual(item["speed"],speed/1000.)
            self.assertTrue(any("source length=150.000000 mm" in line and
                                f"saved={speed:.6f} mm/s" in line for line in logs))
            self.assertTrue(any("shortest nominal knot dt=" in line for line in logs))
            for row in job["source_records"]:
                row["_atx_painting_time_s"]*=.8
            with self.assertRaisesRegex(PlanRejected,"manual Hole ATX timing mismatch"):
                prepare([group],self.model,self.limits,self.settings,lambda:None)

    def test_atx_bad_duration_preserves_detailed_failure(self):
        g=self.atx_group(1,.72)
        for r in g["validated_job"]["source_records"]:
            r["_atx_painting_time_s"]=.3
        with self.assertRaisesRegex(PlanRejected,"requires .*mm/s"):
            prepare([g],self.model,self.limits,dict(self.settings,paint_speed=.3),lambda:None)

    def short_side_group(self, *, side=True, longer=False):
        from scipy.spatial.transform import Rotation
        g=self.atx_group(1,.72,150.)
        j=g["validated_job"]
        j["approved_tilt_deg"]=45.
        section=j["plan"]["sections"][0]
        section["method"]="SURFACE_ALTERNATIVE_DYNAMICS_COMPLETE"
        selected=np.asarray(section["poses"])
        # Same surface witnesses, variable initial spray axes; the selected
        # common-axis TCP path eliminates lateral orientation-induced travel.
        rotations=Rotation.from_euler("x",(30*np.sin(np.linspace(0,2*np.pi,len(selected))))[:,None],degrees=True)
        hits=selected[:,:3]+[0,0,.05]
        original=hits-.05*rotations.as_matrix()[:,:,2]
        if longer:
            original=selected[:,:3].copy()
            selected[:,0]*=1.1
        length=np.linalg.norm(np.diff(original,axis=0),axis=1).sum()
        duration=length/.15
        for i,row in enumerate(j["source_records"]):
            row.update(nozzle_point_product=original[i],surface_point_product=hits[i],
                       quaternion_product_xyzw=rotations.as_quat()[i] if not longer else [0,0,0,1],
                       surface_point_source="PICKED_SURFACE",
                       _atx_window_s=duration,_atx_painting_time_s=duration,
                       _atx_end_x_m=.72+.03*duration)
            if side:
                row.update(_atx_side_source_group=8,_atx_side_baseline_world_x_m=.8,
                           _atx_side_corridor_mm=120.,_atx_calculated_speed=True)
        return g

    def test_side_metadata_serialized_and_shortened_tcp_keeps_cruise_and_gap(self):
        from core.trajectory_4 import at4_source_records
        from AT4_Planner import schedule_paint_only
        g=self.short_side_group()
        raw=g["validated_job"]["source_records"]
        original_window=raw[0]["_atx_window_s"]
        g["validated_job"]["source_records"]=at4_source_records(raw)
        self.assertEqual(g["validated_job"]["source_records"][0]["_atx_side_source_group"],8)
        self.assertTrue(g["validated_job"]["source_records"][0]["_atx_calculated_speed"])
        next_x=.72+.03*original_window
        next_group=self.atx_group(2,next_x)
        items=prepare([g,next_group],self.model,self.limits,self.settings,lambda:None)
        self.assertAlmostEqual(items[0]["ref"]["duration"],1.)
        self.assertAlmostEqual(items[0]["speed"],.15)
        self.assertAlmostEqual(items[0]["reserved_end_x"],next_x)
        self.assertGreater(original_window,1.05)
        phases,_=schedule_paint_only(items,self.model,self.limits,self.settings,lambda *_:True,ik=exact_ik)
        self.assertEqual(len(phases),2)
        self.assertAlmostEqual(phases[1][0],original_window)
        self.assertGreater(phases[1][0]-phases[0][1]["duration"],.05)
        # The shorter path cannot allow another stroke to steal its reserved slot.
        items[1]["start_x"]=.72+.03*(1.+original_window)/2
        with self.assertRaisesRegex(PlanRejected,"overlapping"):
            schedule_paint_only(items,self.model,self.limits,self.settings,lambda *_:True,ik=exact_ik)

    def test_side_shortening_not_applied_to_other_methods_or_incomplete_provenance(self):
        g=self.short_side_group(side=False)
        with self.assertRaisesRegex(PlanRejected,"requires .*mm/s"):
            prepare([g],self.model,self.limits,self.settings,lambda:None)
        g=self.short_side_group()
        g["validated_job"]["source_records"][-1].pop("_atx_side_source_group")
        with self.assertRaisesRegex(PlanRejected,"mixed side surface group"):
            prepare([g],self.model,self.limits,self.settings,lambda:None)
        g=self.short_side_group()
        g["validated_job"]["plan"]["sections"][0]["method"]="CARTESIAN_COMPLETE"
        with self.assertRaisesRegex(PlanRejected,"requires .*mm/s"):
            prepare([g],self.model,self.limits,self.settings,lambda:None)

    def test_side_lengthening_cannot_overrun_fixed_window(self):
        with self.assertRaisesRegex(PlanRejected,"exceeds reserved"):
            prepare([self.short_side_group(longer=True)],self.model,self.limits,self.settings,lambda:None)

    def test_atx_stale_or_incomplete_timing_rejected(self):
        settings=dict(self.settings,paint_speed=.3)
        g=self.atx_group(1,.72)
        with self.assertRaises(PlanRejected):
            prepare([g],self.model,self.limits,dict(settings,conveyor=.04),lambda:None)
        g["validated_job"]["source_records"][0].pop("_atx_window_s")
        with self.assertRaisesRegex(PlanRejected,"metadata incomplete"):
            prepare([g],self.model,self.limits,settings,lambda:None)

    def test_atx_conflicting_windows_do_not_shift_or_drop(self):
        settings=dict(self.settings,paint_speed=.3)
        items=prepare([self.atx_group(1,.72),self.atx_group(2,.725)],self.model,self.limits,settings,lambda:None)
        with self.assertRaises(PlanRejected):
            schedule_atx(items,self.model,self.limits,self.initial,settings,lambda x,q:True,ik=exact_ik)

    def test_only_atx_timing_and_exact_at2_speed(self):
        legacy=self.group(1,.72,0.)
        with self.assertRaisesRegex(PlanRejected,"requires an ATX ranked group"):
            prepare([legacy],self.model,self.limits,self.settings,lambda:None)
        g=self.atx_group(1,.72)
        g["validated_job"]["plan"]["at2_speed_range_mm_s"]=[50.,300.]
        with self.assertRaisesRegex(PlanRejected,"exact ATX speed"):
            prepare([g],self.model,self.limits,self.settings,lambda:None)
        g=self.atx_group(1,.72)
        with self.assertRaisesRegex(PlanRejected,"speed policy changed"):
            prepare([g],self.model,self.limits,dict(self.settings,paint_speed=.15),lambda:None)

    def test_at4_accepts_only_explicit_certified_adaptive_cruise(self):
        group=self.atx_group(1,.72,75.,window=3.)
        job=group["validated_job"]
        job["plan"]["at2_speed_range_mm_s"]=[50.,150.]
        job["plan"]["atx_certified_speed_mm_s"]=75.
        for row in job["source_records"]:
            row.update(_hole_route=True,surface_point_source="HOLE_INSERTION_PLANE",
                       face_index=-1,surface_point_product=row["nozzle_point_product"].copy())
        item=prepare([group],self.model,self.limits,self.settings,lambda:None)[0]
        self.assertAlmostEqual(item["ref"]["duration"],2.)
        self.assertAlmostEqual(item["speed"],.075)
        job["plan"]["sections"][0]["painting_speed_mm_s"]=90.
        with self.assertRaisesRegex(PlanRejected,"exact ATX speed"):
            prepare([group],self.model,self.limits,self.settings,lambda:None)
        job["plan"]["sections"][0]["painting_speed_mm_s"]=75.
        job["plan"]["atx_certified_speed_mm_s"]=90.
        with self.assertRaisesRegex(PlanRejected,"exact ATX speed"):
            prepare([group],self.model,self.limits,self.settings,lambda:None)

    def test_two_groups_motion_and_transfers(self):
        checks=[]
        result,chosen=self.run_schedule(self.inputs(),lambda x,q:checks.append((x,q.copy())) or True)
        self.assertEqual([item["group"] for _,_,item in result if item],[1,2])
        for (t,a,_),(u,b,_) in zip(result,result[1:]):
            self.assertAlmostEqual(t+a["duration"],u)
            for derivative in range(3):
                np.testing.assert_allclose(a["spline"](a["duration"],derivative),b["spline"](0.,derivative),atol=1e-8)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"at4.csv"
            export_csv(path,result,self.model,chosen)
            with path.open() as f: rows=list(csv.DictReader(f))
            t=np.array([float(r["at4_time_s"]) for r in rows])
            self.assertTrue(np.all(np.diff(t)>0))
            np.testing.assert_allclose([float(r["product_world_x_m"]) for r in rows],chosen["current_x"]+.03*t,atol=1e-8)
            self.assertEqual({r["spray_on"] for r in rows},{"0","1"})
            self.assertNotIn("x",rows[0]) # rejects legacy Cartesian execution
            self.assertGreater(len(checks),len(rows))
            Path(str(path)+".plan.json").touch()
            with self.assertRaises(ValueError): export_csv(path,result,self.model,chosen)

    def test_nontrivial_robot_base_axis(self):
        settings=dict(self.settings,axis=[0.,1.,0.])
        items=prepare([self.atx_group(1,.72)],self.model,self.limits,settings,lambda:None)
        phases,chosen=schedule_atx(items,self.model,self.limits,self.initial,settings,
            lambda x,q:True,ik=exact_ik)
        start,plan,item=next(phase for phase in phases if phase[2])
        self.assertAlmostEqual(chosen["current_x"]+.03*start,.72)
        np.testing.assert_allclose(plan["spline"](.75)[:3],[.15,.01+.03*.75,.2],atol=1e-8)

    def test_continuation_retries_at2_seed_without_relaxing_ik(self):
        stationary=np.zeros(7); predicted=np.ones(7)*.1
        calls=[]
        def solve(model,p,r,seed):
            calls.append(seed.copy())
            if np.allclose(seed,predicted): raise PlanRejected("seed failed")
            return exact_ik(model,p,r,seed)
        q=_continuation_ik(self.model,np.array([.2,.1,.3]),np.eye(3),
            stationary,predicted,None,lambda:None,solve,lambda _:None)
        self.assertEqual(len(calls),2)
        np.testing.assert_allclose(q[:3],[.2,.1,.3])
        with self.assertRaises(PlanRejected):
            _continuation_ik(self.model,np.zeros(3),np.eye(3),stationary,predicted,
                None,lambda:None,lambda *_: (_ for _ in ()).throw(PlanRejected("no pose")),
                lambda _:None)

    def test_continuation_prefers_velocity_feasible_branch(self):
        previous=np.zeros(7)
        predicted=np.ones(7)*.2
        def solve(model,p,r,seed):
            return exact_ik(model,p,r,seed)
        q=_continuation_ik(self.model,np.array([.01,0,0]),np.eye(3),
            previous,predicted,previous,lambda:None,solve,lambda _:None,
            step_budget=np.full(7,.02))
        np.testing.assert_allclose(q,[.01,0,0,0,0,0,0])

    def test_initial_collision_blocks_before_ik(self):
        ik=Mock(side_effect=AssertionError("IK must not start"))
        with self.assertRaisesRegex(PlanRejected,"initial state collision"):
            schedule_atx(self.inputs(),self.model,self.limits,self.initial,self.settings,
                lambda *_:False,ik=ik)
        ik.assert_not_called()

    def test_zero_conveyor_rejected(self):
        with self.assertRaisesRegex(PlanRejected,"positive conveyor"):
            prepare([self.atx_group(1,.72)],self.model,self.limits,
                dict(self.settings,conveyor=0.),lambda:None)

    def test_collision_rejects_entire_schedule(self):
        with self.assertRaisesRegex(PlanRejected,"Moving scene rejected"):
            self.run_schedule(self.inputs(),lambda x,q:x<.72)

    def test_missing_rows_and_repeats_rejected(self):
        g=self.atx_group(1,.72)
        g["validated_job"]["source_records"][0]["_repeat_count"]=2
        with self.assertRaisesRegex(PlanRejected,"repeated"):
            prepare([g],self.model,self.limits,self.settings,lambda:None)
        g=self.atx_group(1,.72)
        g["validated_job"]["plan"]["sections"][0]["source_rows"][1]=1
        with self.assertRaisesRegex(PlanRejected,"every original source waypoint"):
            prepare([g],self.model,self.limits,self.settings,lambda:None)

    def test_cancelled(self):
        def stop(): raise Cancelled("stop")
        with self.assertRaises(Cancelled):
            self.run_schedule(self.inputs(),stop=stop)

    def test_joint_bounds_on_transfer(self):
        with self.assertRaises(PlanRejected):
            transfer(self.model,self.limits,np.zeros(7),np.zeros(7),np.zeros(7),
                     np.ones(7)*4,np.zeros(7),np.zeros(7),10.)

    def test_default_full_pose_ik_and_bore_fixed_speed(self):
        q=full_pose_ik(self.model,np.array([.2,.1,.3]),np.eye(3),self.initial)
        np.testing.assert_allclose(q[:3],[.2,.1,.3],atol=1e-5)
        group=self.atx_group(1,.72,150.)
        group["validated_job"]["plan"]["sections"][0]["internal_bore"]=True
        for row in group["validated_job"]["source_records"]:
            row["surface_point_source"]="INTERNAL_BORE_SURFACE"
        item=prepare([group],self.model,self.limits,self.settings,lambda:None)[0]
        self.assertAlmostEqual(item["speed"],.15)
        self.assertAlmostEqual(item["ref"]["maximum_speed"],.1575)

    def test_surface_hit_and_standoff_rejection(self):
        group=self.atx_group(1,.72,150.)
        group["validated_job"]["source_records"][4]["surface_point_product"]-=np.array([0,0,.01])
        with self.assertRaisesRegex(PlanRejected,"surface witness"):
            prepare([group],self.model,self.limits,self.settings,lambda:None)

    def test_transfer_isolates_nonzero_boundary_derivatives(self):
        from AT4_Planner import check_bounds
        q0=np.zeros(7); q1=np.zeros(7); q1[6]=2.6
        v0=np.zeros(7); v1=np.zeros(7); a0=np.zeros(7); a1=np.zeros(7)
        a1[6]=5.
        plan=transfer(self.model,self.limits,q0,v0,a0,q1,v1,a1,4.)
        self.assertGreater(len(plan["times"]),2)
        self.assertEqual(plan["duration"],4.)
        for order,initial,final in zip(range(3),(q0,v0,a0),(q1,v1,a1)):
            np.testing.assert_allclose(plan["spline"](0.,order),initial,atol=1e-10)
            np.testing.assert_allclose(plan["spline"](4.,order),final,atol=1e-10)
        check_bounds(plan["spline"],self.model,self.limits)

    def test_axial_recovery_reference_preserves_tcp_positions_and_axes(self):
        from AT4_Planner import axial_recovery_reference
        from scipy.spatial.transform import Rotation
        class RollRobot(LinearRobot):
            def fk(self,q):
                p,_,jp,ja=super().fk(q)
                return p,Rotation.from_euler("z",q[6]).as_matrix(),jp,ja
        times=np.array([0.,.5,1.])
        poses=np.c_[np.array([[0.,0.,.2],[.05,0.,.2],[.1,0.,.2]]),
                    np.tile([0.,0.,0.,1.],(3,1))]
        q=np.zeros((3,7)); q[:,:3]=poses[:,:3]; q[:,6]=[.1,.2,.3]
        revised,maximum=axial_recovery_reference(poses,times,lambda t:q,RollRobot())
        np.testing.assert_array_equal(revised[:,:3],poses[:,:3])
        np.testing.assert_allclose(Rotation.from_quat(revised[:,3:]).as_matrix()[:,:,2],
                                   np.tile([0.,0.,1.],(3,1)),atol=1e-12)
        np.testing.assert_allclose(Rotation.from_quat(revised[:,3:]).as_rotvec()[:,2],q[:,6])
        self.assertAlmostEqual(maximum,np.degrees(.3))
        np.testing.assert_array_equal(poses[:,3:],np.tile([0.,0.,0.,1.],(3,1)))

    def test_manual_hole_uses_alternate_axial_branch_and_live_collision_gate(self):
        from scipy.spatial.transform import Rotation
        from AT4_Planner import schedule_paint_only
        class RollRobot(LinearRobot):
            def fk(self,q):
                p,_,jp,ja=super().fk(q)
                return p,Rotation.from_rotvec([0.,0.,q[6]]).as_matrix(),jp,ja
            def seeds(self,current,count):
                for roll in (.8,-.9):
                    yield np.r_[current[:6],roll]
            def solve(self,p,r,seed):
                if abs(seed[6])<.5:
                    return None
                q=seed.copy(); q[:3]=p
                return q,np.degrees(q[6]),0.,0.
        model=RollRobot()
        g=self.atx_group(1,.72,60.,window=2.5)
        for row in g["validated_job"]["source_records"]:
            row.update(_hole_route=True,surface_point_source="HOLE_INSERTION_PLANE",
                       face_index=-1,surface_point_product=row["nozzle_point_product"].copy())
        items=prepare([g],model,self.limits,self.settings,lambda:None)
        self.assertTrue(items[0]["check"].at4_manual_hole)
        self.assertTrue(items[0]["check"].at4_allow_axial_roll)
        collisions=[]
        def collision(x,q):
            collisions.append((x,q[6]))
            return q[6]<0. # first branch rejected; second must be tried
        phases,settings=schedule_paint_only(items,model,self.limits,self.settings,collision)
        start,plan,item=phases[0]
        self.assertAlmostEqual(plan["duration"],2.5)
        self.assertAlmostEqual(plan["cruise_speed"],.06)
        self.assertAlmostEqual(settings["current_x"]+start*.03,.72)
        self.assertAlmostEqual(settings["current_x"]+(start+plan["duration"])*.03,.795)
        self.assertTrue(any(roll>0 for _,roll in collisions))
        self.assertTrue(any(roll<0 for _,roll in collisions))
        np.testing.assert_allclose(plan["_at4_revised_poses"][:,:3],item["poses"][:,:3])
        np.testing.assert_allclose(Rotation.from_quat(plan["_at4_revised_poses"][:,3:]).as_matrix()[:,:,2],
                                   Rotation.from_quat(item["poses"][:,3:]).as_matrix()[:,:,2],atol=1e-12)
        self.assertTrue(np.all(plan["spline"](plan["times"])[:,6]<0))

    def test_hole_guide_retry_uses_second_resolution(self):
        from unittest.mock import patch
        from scipy.spatial.transform import Rotation
        from AT4_Planner import schedule_paint_only, hole_arc_guide
        class RollRobot(LinearRobot):
            def fk(self,q):
                p,_,jp,ja=super().fk(q)
                return p,Rotation.from_rotvec([0.,0.,q[6]]).as_matrix(),jp,ja
            def seeds(self,current,count):
                yield np.r_[current[:6],.8]
            def solve(self,p,r,seed):
                if abs(seed[6])<.5:
                    return None
                q=seed.copy(); q[:3]=p
                return q,np.degrees(q[6]),0.,0.
        g=self.atx_group(1,.72,60.,window=2.5)
        for row in g["validated_job"]["source_records"]:
            row.update(_hole_route=True,surface_point_source="HOLE_INSERTION_PLANE",
                       face_index=-1,surface_point_product=row["nozzle_point_product"].copy())
        model=RollRobot()
        items=prepare([g],model,self.limits,self.settings,lambda:None)
        visited=[]
        def guide(*args,**kwargs):
            visited.append(kwargs["sample_step"])
            return hole_arc_guide(*args,**kwargs)
        def moving_seeds(model,targets,stationary,ts,limits,stop,log,reverse,**kwargs):
            # Force no available solution on the first grid only.
            if visited[-1]==.0175:
                return
            q=stationary.copy()
            q[:,:3]=[p for p,r in targets]
            q[:,6]=.8
            yield q
        with patch("AT4_Planner.hole_arc_guide",side_effect=guide), \
             patch("AT4_Planner.moving_axial_seeds",side_effect=moving_seeds):
            phases,_=schedule_paint_only(items,model,self.limits,self.settings,lambda *_:True)
        self.assertEqual(visited,[.0175,.025])
        self.assertAlmostEqual(phases[0][1]["duration"],2.5)
        self.assertAlmostEqual(phases[0][1]["cruise_speed"],.06)

    def test_sparse_trust_step_handles_rank_deficient_constraints(self):
        import time
        from scipy.sparse import csr_matrix
        from AT4_Constrained_Recovery import _linear_step
        # Duplicate and dependent rows: no invertible simplex basis required.
        J=csr_matrix([[1.,1.],[1.,1.],[2.,2.],[0.,0.]])
        r=np.array([2.,2.,4.,0.])
        coeff=np.zeros((1,2))
        step=_linear_step(r,J,coeff,np.full(2,-1.),np.full(2,1.),.9,time.monotonic()+5.)
        self.assertIsNotNone(step)
        self.assertTrue(np.isfinite(step).all())
        self.assertLessEqual(float(np.max(np.abs(step))),.9)
        self.assertLess(float(np.max(np.abs(r+J@step.ravel()))),1.01)
        self.assertIsNone(_linear_step(r,J,coeff,np.full(2,-1.),np.full(2,1.),.9,time.monotonic()-1.))

    def test_hole_differential_spline_is_c2_and_preserves_guide_velocity(self):
        from AT4_Planner import differential_hole_spline
        model=self.model
        t=np.linspace(0.,1.,9)
        q=np.zeros((len(t),7)); q[:,0]=.15*t+.005*np.sin(np.pi*t)
        guide=[(model.fk(row)[0],np.eye(3),np.array([.12,0.,0.]),np.zeros(3)) for row in q]
        spline=differential_hole_spline(t,q,guide,model,np.array([.03,0.,0.]),lambda:None)
        np.testing.assert_allclose(spline(t),q,atol=1e-12)
        np.testing.assert_allclose(spline(t,1)[:,0],.15,atol=1e-12)
        for u in t[1:-1]:
            for d in range(3):
                np.testing.assert_allclose(spline(u-1e-9,d),spline(u+1e-9,d),atol=1e-6)

    def test_axial_recovery_disabled_for_internal_bore(self):
        group=self.atx_group(1,.72,150.)
        job=group["validated_job"]
        item=prepare([group],self.model,self.limits,self.settings,lambda:None)[0]
        self.assertTrue(item["check"].at4_allow_axial_roll)
        job["plan"]["sections"][0]["internal_bore"]=True
        item=prepare([group],self.model,self.limits,self.settings,lambda:None)[0]
        self.assertFalse(item["check"].at4_allow_axial_roll)

    def test_unreachable_window(self):
        self.settings["x_max"]=.60
        with self.assertRaises(PlanRejected): self.inputs()

if __name__=="__main__": unittest.main()



class StrictSideCorridorTests(unittest.TestCase):
    def test_projected_corridor_rejects_outside_and_missing_side_metadata(self):
        from AT4_Planner import side_corridor,check_side_corridor,PlanRejected
        transform=np.eye(4);transform[:3,3]=[.3,.1,0.]
        axis=np.array([1.,0.,0.])
        rows=[dict(_atx_side_source_group=1,_atx_side_baseline_world_x_m=.8,_atx_side_corridor_mm=20.)]*2
        corridor=side_corridor(rows,transform,.7,axis)
        check_side_corridor([.4,0.,0.],axis,corridor)
        with self.assertRaises(PlanRejected):check_side_corridor([.421,0.,0.],axis,corridor)
        with self.assertRaises(PlanRejected):side_corridor([dict(_atx_side_source_group=1)],transform,.7,axis)
        self.assertIsNone(side_corridor([{}],transform,.7,axis))
