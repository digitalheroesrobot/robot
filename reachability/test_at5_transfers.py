"""Offline AT5 regressions, no ROS, files are synthetic."""
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly, CubicSpline

from AT5_Planner import build_schedule, export_schedule, connection_state, plan_gap, waypoint_proposal, _plan, reconstruct, simulation_transfer_limits
from AT4_Planner import transfer, check_bounds
from AT5_Transfer_Optimization import optimize_guide, boundary_check
from AT5_Boundary_Recovery import boundary_candidates, needs_recovery
from AT5_Paint_Spline import PaintHermite
from Painting_Timing import PlanRejected
from core.trajectory_4 import AT4_WAYPOINT_COLUMNS
from core.trajectory_5 import AT5_COLUMNS, load_at5_groups, build_at5_payload, save_at5_exports


class Model:
    lower=np.full(7,-3.);upper=np.full(7,3.)
    names=[f"openarmx_left_joint{i}" for i in range(1,8)]
    def fk(self,q):
        return np.asarray(q[:3]),np.eye(3),np.eye(3,7),np.zeros((3,7))


def group(gid,ts,xs,points):
    q=np.zeros((len(ts),7));q[:,:3]=points
    return dict(group_id=str(gid),velocity="0.06",joints=q.tolist(),time_s=list(ts),
                world_x_m=list(xs),poses=np.c_[q[:,:3],np.tile([0,0,0,1],(len(q),1))].tolist())


class AT5Tests(unittest.TestCase):
    def setUp(self):
        self.m=Model()
        self.limits=(np.full(7,3.),np.full(7,15.),np.full(7,np.inf))
        self.s=dict(conveyor=.03,x_min=0.,x_max=2.)
        self.groups=[group(1,[0.,.5,1.],[.4,.415,.43],[[-.1,0,0],[-.05,0,0],[0,0,0]]),
                     group(2,[5.,5.5,6.],[.55,.565,.58],[[1,0,0],[1.05,0,0],[1.1,0,0]])]

    def test_moving_collision_direct_rejected_detour_validated_export_preserves_paint(self):
        checked=[];proposals=[];logs=[]
        def collision(x,q):
            checked.append((x,q.copy()))
            return not (.35<q[0]<.65 and q[1]<.30 and .44<x<.54)
        def propose(a,b,x):
            proposals.append(x)
            mid=np.zeros((2,7));mid[:,:2]=[[.15,.65],[.85,.65]]
            return np.vstack((a,mid,b))
        phases=build_schedule(self.groups,self.s,self.m,self.limits,collision,propose=propose,log=logs.append)
        self.assertTrue(proposals)
        self.assertTrue(any("rejected Direct" in m for m in logs))
        self.assertEqual(len(phases),3)
        a,bridge,b=[p["plan"] for p in phases]
        for j in range(3):
            np.testing.assert_allclose(connection_state(a,True)[j],connection_state(bridge,False)[j],atol=1e-7)
            np.testing.assert_allclose(connection_state(bridge,True)[j],connection_state(b,False)[j],atol=1e-7)
        for t in phases[1]["samples"]:
            q=bridge["spline"](t)
            self.assertTrue(not (.35<q[0]<.65 and q[1]<.30 and .44<.4+.03*(1+t)<.54))
        result=export_schedule(phases,self.m,self.s,"robot1")
        payload=build_at5_payload(result,"robot1",self.groups)
        reader=csv.DictReader(io.StringIO(payload["csv"].decode()))
        rows=list(reader)
        self.assertEqual(tuple(reader.fieldnames),AT4_WAYPOINT_COLUMNS+("spray_on",))
        self.assertEqual(tuple(reader.fieldnames),AT5_COLUMNS)
        self.assertEqual(payload["transfers"],1)
        self.assertEqual(result[0]["spray_on"],[1,1,0])
        self.assertTrue(all(int(r["spray_on"])==0 for r in rows if r["group_id"]=="T1"))
        self.assertEqual([int(r["spray_on"]) for r in rows if r["group_id"]=="1"],[1,1,0])
        self.assertEqual([int(r["spray_on"]) for r in rows if r["group_id"]=="2"],[1,1,0])
        self.assertEqual(float(rows[-1]["t"]),6.)
        self.assertEqual(float(rows[-1]["world_x_m"]),.58)
        self.assertFalse(result[1]["executable"])
        self.assertEqual(result[1]["start_s"],1.);self.assertEqual(result[1]["end_s"],5.)
        # Verify the published q/v/a spline exactly reproduces the checked
        # bridge, including its two adjacent painting boundary samples.
        z=result[1];start=result[0];end=result[2]
        path=np.vstack([start["poses"][-1][:3],np.asarray(z["poses"])[:,:3],end["poses"][0][:3]])
        distance=np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
        self.assertGreater(distance,np.linalg.norm(path[-1]-path[0])) # detour, not chord
        self.assertAlmostEqual(float(z["velocity"]),distance/4.)
        self.assertEqual(start["velocity"],self.groups[0]["velocity"])
        self.assertEqual(end["velocity"],self.groups[1]["velocity"])
        self.assertEqual(json.loads(payload["joints"])[1]["velocity"],z["velocity"])
        wrong=json.loads(payload["joints"]);wrong[1]["velocity"]="0"
        with self.assertRaisesRegex(ValueError,"transfer velocity does not match"):
            build_at5_payload(wrong,"robot1",self.groups)
        ts=np.r_[start["time_s"][-1],z["time_s"],end["time_s"][0]]
        vals=[]
        for key in ("joints","joint_velocity_rad_s","joint_acceleration_rad_s2"):
            vals.append(np.vstack([start[key][-1],z[key],end[key][0]]))
        rebuilt=BPoly.from_derivatives(ts,np.stack(vals,axis=1))
        t=np.linspace(1,5,123)
        np.testing.assert_allclose(rebuilt(t),bridge["spline"](t-1),atol=1e-9)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"at5.csv";csv_path,joint=save_at5_exports(path,payload)
            self.assertTrue(csv_path.is_file() and joint.is_file())
            self.assertFalse(Path(str(path)+".plan.json").exists())
            with self.assertRaises(ValueError):save_at5_exports(path,payload)

    def test_stationary_tcp_transfer_zero_is_valid_for_all_robots(self):
        groups=[group(1,[0.,.5,1.],[.4,.415,.43],[[0,0,0]]*3),
                group(2,[5.,5.5,6.],[.55,.565,.58],[[0,0,0]]*3)]
        phases=build_schedule(groups,self.s,self.m,self.limits,lambda *_:True)
        for robot in ("robot1","robot2","robot3"):
            with self.subTest(robot=robot):
                self.m.names=[f"openarmx_{robot}_left_joint{i}" if robot!="robot1" else f"openarmx_left_joint{i}" for i in range(1,8)]
                result=export_schedule(phases,self.m,self.s,robot)
                payload=build_at5_payload(result,robot,groups)
                self.assertEqual(float(result[1]["velocity"]),0.)
                self.assertTrue(all(row==[0.]*7 for row in result[1]["joint_velocity_rad_s"]))
                self.assertEqual(tuple(next(csv.reader(io.StringIO(payload["csv"].decode())))),AT5_COLUMNS)
                self.assertEqual(result[1]["validation_scope"],"PAINT_AND_TRANSFER_SIMULATION")
                self.assertTrue(result[1]["execution_preflight_required"])

    def test_fixed_3333_second_detour_with_near_duplicate_points(self):
        # Reproduce the class of failure caused by badly clustered MoveIt
        # waypoints; not a replay of the user's unavailable actual CAD.
        a=np.zeros((3,7));b=a.copy();b[0,0]=1.5
        a[1,0]=b[1,0]=.1;a[2,0]=4.;b[2,0]=-3.
        nodes=np.zeros((7,7))
        nodes[:,:2]=[[0,0],[.000001,.000005],[.1,.5],[.100001,.500005],
                      [1.,.6],[1.49,.00001],[1.5,0]]
        limits=(np.full(7,3.),np.full(7,10.),np.full(7,np.inf))
        gap=10/3
        for power in (1.,.5):
            with self.assertRaisesRegex(PlanRejected,"Acceleration limit exceeded"):
                waypoint_proposal(nodes.copy(),a,b,gap,self.m,limits,power)
        spline=optimize_guide(nodes,a,b,gap,self.m,limits,lambda:None,count=7,tube=.1)
        check_bounds(spline,self.m,limits)
        self.assertEqual(spline.x[-1],gap)
        for order in range(3):
            np.testing.assert_allclose(spline(0.,order),a[order],atol=1e-8)
            np.testing.assert_allclose(spline(gap,order),b[order],atol=1e-8)
        self.assertLessEqual(np.max(np.abs(spline(np.linspace(0,gap,1000),2))),10.)

    def test_constrained_recovery_after_original_direct_and_ramps_fail(self):
        a=np.zeros((3,7));b=a.copy()
        a[:,0]=[.57156938,.72183712,-9.24021769]
        b[:,0]=[-2.89923223,1.22024737,3.06783448]
        gap=10/3
        limits=(np.full(7,3.),np.full(7,10.),np.full(7,np.inf))
        with self.assertRaises(PlanRejected):transfer(self.m,limits,*a,*b,gap)
        previous=_plan(BPoly.from_derivatives([0.,1.],[a,a]),True)
        following=_plan(BPoly.from_derivatives([0.,1.],[b,b]),True)
        checked=[];logs=[]
        plan,samples=plan_gap(previous,following,1.,gap,.4,.03,self.m,limits,
            lambda x,q:checked.append(x) or True,lambda:None,lambda _:None,logs.append,None)
        self.assertTrue(any("Optimized direct transfer" in line and "passed" in line for line in logs))
        self.assertEqual(plan["duration"],gap)
        check_bounds(plan["spline"],self.m,limits)
        np.testing.assert_allclose(sorted(checked),.4+.03*(1+samples),atol=1e-10)
        for actual,expected in ((connection_state(plan,False),a),(connection_state(plan,True),b)):
            np.testing.assert_allclose(actual,expected,atol=1e-7)

    def test_impossible_boundary_acceleration_rejected_before_collision_search(self):
        a=np.zeros((3,7));b=a.copy();a[2,3]=10.001
        limits=(np.full(7,3.),np.full(7,10.),np.full(7,np.inf))
        with self.assertRaisesRegex(PlanRejected,"previous painting end: joint 4 acceleration"):
            boundary_check(a,b,10/3,self.m,limits)

    def test_optimized_transfer_respects_enabled_jerk(self):
        a=np.zeros((3,7));b=a.copy();b[0,:2]=[1.,.5]
        limits=(np.full(7,3.),np.full(7,10.),np.full(7,5.))
        spline=optimize_guide([a[0],b[0]],a,b,10/3,self.m,limits,lambda:None)
        check_bounds(spline,self.m,limits)
        self.assertLessEqual(np.max(np.abs(spline(np.linspace(0,10/3,1000),3))),5.+1e-9)

    def _boundary_groups(self, acceleration=19.61485):
        # Dense synthetic legacy AT4 positions with the same reported
        # endpoint excess (live acceleration cap 10 rad/s²).
        t=np.linspace(0,.1,11);q=np.zeros((len(t),3))
        q[:,0]=.5*acceleration*t*t
        t2=.1+10/3+np.array([0.,.1,.2]);q2=np.zeros((len(t2),3))
        q2[:,0]=.9+.1*(t2-t2[0])
        return [group(1,t,.4+.03*t,q),group(2,t2,.4+.03*t2,q2)]

    def test_reported_boundary_violation_recovered_without_changing_paint(self):
        groups=self._boundary_groups()
        limits=(np.full(7,3.),np.full(7,10.),np.full(7,np.inf))
        envelope=(limits[0],np.full(7,25.),limits[2])
        original=reconstruct(groups[0],self.m,envelope,lambda:None)
        self.assertAlmostEqual(connection_state(original,True)[2][0]-10.,9.61485,places=6)
        checked=[]
        phases=build_schedule(groups,self.s,self.m,limits,
            lambda x,q:checked.append((x,q.copy())) or True,paint_limits=envelope)
        p,bridge,next_p=[x["plan"] for x in phases]
        self.assertTrue(p["boundary_recovery"])
        self.assertFalse(p["painting_live_limits_passed"])
        self.assertAlmostEqual(bridge["duration"],10/3)
        check_bounds(p["spline"],self.m,envelope)
        check_bounds(bridge["spline"],self.m,limits)
        for order in range(3):
            np.testing.assert_allclose(connection_state(p,True)[order],
                                       connection_state(bridge,False)[order],atol=1e-7)
            np.testing.assert_allclose(connection_state(next_p,False)[order],
                                       connection_state(bridge,True)[order],atol=1e-7)
        self.assertLessEqual(abs(connection_state(p,True)[2][0]),10.)
        result=export_schedule(phases,self.m,self.s,"robot1")
        build_at5_payload(result,"robot1",groups) # immutable row and clock validation
        for idx,original_group in ((0,groups[0]),(2,groups[1])):
            for key in ("joints","poses","time_s","world_x_m","velocity"):
                self.assertEqual(result[idx][key],original_group[key])
        self.assertTrue(result[0]["inferred_painting_derivatives"])
        self.assertFalse(result[0]["live_dynamics_passed"])
        self.assertFalse(result[0]["executable"])
        # Every required sample of the recovered painting was checked.
        expected=.4+.03*phases[0]["samples"]
        for x in expected:
            self.assertTrue(any(abs(x-y)<1e-12 for y,_ in checked))
        # Exported Hermite derivatives reproduce the selected paint curve.
        saved=result[0]
        rebuilt=BPoly.from_derivatives(saved["time_s"],np.stack(
            [saved[k] for k in ("joints","joint_velocity_rad_s","joint_acceleration_rad_s2")],axis=1))
        grid=np.linspace(0,.1,300)
        np.testing.assert_allclose(rebuilt(grid),p["spline"](grid),atol=1e-10)

    def test_local_optimization_recovers_when_single_interval_blend_fails(self):
        groups=self._boundary_groups(24.)
        limits=(np.full(7,3.),np.full(7,10.),np.full(7,np.inf))
        envelope=(limits[0],np.full(7,25.),limits[2])
        logs=[]
        phases=build_schedule(groups,self.s,self.m,limits,lambda *_:True,
                              paint_limits=envelope,log=logs.append)
        plan=phases[0]["plan"]
        self.assertIn("constrained local",plan["boundary_recovery"])
        self.assertTrue(any("Boundary recovery rejected: local endpoint Hermite" in l for l in logs))
        check_bounds(plan["spline"],self.m,envelope)
        self.assertLessEqual(abs(connection_state(plan,True)[2][0]),10.)
        self.assertAlmostEqual(phases[1]["plan"]["duration"],10/3)

    def test_recovery_is_not_a_collision_bypass(self):
        groups=self._boundary_groups()
        limits=(np.full(7,3.),np.full(7,10.),np.full(7,np.inf))
        envelope=(limits[0],np.full(7,25.),limits[2])
        with self.assertRaisesRegex(PlanRejected,"no certified boundary reconstruction"):
            build_schedule(groups,self.s,self.m,limits,lambda x,q:x>.403,
                           paint_limits=envelope)

    def test_recover_both_ends_and_preserve_interior_knots(self):
        groups=self._boundary_groups()
        t=np.asarray(groups[0]["time_s"])
        q=np.asarray(groups[0]["joints"])
        limits=(np.full(7,3.),np.full(7,10.),np.full(7,np.inf))
        envelope=(limits[0],np.full(7,25.),limits[2])
        s=reconstruct(groups[0],self.m,envelope,lambda:None)["spline"]
        candidate,label=next(boundary_candidates(s,q,self.m,envelope,limits,True,True,lambda:None))
        check_bounds(candidate,self.m,envelope)
        self.assertFalse(needs_recovery(candidate,False,limits))
        self.assertFalse(needs_recovery(candidate,True,limits))
        np.testing.assert_allclose(candidate(t),q,atol=1e-12)
        grid=np.linspace(t[1],t[-2],100)
        np.testing.assert_allclose(candidate(grid),s(grid),atol=1e-12)
        for order in (0,1,2):
            coeff=candidate.derivative(order).c
            np.testing.assert_allclose(coeff[-1,:-1],coeff[0,1:],atol=1e-7)

    def test_subsecond_gap_not_forbidden(self):
        groups=[self.groups[0],group(2,[1.5,2.,2.5],[.445,.46,.475],
                                       [[.05,0,0],[.10,0,0],[.15,0,0]])]
        result=build_schedule(groups,self.s,self.m,self.limits,lambda *_:True)
        self.assertAlmostEqual(result[1]["plan"]["duration"],.5)

    def test_dense_irregular_paint_clock_recovers_numerical_c2_failure(self):
        # >1761 densely spaced witnesses, nonzero joint offset, including
        # 1 microsecond separation. Recreate the old degree-elevation failure.
        t=np.unique(np.r_[np.linspace(0,.1,1801),.05+1e-6])
        q=np.zeros((len(t),7));q[:,0]=1.+.5*19.61485*t*t
        limits=(np.full(7,3.),np.full(7,10.),np.full(7,np.inf))
        envelope=(limits[0],np.full(7,25.),limits[2])
        old=BPoly.from_power_basis(CubicSpline(t,q,axis=0))
        check_bounds(old,self.m,envelope)
        c=old.c.copy()
        while len(c)<6:
            n=len(c)-1;w=np.arange(1,n+1)[:,None,None]/(n+1)
            c=np.concatenate((c[:1],w*c[:-1]+(1-w)*c[1:],c[-1:]),axis=0)
        rounded=BPoly(c,t).derivative(2).c
        self.assertGreater(np.max(np.abs(rounded[-1,:-1]-rounded[0,1:])),1e-6)
        # Full integration, including independent geometry and moving checks.
        t2=.1+10/3+np.array([0.,.1,.2])
        q2=np.zeros((len(t2),3));q2[:,0]=1.9+.1*(t2-t2[0])
        groups=[group(1,t,.4+.03*t,q[:,:3]),group(2,t2,.4+.03*t2,q2)]
        phases=build_schedule(groups,self.s,self.m,limits,lambda *_:True,paint_limits=envelope)
        p,bridge,_=[phase["plan"] for phase in phases]
        self.assertTrue(p["boundary_recovery"])
        self.assertAlmostEqual(bridge["duration"],10/3)
        self.assertLessEqual(abs(connection_state(p,True)[2][0]),10.)
        check_bounds(p["spline"],self.m,envelope)
        for order in range(3):
            c=p["spline"].derivative(order).c
            np.testing.assert_array_equal(c[-1,:-1],c[0,1:])
        result=export_schedule(phases,self.m,self.s,"robot1")
        build_at5_payload(result,"robot1",groups)
        # The exported Q/V/A data reproduce the exact stable polynomial.
        saved=result[0]
        read=PaintHermite(saved["time_s"],saved["joints"],
                          saved["joint_velocity_rad_s"],saved["joint_acceleration_rad_s2"])
        grid=np.linspace(0,.1,500)
        for order in range(4):
            np.testing.assert_allclose(read(grid,order),p["spline"](grid,order),atol=1e-10)

    def test_stable_hulls_equal_ordinary_hermite_on_well_conditioned_intervals(self):
        rng=np.random.default_rng(12)
        t=np.array([0.,.17,.43,.9])
        q=rng.uniform(-1,1,(4,7));v=rng.uniform(-.5,.5,(4,7));a=rng.uniform(-2,2,(4,7))
        stable=PaintHermite(t,q,v,a)
        reference=BPoly.from_derivatives(t,np.stack((q,v,a),axis=1))
        for order in range(4):
            np.testing.assert_allclose(stable.derivative(order).c,
                                       reference.derivative(order).c,atol=1e-9)
        # Real infeasibility remains a rejection, not a tolerance workaround.
        limits=(np.full(7,3.),np.full(7,10.),np.full(7,np.inf))
        with self.assertRaisesRegex(PlanRejected,"limit exceeded"):
            check_bounds(stable,self.m,limits)

    def test_stable_hulls_detect_true_acceleration_and_jerk_on_tiny_interval(self):
        t=np.array([0.,1e-6]);q=np.zeros((2,7));q[:,0]=1.
        v=np.zeros_like(q);a=np.zeros_like(q);v[1,0]=.001
        limits=(np.full(7,3.),np.full(7,10.),np.full(7,np.inf))
        with self.assertRaisesRegex(PlanRejected,"Acceleration limit exceeded"):
            check_bounds(PaintHermite(t,q,v,a),self.m,limits)
        # A separate smooth quintic with bounded acceleration but too much
        # jerk still fails when a finite jerk cap is enabled.
        t=np.array([0.,.1]);q=np.zeros((2,7));q[1,0]=.001
        with self.assertRaisesRegex(PlanRejected,"Jerk limit exceeded"):
            check_bounds(PaintHermite(t,q,np.zeros_like(q),np.zeros_like(q)),self.m,
                         (np.full(7,3.),np.full(7,10.),np.full(7,1.)))

    def test_twenty_rad_transfer_simulation_preserves_live_reporting(self):
        groups=self._boundary_groups()
        live=(np.full(7,3.),np.full(7,10.),np.full(7,np.inf))
        paint=(live[0],np.full(7,25.),live[2])
        envelope=simulation_transfer_limits(live)
        np.testing.assert_array_equal(envelope[1],np.full(7,20.))
        np.testing.assert_array_equal(live[1],np.full(7,10.))
        np.testing.assert_array_equal(envelope[0],live[0])
        np.testing.assert_array_equal(envelope[2],live[2])
        logs=[]
        phases=build_schedule(groups,self.s,self.m,live,lambda *_:True,
            paint_limits=paint,transfer_limits=envelope,log=logs.append)
        p,bridge,_=[phase["plan"] for phase in phases]
        self.assertIsNone(p.get("boundary_recovery"))
        self.assertAlmostEqual(connection_state(p,True)[2][0],19.61485,places=6)
        self.assertAlmostEqual(bridge["duration"],10/3)
        check_bounds(bridge["spline"],self.m,envelope)
        self.assertFalse(bridge["transfer_live_limits_passed"])
        self.assertTrue(any("Transfer 1" in m and "exceeds live dynamics" in m for m in logs))
        result=export_schedule(phases,self.m,self.s,"robot1")
        payload=build_at5_payload(result,"robot1",groups)
        self.assertEqual(payload["transfer_live_limit_failures"],["T1"])
        self.assertEqual(payload["painting_live_limit_failures"],["1"])
        self.assertTrue(result[1]["transfer_acceleration_simulation_only"])
        self.assertEqual(result[1]["transfer_acceleration_limit_rad_s2"],[20.]*7)
        self.assertEqual(result[1]["live_acceleration_limit_rad_s2"],[10.]*7)
        self.assertFalse(result[1]["live_dynamics_passed"])
        self.assertFalse(result[1]["executable"])
        result[1]["transfer_acceleration_simulation_only"]=False
        with self.assertRaisesRegex(ValueError,"acceleration scope"):
            build_at5_payload(result,"robot1",groups)

    def test_twenty_rad_limit_still_rejects_actual_transfer_collision(self):
        groups=self._boundary_groups()
        live=(np.full(7,3.),np.full(7,10.),np.full(7,np.inf))
        paint=(live[0],np.full(7,25.),live[2])
        with self.assertRaisesRegex(PlanRejected,"No certified spray-off transfer"):
            build_schedule(groups,self.s,self.m,live,
                lambda x,q:not .42<x<.49,paint_limits=paint,
                transfer_limits=simulation_transfer_limits(live))

    def test_twenty_rad_boundary_recovery_still_required_above_cap(self):
        groups=self._boundary_groups(22.)
        live=(np.full(7,3.),np.full(7,10.),np.full(7,np.inf))
        paint=(live[0],np.full(7,25.),live[2])
        envelope=simulation_transfer_limits(live)
        phases=build_schedule(groups,self.s,self.m,live,lambda *_:True,
                               paint_limits=paint,transfer_limits=envelope)
        p,bridge,_=[phase["plan"] for phase in phases]
        self.assertTrue(p["boundary_recovery"])
        self.assertLessEqual(abs(connection_state(p,True)[2][0]),20.)
        check_bounds(bridge["spline"],self.m,envelope)

    def test_all_attempts_collide_no_complete_schedule(self):
        with self.assertRaisesRegex(PlanRejected,"No certified spray-off transfer"):
            build_schedule(self.groups,self.s,self.m,self.limits,
                           lambda x,q:not .44<x<.54)

    def test_fixed_time_shorter_than_velocity_lower_bound(self):
        self.groups[1]["time_s"]=[1.1,1.6,2.1]
        self.groups[1]["world_x_m"]=[.433,.448,.463]
        with self.assertRaisesRegex(PlanRejected,"velocity lower bound"):
            build_schedule(self.groups,self.s,self.m,self.limits,lambda *_:True)

    def test_wrong_robot_joint_pose_rejected(self):
        self.groups[0]["poses"][1][0]+=.001
        with self.assertRaisesRegex(PlanRejected,"mismatches live model"):
            build_schedule(self.groups,self.s,self.m,self.limits,lambda *_:True)

    def test_cancellation_propagates(self):
        def stop():raise RuntimeError("cancelled")
        with self.assertRaisesRegex(RuntimeError,"cancelled"):
            build_schedule(self.groups,self.s,self.m,self.limits,lambda *_:True,stop=stop)

    def test_import_pairs_for_all_robots_order_and_clock(self):
        for robot in ("robot1","robot2","robot3"):
            with self.subTest(robot=robot),tempfile.TemporaryDirectory() as tmp:
                paths=[]
                for g in self.groups:
                    g=dict(g);g["time_s"]=[t-g["time_s"][0] for t in g["time_s"]]
                    path=Path(tmp)/f"{g['group_id']}.csv";paths.append(path)
                    with path.open("w",newline="") as f:
                        w=csv.writer(f);w.writerow(AT4_WAYPOINT_COLUMNS)
                        for t,x,p in zip(g["time_s"],g["world_x_m"],g["poses"]):
                            w.writerow([t,x,*p,g["group_id"]])
                    names=self.m.names if robot=="robot1" else [f"openarmx_{robot}_left_joint{i}" for i in range(1,8)]
                    meta=dict(g,validation_scope="PAINT_ONLY_SIMULATION",execution_preflight_required=True,
                              executable=False,robot_name=robot,joint_names=names)
                    Path(str(path)+".joints.json").write_text(json.dumps([meta]))
                results=load_at5_groups(list(reversed(paths)),30.,robot)
                self.assertEqual(results,self.groups)
                with self.assertRaisesRegex(ValueError,"wrong robot"):
                    load_at5_groups(paths,30.,"robot3" if robot!="robot3" else "robot1")

    def test_live_paint_dynamics_flag_not_hidden_in_simulation(self):
        # Large interior acceleration on a stationary-ended painting curve:
        # AT4 simulation envelope allowed, lower live limit fails.
        groups=[group(1,[0.,.5,1.],[.4,.415,.43],[[0,0,0],[.2,0,0],[0,0,0]]),self.groups[1]]
        # The original endpoint acceleration also exceeds the live limit,
        # so even an otherwise collision-free transfer must fail closed.
        low=(np.full(7,3.),np.full(7,.5),np.full(7,np.inf))
        logs=[]
        with self.assertRaises(PlanRejected):
            build_schedule(groups,self.s,self.m,low,lambda *_:True,paint_limits=self.limits,log=logs.append)
        self.assertTrue(any("exceeds live painting limits" in m for m in logs))


if __name__=="__main__":unittest.main()
