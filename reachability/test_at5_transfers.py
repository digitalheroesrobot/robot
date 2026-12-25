"""Offline AT5 regressions, no ROS, files are synthetic."""
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly

from AT5_Planner import build_schedule, export_schedule, connection_state
from Painting_Timing import PlanRejected
from core.trajectory_4 import AT4_WAYPOINT_COLUMNS
from core.trajectory_5 import load_at5_groups, build_at5_payload, save_at5_exports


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
        rows=list(csv.DictReader(io.StringIO(payload["csv"].decode())))
        self.assertEqual(payload["transfers"],1)
        self.assertEqual(result[0]["spray_on"],[1,1,0])
        self.assertTrue(all(int(r["spray_on"])==0 for r in rows if r["phase"]=="TRANSFER"))
        self.assertEqual(float(rows[-1]["t"]),6.)
        self.assertEqual(float(rows[-1]["world_x_m"]),.58)
        self.assertFalse(result[1]["executable"])
        self.assertEqual(result[1]["start_s"],1.);self.assertEqual(result[1]["end_s"],5.)
        # Verify the published q/v/a spline exactly reproduces the checked
        # bridge, including its two adjacent painting boundary samples.
        z=result[1];start=result[0];end=result[2]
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
