"""Side-only moving preflight with immutable source clock and AT4 guard."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
from AT2_Moving_Side import eligible,source_clock,solve_moving,STATUS
from AT4_Planner import prepare,schedule_paint_only,PlanRejected
from test_at4_planner import LinearRobot,exact_ik

class Model(LinearRobot):
    def solve(self,p,r,seed):
        q=np.array(seed);q[:3]=p
        return q,0.,0.,0.

class MovingSideTests(unittest.TestCase):
    def setUp(self):
        self.model=Model()
        self.v=np.full(7,2.);self.a=np.full(7,10.);self.j=np.full(7,np.inf)
        self.poses=np.c_[np.zeros(5),np.linspace(0.,.12,5),np.full(5,.2),np.tile([0.,0.,0.,1.],(5,1))]
        self.rows=[dict(nozzle_point_product=p[:3],quaternion_product_xyzw=p[3:],
            surface_point_product=p[:3]+[0,0,.05],surface_point_source="PICKED_SURFACE",
            _atx_side_source_group=1,_atx_side_baseline_first=True,_atx_calculated_speed=True,
            _atx_side_baseline_world_x_m=.975,_atx_side_corridor_mm=100.,
            _atx_side_area_start_x_m=.915,_atx_side_area_end_x_m=1.035,_atx_target_speed_mm_s=30.,
            _atx_end_x_m=1.035,_atx_window_s=4.,_atx_painting_time_s=4.,group_id=1,stroke_id=0)
            for p in self.poses]
        self.settings=dict(conveyor=.03,current_x=.915,axis=[1.,0.,0.],x_min=.5,x_max=1.5,
                           paint_speed=.35,nominal_mm=50.,scale=1.)
        self.clock=source_clock(self.poses,4.,.03)
        self.q=np.c_[self.poses[:,:3],np.zeros((5,4))];self.q[:,0]+=.03*self.clock

    def test_scope_and_exact_time(self):
        self.assertTrue(eligible(self.rows))
        for key,val in (("_hole_route",True),("_atx_side_baseline_first",False),("spray_on",False),
                        ("surface_point_source","INTERNAL_BORE_SURFACE"),("stroke_id",1)):
            bad=copy.deepcopy(self.rows);bad[2][key]=val;self.assertFalse(eligible(bad))
        np.testing.assert_allclose(self.clock,[0,1,2,3,4])
        with self.assertRaises(PlanRejected):source_clock(self.poses,1.,.03)

    def test_every_moving_pose_checked_at_exact_scheduled_time(self):
        checked=[]
        q=solve_moving(self.model,self.poses,self.clock,[1,0,0],.03,np.zeros(7),self.v,self.a,
           180.,lambda:None,lambda i,t,q:checked.append((i,t,q.copy())) or True,budget=1.)
        np.testing.assert_allclose(q[:,:3],self.q[:,:3],atol=1e-12)
        self.assertEqual([a[:2] for a in checked],list(enumerate(self.clock)))
        with self.assertRaises(PlanRejected):
            solve_moving(self.model,self.poses,self.clock,[1,0,0],.03,np.zeros(7),self.v,self.a,
                180.,lambda:None,lambda i,t,q:i!=2,budget=1.)

    def group(self):
        return dict(group_id=1,selected_x_m=.915,validated_job=dict(source_records=self.rows,
            robot_product_transform=np.eye(4),approved_tilt_deg=10.,plan=dict(status=STATUS,
            world_x_m=.915,sections=[dict(poses=self.poses,source_rows=list(range(1,6)),
                moving_source_times_s=self.clock,moving_seed_rad=self.q,painting_speed_mm_s=30.,
                internal_bore=False,section=1)])))

    def test_at4_independently_checks_moving_seed_without_double_offset(self):
        group=self.group()
        item=prepare([group],self.model,(self.v,self.a,self.j),self.settings,lambda:None)[0]
        self.assertTrue(item["ref"]["_at4_moving_side"])
        checked=[]
        phases,_=schedule_paint_only([item],self.model,(self.v,self.a,self.j),self.settings,
                       lambda x,q:checked.append((x,q.copy())) or True,ik=exact_ik)
        self.assertAlmostEqual(phases[0][1]["duration"],4.)
        self.assertGreater(len(checked),len(self.rows))
        for x,q in checked:
            self.assertAlmostEqual(q[0],x-.915,places=7)
        self.assertAlmostEqual(checked[-1][0],1.035)
        bad=copy.deepcopy(group);bad["validated_job"]["plan"]["sections"][0]["moving_seed_rad"][2,0]+=.01
        with self.assertRaisesRegex(PlanRejected,"no longer matches"):
            prepare([bad],self.model,(self.v,self.a,self.j),self.settings,lambda:None)

    def test_stationary_export_rejects_moving_scope(self):
        from core.confirmed_world_x import export_group_jobs
        with self.assertRaisesRegex(ValueError,"not a stationary joint plan"):
            export_group_jobs(".",{"groups":[self.group()]},"m",30.)

if __name__=="__main__":unittest.main()
