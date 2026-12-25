"""Missing dense surfaces recover from the exact saved ATX poses."""
import threading
import unittest
from unittest.mock import patch
import numpy as np
from core.atx_route_draft import prepare_ranked_group
from test_atx_group_connection import grid,search,point


def fixture(excluded=False):
    mesh=grid(excluded=excluded)
    s=search(mesh)
    coordinates=[(10,20),(30,20),(90,20),(110,20)]
    poses=[]
    for i,(x,y) in enumerate(coordinates,1):
        p=point(s,x,y,i)
        poses.append(dict(p,pose_id=i,group_id=1))
    stations=[dict(index=i,checked_ids=list(range(4)),reach_bound_count=4,
                   solutions=[dict(pose_index=j) for j in range(4)]) for i in range(3)]
    catalogue=dict(poses=poses,selected_group_ids=[1],selected_surface_ids=[1,2],
        surface_groups={"1":1,"2":1},surface_methods={"1":"contour","2":"contour"},
        stations=stations,world_x_m=[.405,.45,.5],reach_bound_counts=[4]*3)
    return catalogue,mesh


class RecoveryTests(unittest.TestCase):
    def run_rank(self,catalogue,mesh):
        messages=[]
        profile=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)
        with patch("core.atx_anchor_recovery.generate",return_value=dict(strokes=[],rejected={})):
            result=prepare_ranked_group(catalogue,*mesh,profile,5.,45.,1,.03,50.,300.,
                threading.Event(),progress_callback=messages.append)
        return result,messages

    def test_missing_all_dense_strokes_preserves_saved_anchors(self):
        c,mesh=fixture()
        result,logs=self.run_rank(c,mesh)
        self.assertEqual(result["covered_pose_ids"],[1,2,3,4])
        self.assertEqual(result["uncovered_pose_ids"],[])
        self.assertEqual(result["anchor_recovery_surfaces"],[1,2])
        self.assertEqual(len(result["strokes"]),1)
        self.assertAlmostEqual(result["length_mm"],100.)
        for a in c["poses"]:
            actual=next(p for p in result["strokes"][0]["points"] if a["pose_id"] in p.get("atx_pose_ids",[]))
            np.testing.assert_array_equal(actual["nozzle_mm"],a["nozzle_mm"])
            np.testing.assert_array_equal(actual["quat_xyzw"],a["quat_xyzw"])

    def test_unavailable_surface_reported_not_counted(self):
        c,mesh=fixture()
        for station in c["stations"]:
            station["solutions"]=station["solutions"][:2]
        result,logs=self.run_rank(c,mesh)
        self.assertEqual(result["covered_pose_ids"],[1,2])
        self.assertEqual(result["uncovered_pose_ids"],[3,4])
        self.assertEqual(result["uncovered_surface_ids"],[2])
        self.assertEqual(result["total"],4)

    def test_local_recovery_never_crosses_excluded_surface(self):
        c,mesh=fixture(excluded=True)
        result,logs=self.run_rank(c,mesh)
        self.assertEqual(len(result["covered_pose_ids"]),2)
        self.assertEqual(len(result["uncovered_pose_ids"]),2)
        self.assertFalse(any(40.<p["surface_mm"][0]<80. for p in result["strokes"][0]["points"]))

    def test_real_circle_guide_preserves_saved_anchors(self):
        from core.trajectory_x_pose import generate_sparse_controls
        n=48;theta=np.arange(n)*2*np.pi/n
        v=np.r_[np.column_stack((40*np.cos(theta),40*np.sin(theta),np.zeros(n))),[[0,0,0]]]
        f=np.array([(n,i,(i+1)%n) for i in range(n)])
        labels=np.ones(n,int);allowed=np.ones(n,bool)
        profile=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)
        poses,rejected=generate_sparse_controls(v,f,labels,allowed,[1],profile,5.,
            surface_groups={1:1},methods={1:"auto"},tilt_deg=45.,stop=lambda:None,progress_callback=lambda _:None)
        total=len(poses)
        self.assertGreater(total,3)
        self.assertEqual(rejected,{})
        c=dict(poses=poses,selected_group_ids=[1],selected_surface_ids=[1],surface_groups={"1":1},
            surface_methods={"1":"auto"},world_x_m=[.4,.5,.6],reach_bound_counts=[total]*3,
            stations=[dict(index=i,checked_ids=list(range(total)),reach_bound_count=total,
                solutions=[dict(pose_index=j) for j in range(total)]) for i in range(3)])
        result=prepare_ranked_group(c,v,f,labels,allowed,profile,5.,45.,1,.03,50.,300.,
            threading.Event(),progress_callback=lambda _:None)
        self.assertEqual(result["covered_pose_ids"],list(range(1,total+1)))
        self.assertEqual(result["anchor_recovery_surfaces"],[])
        self.assertGreater(result["length_mm"],120.)
        np.testing.assert_allclose(result["strokes"][0]["points"][0]["nozzle_mm"],result["strokes"][0]["points"][-1]["nozzle_mm"],atol=1e-6)
        for a in poses:
            actual=next(p for p in result["strokes"][0]["points"] if a["pose_id"] in p.get("atx_pose_ids",[]))
            np.testing.assert_allclose(actual["nozzle_mm"],a["nozzle_mm"],atol=1e-8)

    def test_selected_surface_without_any_sparse_controls_is_uncovered(self):
        c,mesh=fixture()
        c["poses"]=c["poses"][:2]
        c["reach_bound_counts"]=[2]*3
        for station in c["stations"]:
            station["solutions"]=station["solutions"][:2]
            station["checked_ids"]=[0,1]
            station["reach_bound_count"]=2
        result,_=self.run_rank(c,mesh)
        self.assertEqual(result["covered_pose_ids"],[1,2])
        self.assertEqual(result["uncovered_surface_ids"],[2])
        self.assertEqual(result["surface_pose_coverage"],
                         [dict(surface_id=1,retained=2,total=2),dict(surface_id=2,retained=0,total=0)])

    def test_invalid_surface_witness_is_not_reused(self):
        c,mesh=fixture()
        c["poses"][2]["nozzle_mm"][2]+=1.
        c["poses"][3]["nozzle_mm"][2]+=1.
        result,_=self.run_rank(c,mesh)
        self.assertEqual(result["covered_pose_ids"],[1,2])
        self.assertEqual(result["uncovered_surface_ids"],[2])

if __name__=="__main__":unittest.main()
