"""Regression for dense CAD conversion retaining previously solved sparse ATX controls."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.standard_waypoints import generate
from core.trajectory_x_pose import generate_sparse_controls
from core.atx_adaptive_speed import prepare_geometry


class Clear:
    def visible(self,origin,targets):return [True]*len(targets)
    def collides(self,*_):return False
    def closest_point(self,point):return point,0,50.


class Gap:
    def too_close(self,*_):return False


class DenseAnchorTests(unittest.TestCase):
    def setUp(self):
        self.profile=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)
    def checked_generate(self,*args,**kwargs):
        return generate(*args,**kwargs,surface=Clear(),clearance=Gap())
    def catalogue(self,v,f,method):
        labels=np.ones(len(f),int);allowed=np.ones(len(f),bool)
        args=(v,f,labels,allowed,[1],self.profile,5.)
        with patch("core.trajectory_x_pose.generate",self.checked_generate):
            poses,rejected=generate_sparse_controls(*args,surface_groups={1:1},methods={1:method},
                tilt_deg=45.,stop=lambda:None,progress_callback=lambda _:None,legacy=True)
        n=len(poses)
        self.assertEqual(rejected,{})
        catalogue=dict(selected_surface_ids=[1],selected_group_ids=[1],surface_groups={"1":1},
            surface_methods={"1":method},poses=poses,world_x_m=[.405,.5],reach_bound_counts=[n,n],
            stations=[dict(index=i,checked_ids=list(range(n)),reach_bound_count=n,
                           solutions=[dict(pose_index=j) for j in range(n)]) for i in range(2)])
        return args,catalogue
    def verify(self,args,catalogue):
        with patch("core.atx_adaptive_speed.generate",self.checked_generate):
            groups=prepare_geometry(catalogue,*args[:4],args[5],args[6],45.,lambda:None,lambda _:None)
        pts=[p for s in groups[0]["strokes"] for p in s["points"]]
        tree=cKDTree([p["nozzle_mm"] for p in pts])
        self.assertLess(max(tree.query([p["nozzle_mm"] for p in catalogue["poses"]])[0]),1e-5)
        self.assertTrue(all(len(s["points"])>=2 for s in groups[0]["strokes"]))
        return groups
    def test_curved_cylinder_old_vertex_test_fails_new_anchors_pass(self):
        n=24;theta=np.arange(n)*2*np.pi/n
        ring=np.column_stack((30*np.cos(theta),30*np.sin(theta),np.zeros(n)))
        v=np.r_[ring,ring+[0,0,80]]
        f=np.array([face for i in range(n) for face in ((i,(i+1)%n,(i+1)%n+n),(i,(i+1)%n+n,i+n))])
        args,catalogue=self.catalogue(v,f,"circular")
        old=self.checked_generate(*args,methods={1:"circular"},independent_poses=True,independent_spacing_mm=5.)
        tree=cKDTree([p["nozzle"] for s in old["strokes"] for p in s["points"]])
        self.assertGreater(max(tree.query([p["nozzle_mm"] for p in catalogue["poses"]])[0]),2.85)
        self.verify(args,catalogue)
    def test_planar_circle_and_multiple_rings(self):
        n=48;theta=np.arange(n)*2*np.pi/n
        v=np.r_[np.column_stack((60*np.cos(theta),60*np.sin(theta),np.zeros(n))),[[0,0,0]]]
        f=np.array([(n,i,(i+1)%n) for i in range(n)])
        args,catalogue=self.catalogue(v,f,"auto")
        groups=self.verify(args,catalogue)
        self.assertEqual(len(groups[0]["strokes"]),2)
        for s in groups[0]["strokes"]:
            np.testing.assert_allclose(s["points"][0]["nozzle_mm"],s["points"][-1]["nozzle_mm"],atol=1e-6)
    def test_false_anchor_rejected(self):
        v=np.array([[0,0,0],[100,0,0],[100,60,0],[0,60,0]],float);f=np.array([[0,1,2],[0,2,3]])
        args,catalogue=self.catalogue(v,f,"contour")
        catalogue["poses"][0]["nozzle_mm"][2]+=1.
        with patch("core.atx_adaptive_speed.generate",self.checked_generate):
            with self.assertRaisesRegex(ValueError,"lost ATX pose"):
                prepare_geometry(catalogue,*args[:4],args[5],args[6],45.,lambda:None,lambda _:None)
    def test_new_dense_collision_still_rejects(self):
        v=np.array([[0,0,0],[100,0,0],[100,60,0],[0,60,0]],float);f=np.array([[0,1,2],[0,2,3]])
        args,catalogue=self.catalogue(v,f,"contour")
        class Block(Clear):
            def collides(self,p,axis):return 30.<p[0]<70.
        with patch("core.atx_adaptive_speed.generate",lambda *a,**kw:generate(*a,**kw,surface=Block(),clearance=Gap())):
            with self.assertRaisesRegex(ValueError,"Dense geometry contains rejected samples"):
                prepare_geometry(catalogue,*args[:4],args[5],args[6],45.,lambda:None,lambda _:None)


if __name__=="__main__":unittest.main()
