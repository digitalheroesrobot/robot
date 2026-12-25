"""Headless saved ATX reload tests, no ROS or GPU required."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.atx_catalogue import load_catalogue,context_signature,JOINT_NAMES
from core.atx_group_availability import group_availability


class CatalogueTests(unittest.TestCase):
    def setUp(self):
        self.v=np.array([[0.,0.,0.],[100.,0.,0.],[0.,100.,0.]])
        self.f=np.array([[0,1,2]]);self.labels=np.array([41]);self.allowed=np.array([True])
        self.profile={"standoff_mm":50.};self.product=np.eye(4);self.robot=np.eye(4)
        self.motion=dict(workspace_x_min_m=.405,workspace_x_max_m=.5,workspace_x_resolution_mm=95.)
        pose=dict(pose_id=1,surface_id=41,group_id=1,face=0,nozzle_mm=[0.,0.,-50.],
                  surface_mm=[0.,0.,0.],quat_xyzw=[0.,0.,0.,1.])
        sol=dict(pose_index=0,joints_rad=[0.]*7,tcp_robot_m=[.405,0.,-.05],
                 quaternion_robot_xyzw=[0.,0.,0.,1.])
        self.result=dict(status="ATX_POSE_FEASIBILITY_ONLY",executable=False,joint_names=JOINT_NAMES,
            world_x_m=[.405,.5],poses=[pose],selected_surface_ids=[41],selected_group_ids=[1],
            surface_groups={"41":1},surface_methods={"41":"auto"},geometry_rejections={},
            product_world_transform=self.product.tolist(),robot_world_transform=self.robot.tolist(),
            reach_bound_counts=[1,1],reach_bound_x_m=[[.4,.6]],complete=True,elapsed_s=42.,
            stations=[dict(index=i,x_m=x,reach_bound_count=1,checked_ids=[0],solutions=[copy.deepcopy(sol)],
                unresolved_ids=[]) for i,x in enumerate([.405,.5])],
            reuse_context=context_signature(self.v,self.f,self.labels,self.allowed,self.profile,5.,45.))
    def load(self,**changes):
        args=dict(vertices=self.v,faces=self.f,labels=self.labels,allowed=self.allowed,profile=self.profile,
            spacing=5.,product=self.product,robot=self.robot,motion=self.motion,cancel_event=threading.Event(),
            tilt_deg=45.,progress_callback=lambda _:None)
        args.update(changes)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"atx.json";p.write_text(json.dumps(self.result))
            return load_catalogue(p,**args)
    def test_reload_full_without_generation_or_ik(self):
        with patch("core.trajectory_x_pose.generate_sparse_controls",side_effect=AssertionError("must not regenerate")):
            p=self.product.copy();p[0,3]=.6
            r=self.load(product=p)
        self.assertTrue(r["loaded_from_file"]);self.assertFalse(r["executable"])
        self.assertEqual(group_availability(r)[1]["fully_available_x_m"],[[.405,.5]])
        self.assertEqual(r["stations"],self.result["stations"])
    def test_pre_assignment_catalogue_requires_owned_surfaces_and_same_original_context(self):
        # Old full-product mask included a second surface which now belongs to another robot.
        self.f=np.vstack([self.f,self.f])
        self.labels=np.array([41,42])
        self.allowed=np.array([True,False])
        full=np.array([True,True])
        self.result["reuse_context"]=context_signature(self.v,self.f,self.labels,full,self.profile,5.,45.)
        with self.assertRaises(ValueError):
            self.load()
        self.assertTrue(self.load(legacy_allowed=full)["loaded_from_file"])
        with self.assertRaises(ValueError):
            self.load(allowed=np.array([False,True]),legacy_allowed=full)
        with self.assertRaises(ValueError):
            self.load(vertices=self.v+1,legacy_allowed=full)

    def test_selected_window_export_and_reload(self):
        from core.atx_group_availability import catalogue_filename,selected_pose_rows,selected_windows
        # Add an extra station so the chosen window differs from recommendation.
        self.motion["workspace_x_resolution_mm"]=47.5
        grid=[.405,.4525,.5]
        self.result["world_x_m"]=grid
        self.result["reach_bound_counts"]=[1]*3
        self.result["stations"]=[dict(self.result["stations"][0],index=i,x_m=x) for i,x in enumerate(grid)]
        self.result["selected_x_windows"]={"1":[0,1]}
        loaded=self.load()
        self.assertEqual(selected_windows(loaded),{1:(0,1)})
        self.assertEqual(catalogue_filename(loaded),"robot1_group1_0.405_0.4525.json")
        self.assertEqual(catalogue_filename(loaded,csv=True),"robot1_group1_0.405_0.4525.csv")
        self.assertEqual([s["index"] for s,_,_ in selected_pose_rows(loaded)],[0,1])
        self.assertEqual(len(loaded["stations"]),3) # reusable JSON retains all samples
        for bad in ({"1":[1,0]},{"1":[0,3]},{"2":[0,1]},{"1":[False,1]}):
            self.result["selected_x_windows"]=bad
            with self.assertRaises(ValueError):self.load()

    def test_reject_changed_context(self):
        for change in (dict(spacing=6.),dict(tilt_deg=10.),dict(profile={"standoff_mm":60.}),
                       dict(vertices=self.v+1),dict(allowed=np.array([False])),
                       dict(motion=dict(self.motion,workspace_x_resolution_mm=5.))):
            with self.subTest(change=change),self.assertRaises(ValueError):self.load(**change)
        p=self.product.copy();p[1,3]=.1
        with self.assertRaises(ValueError):self.load(product=p)
        with self.assertRaises(ValueError):self.load(robot=p)
    def test_reject_bad_solution_and_false_claim(self):
        self.result["stations"][0]["solutions"][0]["pose_index"]=2
        with self.assertRaises(ValueError):self.load()
        self.result["stations"][0]["solutions"][0]["pose_index"]=0
        self.result["stations"][0]["solutions"]=[]
        self.result["stations"][0]["unresolved_ids"]=[0]
        self.result["best_pass_count"]=999
        r=self.load()
        self.assertEqual(r["best_pass_count"],1)
        self.assertEqual(group_availability(r)[1]["fully_available_x_m"],[[.5,.5]])
    def test_legacy_geometry_only_match(self):
        del self.result["reuse_context"]
        del self.result["surface_groups"]
        del self.result["surface_methods"]
        del self.result["selected_group_ids"]
        with patch("core.trajectory_x_pose.generate_sparse_controls",return_value=(self.result["poses"],{})) as generate:
            r=self.load()
            generate.assert_called_once()
        self.assertEqual(r["surface_methods"],{"41":"auto"})
        self.assertEqual(r["selected_group_ids"],[1])
        self.assertNotIn("reuse_context",r)
        altered=copy.deepcopy(self.result["poses"]);altered[0]["nozzle_mm"][2]=-60.
        with patch("core.trajectory_x_pose.generate_sparse_controls",return_value=(altered,{})):
            with self.assertRaises(ValueError):self.load()
    def test_legacy_missing_group_list_multiple_groups(self):
        del self.result["selected_group_ids"]
        del self.result["reuse_context"]
        del self.result["surface_groups"]
        del self.result["surface_methods"]
        self.result["selected_surface_ids"].append(42)
        second=copy.deepcopy(self.result["poses"][0])
        second.update(pose_id=2,surface_id=42,face=1,group_id=7)
        self.result["poses"].append(second)
        self.result["reach_bound_counts"]=[2,2]
        self.result["reach_bound_x_m"].append([.4,.6])
        for station in self.result["stations"]:
            station["reach_bound_count"]=2
            station["checked_ids"].append(1)
            station["solutions"].append(dict(station["solutions"][0],pose_index=1))
        with patch("core.trajectory_x_pose.generate_sparse_controls",return_value=(self.result["poses"],{})):
            r=self.load(faces=np.repeat(self.f,2,axis=0),labels=np.array([41,42]),allowed=np.array([True,True]))
        self.assertEqual(r["selected_group_ids"],[1,7])
        self.assertEqual(r["surface_groups"],{"41":1,"42":7})
        self.assertEqual(group_availability(r)[7]["fully_available_x_m"],[[.405,.5]])
    def test_missing_group_assignment_is_still_rejected(self):
        del self.result["selected_group_ids"]
        self.result["selected_surface_ids"].append(42)
        with self.assertRaisesRegex(ValueError,"surface groups mismatch"):
            self.load(faces=np.repeat(self.f,2,axis=0),labels=np.array([41,42]),allowed=np.array([True,True]))
    def add_empty_surface(self,group=1):
        self.f=np.repeat(self.f,2,axis=0)
        self.labels=np.array([41,42])
        self.allowed=np.array([True,True])
        self.result["selected_surface_ids"].append(42)
        self.result["selected_group_ids"]=sorted({1,group})
        self.result["surface_groups"]["42"]=group
        self.result["surface_methods"]["42"]="auto"
        self.result["reuse_context"]=context_signature(self.v,self.f,self.labels,self.allowed,self.profile,5.,45.)

    def test_selected_surface_without_controls_loads_and_reports(self):
        self.add_empty_surface()
        self.result["surfaces_without_sparse_controls"]=[]  # never trust stale report field
        messages=[]
        with patch("core.trajectory_x_pose.generate_sparse_controls",side_effect=AssertionError("must not regenerate")):
            r=self.load(progress_callback=messages.append)
        self.assertEqual(r["surfaces_without_sparse_controls"],[42])
        self.assertEqual(r["surface_groups"],{"41":1,"42":1})
        self.assertEqual(r["selected_surface_ids"],[41,42])
        self.assertEqual(r["poses"],self.result["poses"])
        self.assertEqual(r["stations"],self.result["stations"])
        self.assertEqual(group_availability(r)[1]["fully_available_x_m"],[[.405,.5]])
        self.assertEqual(group_availability(r)[1]["surfaces_without_sparse_controls"],[42])
        self.assertTrue(any("remain uncovered" in line for line in messages))

    def test_empty_group_retained_but_not_available(self):
        self.add_empty_surface(group=7)
        r=self.load()
        info=group_availability(r)
        self.assertEqual(r["selected_group_ids"],[1,7])
        self.assertEqual(info[7]["total"],0)
        self.assertEqual(info[7]["fully_available_x_m"],[])
        self.assertEqual(info[7]["surfaces_without_sparse_controls"],[42])
        self.assertEqual(info[1]["surfaces_without_sparse_controls"],[])

    def test_partial_selection_still_rejects_wrong_group_and_context(self):
        self.add_empty_surface()
        self.result["surface_groups"]["41"]=7
        with self.assertRaisesRegex(ValueError,"surface groups mismatch"):self.load()
        self.result["surface_groups"]["41"]=1
        with self.assertRaisesRegex(ValueError,"CAD mesh"):self.load(vertices=self.v+1)

    def test_legacy_single_declared_group_with_empty_surface(self):
        self.add_empty_surface()
        del self.result["surface_groups"]
        del self.result["reuse_context"]
        with patch("core.trajectory_x_pose.generate_sparse_controls",return_value=(self.result["poses"],{})) as generate:
            r=self.load()
            self.assertEqual(generate.call_args.kwargs["surface_groups"],{41:1,42:1})
        self.assertEqual(r["surfaces_without_sparse_controls"],[42])
        self.assertEqual(r["surface_groups"],{"41":1,"42":1})

    def test_declared_group_mismatch_rejected(self):
        for invalid in ([2],[1,1],None):
            self.result["selected_group_ids"]=invalid
            with self.assertRaisesRegex(ValueError,"selected group mismatch"):self.load()

    def test_cancellation_and_csv(self):
        event=threading.Event();event.set()
        with self.assertRaises(RuntimeError):self.load(cancel_event=event)
        with self.assertRaisesRegex(ValueError,"CSV"):
            load_catalogue("atx.csv",self.v,self.f,self.labels,self.allowed,self.profile,
                5.,self.product,self.robot,self.motion,event,tilt_deg=45.,progress_callback=lambda _:None)


if __name__=="__main__":unittest.main()
