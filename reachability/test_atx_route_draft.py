"""ATX rank-one editable route handoff without executable-motion claims."""
import copy
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.atx_route_draft import rank_group,draft_records,group_speed,SPEED_FIELD
from core.standard_drafts import expand_standard_drafts,has_standard_drafts
from core.confirmed_world_x import confirmed_x
from core.trajectory_x_search import ordered_groups,search
from test_atx_adaptive import request
from test_atx_partial import partial_request


def fixture(partial=False):
    r=partial_request() if partial else request(circle=True)
    c=r["catalogue"];g=r["groups"][0]
    c["world_x_m"]=[s["x_m"] for s in c["stations"]]
    for i,s in enumerate(c["stations"]):s["index"]=i
    for i,p in enumerate(g["strokes"][0]["points"][::5],1):
        p["atx_pose_ids"]=[i]
    if not partial:
        # Close-loop endpoint also corresponds to the first anchor.
        g["strokes"][0]["points"][-1]["atx_pose_ids"]=[1]
    return r


class RankDraftTests(unittest.TestCase):
    def test_circle_speed_and_confirmed_x(self):
        r=fixture();result=rank_group(r["groups"],r["catalogue"],1,.03,50.,300.)
        self.assertEqual(result["start_x_m"],.405)
        self.assertEqual(result["end_x_m"],.5)
        self.assertAlmostEqual(result["window_s"],.095/.03)
        self.assertAlmostEqual(result["speed_mm_s"],result["length_mm"]/result["window_s"])
        self.assertEqual(len(result["covered_pose_ids"]),result["total"])
        rows=draft_records(result,1.,np.eye(4),5.)
        self.assertTrue(has_standard_drafts(rows))
        self.assertLess(len(rows),len(result["strokes"][0]["points"]))
        final=expand_standard_drafts(rows,1.,np.eye(4),5.)
        self.assertEqual(len(final),len(result["strokes"][0]["points"]))
        self.assertFalse(has_standard_drafts(final))
        self.assertEqual(confirmed_x(final,.8),.405)
        self.assertEqual(group_speed(final,50.,300.),result["speed_mm_s"])
        for row in final:
            self.assertEqual(row["_atx_end_x_m"],result["end_x_m"])
            self.assertEqual(row["_atx_window_s"],result["window_s"])
            self.assertEqual(row["_atx_painting_time_s"],result["painting_time_s"])
        self.assertEqual(len(ordered_groups(final)),1)
        # Editing a finished waypoint must not substitute a new speed or X.
        final[2]["nozzle_point_product"]+=np.array([.1,0,0])
        self.assertEqual(group_speed(final,50.,300.),result["speed_mm_s"])

    def test_partial_rank_one_never_bridges_failed_anchor(self):
        r=fixture(True);out=rank_group(r["groups"],r["catalogue"],1,.03,50.,300.)
        self.assertNotIn(4,out["covered_pose_ids"])
        self.assertIn(out["covered_pose_ids"],([1,2,3],[5,6,7]))
        self.assertLess(len(out["covered_pose_ids"]),out["total"])
        self.assertEqual(len(out["strokes"]),1)

    def test_at2_dispatch_at_confirmed_x_and_exact_speed(self):
        r=fixture();out=rank_group(r["groups"],r["catalogue"],1,.03,50.,300.)
        rows=expand_standard_drafts(draft_records(out,1.,np.eye(4),5.),1.,np.eye(4),5.)
        base=np.eye(4);base[0,3]=.8
        calls=[]
        class Scene:
            def __init__(self,*a):pass
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def place(self,t):self.target=t
            def verify(self):pass
        def analyse(*a,**kw):
            calls.append(kw)
            return dict(stopped=False,pass_count=0,painting_plan_error="test rejection")
        report=search(rows,np.eye(4),"mm",".",robot_product_transform=base,
            product_world_x_m=.8,world_x_robot_direction=[1.,0.,0.],
            search_context=dict(vertices_m=np.zeros((3,3)),faces=np.array([[0,1,2]]),
                world_product=base,world_robot=np.eye(4)),
            robot_name="robot1",fixed_x_filter=True,fixed_x_min_paint_speed_mm_s=50.,
            fixed_x_paint_speed_mm_s=300.,confirmed_only=True,analyse=analyse,scene_factory=Scene)
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0]["product_world_x_m"],.405)
        self.assertAlmostEqual(calls[0]["robot_product_transform"][0,3],.405)
        self.assertEqual(calls[0]["fixed_x_paint_speed_mm_s"],out["speed_mm_s"])
        self.assertEqual(calls[0]["fixed_x_min_paint_speed_mm_s"],out["speed_mm_s"])
        self.assertIsNone(report["groups"][0]["selected_x_m"])

    def test_automatic_groups_preserve_partial_failures_and_timing(self):
        from unittest.mock import patch
        from threading import Event
        from core.atx_route_draft import prepare_groups
        from core.trajectory_csv_import import append_route_records
        r=fixture();route=rank_group(r["groups"],r["catalogue"],1,.03,50.,300.)
        other=dict(route,group=2,start_x_m=.6,end_x_m=.695)
        catalogue=dict(poses=[],selected_group_ids=[3,2,1])
        def recover(*args,**kwargs):
            gid=args[8]
            if gid==3:raise ValueError("No common window")
            return other if gid==2 else route
        with patch("core.atx_route_draft.prepare_ranked_group",side_effect=recover) as mock:
            batch=prepare_groups(catalogue,None,None,None,None,None,5.,45.,.03,50.,300.,Event(),
                                 progress_callback=lambda _:None)
        self.assertEqual(mock.call_count,3)
        self.assertEqual([g["group"] for g in batch["groups"]],[1,2])
        self.assertEqual(batch["failed_groups"],[dict(group=3,reason="No common window")])
        merged=[]
        for g in batch["groups"]:
            merged=append_route_records(merged,draft_records(g,1.,np.eye(4),5.),gap_s=.01)
        dense=expand_standard_drafts(merged,1.,np.eye(4),5.)
        self.assertEqual(set(row["group_id"] for row in dense),{1,2})
        for gid,x in ((1,.405),(2,.6)):
            rows=[row for row in dense if row["group_id"]==gid]
            self.assertTrue(all(row["spray_on"] for row in rows))
            self.assertEqual(confirmed_x(rows,.8),x)
            self.assertEqual(group_speed(rows,50.,300.),route["speed_mm_s"])
        stop=Event();stop.set()
        with self.assertRaises(RuntimeError):
            prepare_groups(catalogue,None,None,None,None,None,5.,45.,.03,50.,300.,stop,
                           progress_callback=lambda _:None)

    def test_speed_is_not_silently_changed(self):
        rows=[{SPEED_FIELD:160.},{SPEED_FIELD:160.}]
        self.assertEqual(group_speed(rows,50.,300.),160.)
        with self.assertRaises(ValueError):group_speed(rows,50.,150.)
        with self.assertRaises(ValueError):group_speed([rows[0],{}],50.,300.)
        self.assertIsNone(group_speed([{},{}],50.,300.))
        with self.assertRaises(ValueError):group_speed([rows[0],{SPEED_FIELD:170.}],50.,300.)

if __name__=="__main__":unittest.main()
