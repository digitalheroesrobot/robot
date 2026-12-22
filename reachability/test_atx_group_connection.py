"""Real CAD mesh regression tests for continuous spray-on recovery."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from core.atx_group_connection import ConnectionSearch,join_strokes,arc
from core.atx_route_draft import draft_records,rank_group
from core.standard_drafts import expand_standard_drafts

Q=Rotation.from_euler("x",180,degrees=True).as_quat().tolist()

def grid(hole=False,excluded=False):
    v=np.array([(x,y,0.) for y in range(0,121,40) for x in range(0,121,40)])
    f=[]; labels=[]; allowed=[]
    for y in range(3):
        for x in range(3):
            if hole and x==1 and y==1:continue
            i=y*4+x
            f.extend([(i,i+1,i+5),(i,i+5,i+4)])
            labels.extend([1 if x<1 else 2]*2)
            allowed.extend([not (excluded and x==1)]*2)
    return v,np.array(f),np.array(labels),np.array(allowed)

def search(mesh):
    return ConnectionSearch(*mesh,{1,2},dict(standoff_mm=50.),5.,45.,lambda:None)

def point(s,x,y,aid):
    p=s.witness(np.array([x,y,50.]),Q)
    assert p is not None
    return dict(p,atx_pose_ids=[aid])

def stroke(s,id,patch,pairs):
    p=[point(s,*a) for a in pairs]
    return dict(id=id,group=1,surface=patch,points=p,length_mm=arc(p),internal=False)

class TestConnection(unittest.TestCase):
    def test_direct_join_across_selected_patches(self):
        s=search(grid())
        a=stroke(s,1,1,[(10,20,1),(30,20,2)])
        b=stroke(s,2,2,[(80,20,3),(110,20,4)])
        out=join_strokes([a,b],s,lambda:None)
        self.assertEqual(len(out),1)
        self.assertAlmostEqual(out[0]["length_mm"],100.)
        self.assertEqual({i for p in out[0]["points"] for i in p.get("atx_pose_ids",[])},{1,2,3,4})
        result=rank_group([dict(group=1,pose_count=4,windows=[[.4,.43]],strokes=out)],
                          {},1,.03,50.,300.)
        self.assertAlmostEqual(result["speed_mm_s"],100.)
        self.assertAlmostEqual(result["painting_time_s"],1.)
        rows=expand_standard_drafts(draft_records(result,1.,np.eye(4),5.),1.,np.eye(4),5.)
        self.assertEqual({r["surface_id"] for r in rows},{1,2})
        self.assertEqual(len({r["stroke_id"] for r in rows}),1)
        self.assertTrue(all(r["spray_on"] for r in rows))

    def test_detour_around_hole_when_direct_fails(self):
        s=search(grid(hole=True))
        a,b=point(s,20,60,1),point(s,100,60,2)
        self.assertIsNone(s.segment(a,b))
        alternative=s.connect(a,b)
        self.assertIsNotNone(alternative)
        self.assertGreater(arc([a,*alternative,b]),80.)
        for p in alternative:self.assertIsNotNone(s.witness(p["nozzle_mm"],p["quat_xyzw"]))

    def test_no_crossing_unselected_gap(self):
        s=search(grid(excluded=True))
        a,b=point(s,20,60,1),point(s,100,60,2)
        self.assertIsNone(s.connect(a,b))

    def test_stroke_reversal_recovers_short_connection(self):
        s=search(grid())
        a=stroke(s,1,1,[(10,20,1),(30,20,2)])
        b=stroke(s,2,2,[(110,20,3),(80,20,4)])
        out=join_strokes([a,b],s,lambda:None)
        self.assertAlmostEqual(out[0]["length_mm"],100.)

if __name__=="__main__": unittest.main()
