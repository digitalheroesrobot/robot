import unittest
from unittest.mock import Mock
import numpy as np
from scipy.spatial.transform import Rotation
from CuRobo_Search import allowed_rolls,graph_paths,neighbor_seeds
from AT3_CuRobo import Engine

class SearchTests(unittest.TestCase):
    def test_roll_grid_matches_existing_range(self):
        self.assertEqual(len(allowed_rolls(180,15,24)),24)
        self.assertEqual(allowed_rolls(25,15,24),[0.,15.,-15.,25.,-25.])
        self.assertEqual(allowed_rolls(0,15,24),[0.])
        self.assertIn(90.,allowed_rolls(180,15,24))
        self.assertNotIn(-180.,allowed_rolls(180,15,24))
    def test_adaptive_continuity_and_missing_rows(self):
        q=np.zeros((3,2,7));q[:,1]=1; q[1,1]=.1;q[2,0]=.2
        good=np.array([[1,0],[0,1],[1,0]],bool)
        a=np.broadcast_to([0.,90.],good.shape)
        paths,d=graph_paths(q,good,a,np.zeros(7),max_paths=2)
        self.assertEqual(d["longest_prefix"],3)
        np.testing.assert_allclose(paths[0][1],[0.,90.,0.])
        good[1]=False
        paths,d=graph_paths(q,good,a,np.zeros(7))
        self.assertFalse(paths);self.assertEqual(d["missing_rows"],[2])
    def test_joint_jump_never_bridged(self):
        q=np.zeros((2,1,7));q[1]=.3
        paths,d=graph_paths(q,np.ones((2,1),bool),np.zeros((2,1)),np.zeros(7))
        self.assertFalse(paths);self.assertEqual(d["longest_prefix"],1)
    def test_neighbor_seeds_preserve_direction(self):
        q=np.zeros((3,1,7));q[0]=.1;q[1]=.2;q[2]=.3
        valid=np.ones((3,1),bool);start=np.zeros(7)
        np.testing.assert_allclose(neighbor_seeds(q,valid,start)[:,0],[0,.1,.2])
        np.testing.assert_allclose(neighbor_seeds(q,valid,start,reverse=True)[:,0],[.2,.3,0])
    def test_exact_search_reseeds_from_adjacent_ik_on_discontinuity(self):
        engine=Engine.__new__(Engine)
        q=np.zeros((3,16,7));q[1]=.4;q[2]=.2
        good=np.zeros((3,16),bool);good[:,0]=True
        repaired=q.copy();repaired[1]=.1
        engine.solve=Mock(side_effect=[(q,good),(repaired,good),(repaired,good)])
        info=engine.search(dict(positions=[[0,0,0],[.01,0,0],[.02,0,0]],
            orientations=[np.eye(3).tolist()]*3,rolls=[0.],start=np.zeros(7).tolist()))
        self.assertEqual(engine.solve.call_count,3)
        self.assertEqual(engine.solve.call_args_list[1].kwargs["seed"].shape,(3,7))
        self.assertTrue(info["candidates"])
    def test_all_rolls_batched_and_seeded(self):
        engine=Engine.__new__(Engine)
        def solve(p,r,seeds,seed):
            n=len(p)
            q=np.broadcast_to(np.asarray(seed),(n,seeds,7)).copy()
            q[:,:,0]+=p[:,0,None]
            good=np.zeros((n,seeds),bool)
            # only 90° has IK, all others fail
            good[:,0]=(np.abs(r[:,1,0]-1)<1e-5)
            return q,good
        engine.solve=Mock(side_effect=solve)
        info=engine.search(dict(positions=[[0,0,0],[.01,0,0]],orientations=[np.eye(3).tolist()]*2,
            rolls=[0.,45.,90.],start=np.zeros(7).tolist()))
        self.assertEqual(engine.solve.call_count,1)
        self.assertEqual(engine.solve.call_args.kwargs["seeds"],16)
        self.assertEqual(info["candidates"][0]["rolls"],[90.,90.])
        self.assertEqual(info["diagnostics"][0]["ik_rows"],0)
        self.assertEqual(info["diagnostics"][2]["ik_rows"],2)

if __name__=="__main__":unittest.main()
