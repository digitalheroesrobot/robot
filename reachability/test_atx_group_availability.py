"""Headless graph data tests for ATX results; no ROS or Qt dependencies."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.atx_group_availability import group_availability


def station(i,checked,passed,bound):
    return dict(index=i,checked_ids=checked,solutions=[dict(pose_index=j) for j in passed],
                reach_bound_count=bound)


class GroupAvailabilityTests(unittest.TestCase):
    def test_disjoint_full_ranges_and_partial_samples(self):
        result=dict(world_x_m=[0.,.25,.5,.75,1.,1.25],poses=[dict(group_id=g) for g in [1,1,2]],
            selected_group_ids=[1,2,3],
            reach_bound_counts=[2,3,3,3,3,0],
            reach_bound_x_m=[[0.,1.],[0.,1.],[.25,1.]],
            stations=[station(0,[0,1],[0,1],2),station(1,[0,2],[0,2],3),
                      station(3,[0,1,2],[0,1],3),station(4,[0,1,2],[0,1,2],3),
                      station(5,[],[],0)])
        data=group_availability(result)
        self.assertEqual(data[1]["fully_available_x_m"],[[0.,0.],[.75,1.]])
        self.assertEqual(data[1]["rows"][1]["state"],"partial")
        self.assertEqual(data[1]["rows"][1]["percent"],50.)
        self.assertEqual(data[1]["rows"][2]["state"],"untested")
        self.assertEqual(data[2]["rows"][0]["outside_bound"],1)
        self.assertEqual(data[2]["fully_available_x_m"],[[.25,.25],[1.,1.]])
        self.assertEqual(data[1]["rows"][5]["state"],"complete")
        self.assertEqual(data[1]["rows"][5]["percent"],0.)
        self.assertEqual(data[3]["fully_available_x_m"],[])
        self.assertEqual(data[3]["rows"],[])
    def test_old_report_is_conservative(self):
        result=dict(world_x_m=[0.,1.],poses=[dict(group_id=1),dict(group_id=2)],
            reach_bound_counts=[1,2],stations=[station(0,[0],[0],1),station(1,[0],[0],2)])
        data=group_availability(result)
        self.assertEqual(data[2]["rows"][0]["outside_bound"],1)
        self.assertEqual(data[2]["rows"][1]["state"],"untested")
        self.assertEqual(data[1]["fully_available_x_m"],[[0.,1.]])
        self.assertEqual(data[1]["best_x_m"],[0.,1.])


if __name__=="__main__": unittest.main()
