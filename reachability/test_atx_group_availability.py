"""Headless graph data tests for ATX results; no ROS or Qt dependencies."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.atx_group_availability import group_availability,catalogue_filename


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
    def test_catalogue_filename_uses_available_range_not_scan_range(self):
        result=dict(world_x_m=[0.,.405,.45,.5,.6],poses=[dict(group_id=1),dict(group_id=1)],
            reach_bound_counts=[2]*5,stations=[station(0,[0,1],[0],2),
                *[station(i,[0,1],[0,1],2) for i in (1,2,3)],station(4,[0,1],[0],2)])
        self.assertEqual(catalogue_filename(result),"robot1_group1_0.405_0.5.json")
    def test_filename_partial_peaks_do_not_bridge_unknown_gap(self):
        result=dict(world_x_m=[.1,.2,.3,.4,.5],poses=[dict(group_id=1),dict(group_id=1)],
            reach_bound_counts=[2]*5,stations=[station(i,[0],[0],2) for i in (0,2,3)],
            selected_group_ids=[1,7])
        self.assertEqual(catalogue_filename(result),"robot1_group1_0.3_0.4__group7_unavailable.json")
    def test_multiple_groups_and_no_passes(self):
        result=dict(world_x_m=[0.,.405,.5],poses=[dict(group_id=9),dict(group_id=2)],
            reach_bound_counts=[2]*3,stations=[station(0,[0,1],[0],2),station(1,[0,1],[0,1],2),
                station(2,[0,1],[1],2)],selected_group_ids=[9,2])
        self.assertEqual(catalogue_filename(result),"robot1_group2_0.405_0.5__group9_0_0.405.json")
        result["stations"]=[]
        self.assertEqual(catalogue_filename(result),"robot1_group2_unavailable__group9_unavailable.json")
    def test_old_report_is_conservative(self):
        result=dict(world_x_m=[0.,1.],poses=[dict(group_id=1),dict(group_id=2)],
            reach_bound_counts=[1,2],stations=[station(0,[0],[0],1),station(1,[0],[0],2)])
        data=group_availability(result)
        self.assertEqual(data[2]["rows"][0]["outside_bound"],1)
        self.assertEqual(data[2]["rows"][1]["state"],"untested")
        self.assertEqual(data[1]["fully_available_x_m"],[[0.,1.]])
        self.assertEqual(data[1]["best_x_m"],[0.,1.])


if __name__=="__main__": unittest.main()
