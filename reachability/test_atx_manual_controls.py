"""Manual ATX reuses saved controls without automatic generation."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
from core.trajectory_x_pose import manual_controls,manual_group_records
from core.atx_route_draft import select_sampled_groups,sparse_group_records,finish_sparse_groups
from core.atx_catalogue import context_signature
from test_atx_anchor_recovery import fixture

class ManualTests(unittest.TestCase):
    def setUp(self):
        self.catalogue,self.mesh=fixture()
        self.profile=dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=50.)
        self.rows=[dict(group_id=1,face_index=p["face"],
            nozzle_point_product=p["nozzle_mm"],surface_point_product=p["surface_mm"],
            quaternion_product_xyzw=p["quat_xyzw"],_is_control_point=True)
            for p in self.catalogue["poses"]]
    def controls(self,rows):
        return manual_controls(rows,1.,*self.mesh,self.profile,5.,45.,lambda:None)
    def test_group_save_raw_controls_before_finish(self):
        raw=[dict(cell_id=r["face_index"],local=r) for r in self.rows]
        raw.insert(1,dict(_stroke_break=True))
        def local(p):
            r=p["local"]
            return dict(nozzle_point=r["nozzle_point_product"],surface_point=r["surface_point_product"],
                        quaternion_xyzw=r["quaternion_product_xyzw"])
        records=manual_group_records(raw,1,local)
        self.assertEqual(len(records),len(self.rows))
        self.assertEqual(self.controls(records),self.controls(self.rows))
        self.assertTrue(raw[1]["_stroke_break"])
    def test_exact_controls_preserved_and_no_auto_generation(self):
        dense=dict(self.rows[0],_is_control_point=False,nozzle_point_product=[999.,999.,999.])
        poses=self.controls([self.rows[0],dense,*self.rows[1:]])
        self.assertEqual(len(poses),4)
        for actual,original in zip(poses,self.catalogue["poses"]):
            self.assertEqual(actual["nozzle_mm"],original["nozzle_mm"])
            self.assertEqual(actual["quat_xyzw"],original["quat_xyzw"])
        c=dict(self.catalogue,manual_controls=True,poses=poses)
        route=select_sampled_groups(c)["groups"][0]
        self.assertTrue(route["manual_controls"])
        sig=context_signature(*self.mesh,self.profile,5.,45.)
        records=sparse_group_records(route,1.,np.eye(4),150.,sig)
        with patch("core.standard_waypoints.generate_standard_geometry",side_effect=AssertionError("manual must not generate")):
            out=finish_sparse_groups(records,*self.mesh,self.profile,5.,45.,1.,np.eye(4),.03,30.,300.)
        self.assertGreater(len(out),len(poses))
        for p in poses:
            self.assertTrue(any(np.allclose(r["nozzle_point_product"],p["nozzle_mm"]) for r in out))
    def test_reject_nonpaintable_or_modified_control(self):
        for changes in (dict(face_index=-1),dict(surface_point_product=[999.,0.,0.])):
            rows=copy.deepcopy(self.rows);rows[0].update(changes)
            with self.assertRaises(ValueError):self.controls(rows)
if __name__=="__main__":unittest.main()
