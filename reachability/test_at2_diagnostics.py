import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace as N

import numpy as np
from AT2_Diagnostics import save_failure
from Waypoint_Alternatives import SurfaceConstraint
from Painting_Dynamics import project_strict_bore_knots
from Painting_Timing import PlanRejected


class Model:
    names=list("abcdefg")
    lower=np.full(7,-2.)
    upper=np.full(7,2.)
    chain=[(np.zeros(3),np.eye(3),None,None)]
    def fk(self,q):
        return q[:3],np.eye(3),None,None
    def solve(self,p,r,seed,**kwargs):
        q=seed.copy()
        q[:3]=p
        return q,0.,0.,0.


class AT2DiagnosticsTests(unittest.TestCase):
    def test_private_archive(self):
        node=N(args=N(orientation_limit_deg=180.,fixed_x_max_tilt_deg=45.),
               world_x_context=N(current_x=.725,direction=(0.,-1.,0.)),fixed_x_internal_rows={1},
               fixed_x_side_windows={1:6.1666666667},fixed_x_route_methods={1:"SIDE_SURFACE"},
               alternative_constraints={1:SurfaceConstraint((0.,0.,.08),.05,.08,"PICKED_SURFACE")})
        p=[.1,.2,.3,0.,0.,0.,1.]
        target=N(row_index=1,group_id="3",**dict(zip("x y z qx qy qz qw".split(),p)))
        q=np.zeros((2,7))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(save_failure(node,[target],{"poses":[p],"segments":[{"positions":q}]},
                (Model(),np.ones(7),np.full(7,10.),np.full(7,np.inf)),q,None,.05,"FAST",
                "first","bore rejection","last",["detail"],directory=tmp))
            self.assertEqual(path.stat().st_mode & 0o777,0o600)
            with zipfile.ZipFile(path) as z:
                data=json.loads(z.read("failure.json"))
                self.assertEqual(set(z.namelist()),{"README.txt","failure.json"})
            self.assertEqual(data["world_x_m"],.725)
            self.assertEqual(data["jerk"],[None]*7)
            self.assertEqual(data["world_x_robot_direction"],[0.,-1.,0.])
            self.assertEqual(data["targets"][0]["side_window_s"],6.1666666667)
            self.assertEqual(data["targets"][0]["surface_constraint_detail"],
                dict(tool_offset_m=[0.,0.,.08],minimum_m=.05,maximum_m=.08,source="PICKED_SURFACE"))
            self.assertEqual(data["targets"][0]["group_id"],"3")
            self.assertTrue(data["targets"][0]["internal"])
            self.assertEqual(data["bore_detail"],"bore rejection")
            self.assertEqual(list(Path(tmp).iterdir()),[path])

    def test_reproject_without_relaxing_tcp(self):
        poses=np.array([[.1,.2,.3,0.,0.,0.,1.]])
        q=np.array([[.1000103,.2,.3,0.,0.,0.,0.]])
        projected=project_strict_bore_knots(Model(),poses,q)
        np.testing.assert_allclose(projected[0,:3],poses[0,:3],atol=1e-12)
        self.assertNotEqual(q[0,0],projected[0,0])

    def test_invalid_projection_still_rejected(self):
        model=Model()
        model.solve=lambda p,r,q,**kw:(q,0.,0.,0.)
        with self.assertRaisesRegex(PlanRejected,"violates original pose"):
            project_strict_bore_knots(model,[[.1,.2,.3,0.,0.,0.,1.]],
                                     [[.101,.2,.3,0.,0.,0.,0.]])


if __name__=="__main__":
    unittest.main()

