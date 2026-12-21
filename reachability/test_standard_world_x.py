"""Headless simulation of per-group X optimization and unchanged scalar geometry filter."""
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from Compute_Backend import ComputeBackend
from test_compute_backend import backend as emulated_gpu
from benchmark_compute_backend import fixture
from Standard_Workspace import standard_geometry_diagnostics, screen
from Standard_World_X import optimize_group_x, search_grid, _scores, verify_coverage_trace
from World_X_Search import hand_reach_bound

def point(x,y=0,z=0):
    return dict(nozzle=[x,y,z],surface=[x,y,z+50.],quat=[0.,0.,0.,1.])

def stroke(gid,points,pattern="linear"):
    return dict(surface_group_id=gid,patch_id=gid,points=points,pattern=pattern)

def settings(lo=-2.,hi=2.,step=5.):
    return dict(workspace_x_min_m=lo,workspace_x_max_m=hi,workspace_x_resolution_mm=step)

class TestStandardWorldX(unittest.TestCase):
    def test_independent_group_optima_and_cpu_gpu_parity(self):
        model,_=fixture()
        strokes=[stroke(1,[point(-1500),point(-1510)]*20),
                 stroke(2,[point(1500),point(1510)]*20),
                 stroke(3,[point(9000),point(9010)])]
        product=np.eye(4); robot=np.eye(4)
        cpu=ComputeBackend("cpu",log=lambda _:None)
        gpu=emulated_gpu()
        a=optimize_group_x(model,strokes,product,robot,settings(),backend=cpu)
        b=optimize_group_x(model,strokes,product,robot,settings(),backend=gpu)
        for gid in a:
            self.assertEqual({k:v for k,v in a[gid].items() if k!="gpu_batches"},
                             {k:v for k,v in b[gid].items() if k!="gpu_batches"})
        self.assertGreater(gpu.gpu_calls,0)
        self.assertEqual(a["1"]["percent"],100)
        self.assertEqual(a["2"]["percent"],100)
        self.assertGreater(a["1"]["world_x_m"],0)
        self.assertLess(a["2"]["world_x_m"],0)
        self.assertEqual(a["3"]["percent"],0)
        self.assertEqual(a["3"]["world_x_m"],0)

    def test_matches_scalar_exhaustive_search_rotated_frames(self):
        model,rng=fixture()
        product=np.eye(4); product[:3,:3]=Rotation.from_euler("xyz",[.3,-.1,.2]).as_matrix()
        product[:3,3]=[.17,.1,.2]
        robot=np.eye(4); robot[:3,:3]=Rotation.from_euler("z",.7).as_matrix()
        robot[:3,3]=[.2,-.1,.05]
        strokes=[stroke(7,[point(x,y,20) for x,y in rng.uniform(-800,800,(18,2))]),
                 stroke(7,[point(x,100,30) for x in (100,200,300)],"internal_ring")]
        bounds=settings(-.6,.7,37.)
        expected=None
        reach=hand_reach_bound(model)
        points=[p for s in strokes for p in s["points"]]
        for x in search_grid(-.6,.7,37.,.17):
            pose=product.copy(); pose[0,3]=x
            transform=np.linalg.inv(robot)@pose
            mask=np.array([[not standard_geometry_diagnostics(p,transform,reach,25.)["outside"] for p in points]])
            raw,retained=_scores(mask,strokes)
            key=(int(raw[0]),int(retained[0]),-abs(x-.17),-x)
            if expected is None or key>expected[0]: expected=(key,x)
        got=optimize_group_x(model,strokes,product,robot,bounds,backend=ComputeBackend("cpu"),tilt_deg=25.)["7"]
        self.assertEqual(got["world_x_m"],expected[1])
        self.assertEqual(got["geometric_count"],expected[0][0])
        self.assertEqual(got["retained_count"],expected[0][1])
        self.assertLess(got["percent"],100.)

    def test_screen_uses_selected_pose_and_original_geometry(self):
        model,_=fixture()
        strokes=[stroke(1,[point(-1500),point(-1510)]),stroke(2,[point(1500),point(1510)])]
        product=np.eye(4); robots={"robot1":np.eye(4)}
        groups=optimize_group_x(model,strokes,product,robots["robot1"],settings(),backend=ComputeBackend("cpu"))
        original=product.copy()
        captured=[]
        def solve(m,p,r,seed,stop):
            captured.append(p.copy()); return (seed,0.,0.,0.)
        with patch("Standard_Workspace.fast_axial_solve",side_effect=solve):
            result=screen(model,strokes,product,robots,geometry_filter=True,group_x=groups)
        self.assertEqual(result["robot1"],[["IK_CANDIDATE"]*2]*2)
        self.assertAlmostEqual(captured[0][0],-1.5+groups["1"]["world_x_m"])
        self.assertAlmostEqual(captured[2][0],1.5+groups["2"]["world_x_m"])
        np.testing.assert_array_equal(product,original)

    def test_continuous_retention_does_not_credit_isolated_or_partial_bores(self):
        strokes=[stroke(1,[point(0)]*4),stroke(1,[point(0)]*3,"internal_ring")]
        raw,retained=_scores(np.array([[1,0,1,1,1,1,0],[1,1,1,1,1,1,1]],bool),strokes)
        np.testing.assert_array_equal(raw,[5,7])
        np.testing.assert_array_equal(retained,[2,7])

    def test_generation_integrates_search_response_and_draft_metadata(self):
        import sys
        import tempfile
        import threading
        from pathlib import Path
        from test_standard_waypoints import V,F,PROFILE
        from core.standard_waypoints import generate_and_screen
        from core.standard_drafts import draft_route_records,expand_standard_drafts
        try: import vtkmodules
        except ImportError: self.skipTest("VTK unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            child=Path(tmp)/"Standard_Workspace.py"
            child.write_text(
                "import sys,json\n"
                "r=json.load(open(sys.argv[1]))\n"
                "assert r['world_x_search']['workspace_x_min_m']==-2.\n"
                "assert all(s['surface_group_id']==9 for s in r['strokes'])\n"
                "n=sum(len(s['points']) for s in r['strokes'])\n"
                "curve=[[i*.005,100. if i==50 else 0.,100. if i==50 else 0.,100. if i==50 else 0.,i==50] for i in range(-400,401)]\n"
                "import os\n"
                "fail=os.environ.get('MOCK_STATIC_FAIL')=='1'\n"
                "accepted=[dict(stroke_index=i,method='CARTESIAN_COMPLETE',poses=[p['nozzle']+p['quat'] for p in s['points']]) for i,s in enumerate(r['strokes'])]\n"
                "result={'static_groups':{'9':[] if fail else [dict(x=.25,finished=True,strokes=accepted)]},"
                "'static_error':'Mock MoveIt unavailable' if fail else None,"
                "'world_x_groups':{'9':dict(world_x_m=.25,total=n,geometric_count=n,retained_count=n,"
                "percent=100.,retained_percent=100.,tested_positions=801,gpu_batches=0,search_complete=True,"
                "grid_positions=801,search_min_x_m=-2.,search_max_x_m=2.,search_step_mm=5.,reference_x_m=0.,"
                "search_best_coverage_percent=100.,search_best_complete=True,generated_surface_ceiling_percent=100.,"
                "generated_surface_ceiling_complete=True,coverage_curve=curve)}}\n"
                "json.dump(result,open(sys.argv[2],'w'))\n")
            def command(_self,args): return [sys.executable,*args[1:]]
            with patch("core.robot1_reachability_runtime.Robot1ReachabilityRuntime.sourced_command",command):
                result=generate_and_screen(V,F,[1,1],[1,1],[1],PROFILE,20.,
                    np.eye(4),{"robot1":np.eye(4)},tmp,threading.Event(),
                    surface_groups={1:9},world_x_search=settings())
                with patch.dict("os.environ",{"MOCK_STATIC_FAIL":"1"}):
                    blocked=generate_and_screen(V,F,[1,1],[1,1],[1],PROFILE,20.,
                        np.eye(4),{"robot1":np.eye(4)},tmp,threading.Event(),
                        surface_groups={1:9},world_x_search=settings())
        self.assertEqual(blocked["strokes"],[])
        self.assertEqual(blocked["screen"],{"robot1":[]})
        self.assertTrue(blocked["recovery_strokes"])
        recovery=draft_route_records(blocked["recovery_strokes"],1.,np.eye(4),150.,20.)
        recovery_dense=expand_standard_drafts(recovery,1.,np.eye(4),20.)
        self.assertEqual(len(recovery_dense),sum(len(s["points"]) for s in blocked["recovery_strokes"]))
        self.assertTrue(all("recommended_world_x_m" not in s and "static_path_method" not in s
                            for s in blocked["recovery_strokes"]))
        self.assertTrue(all("_standard_recommended_world_x_m" not in r for r in recovery_dense))
        self.assertIsNone(blocked["world_x_groups"]["9"]["world_x_m"])
        self.assertEqual(blocked["static_error"],"Mock MoveIt unavailable")
        self.assertEqual(blocked["world_x_groups"]["9"]["coverage_percent"],0.)
        self.assertEqual(result["world_x_groups"]["9"]["world_x_m"],.25)
        self.assertTrue(all(g and all(x=="STATIC_PATH_VALIDATED" for x in g) for g in result["screen"]["robot1"]))
        self.assertTrue(all(s["recommended_world_x_m"]==.25 for s in result["strokes"]))
        records=draft_route_records(result["strokes"],1.,np.eye(4),150.,20.)
        dense=expand_standard_drafts(records,1.,np.eye(4),20.)
        self.assertTrue(all(r["_standard_recommended_world_x_m"]==.25 for r in dense))
        # Recommendations never silently change the static product transform.
        for r in dense:
            np.testing.assert_array_equal(r["nozzle_point_product"],r["nozzle_point_world"])

    def test_full_waypoint_reach_does_not_mean_complete_surface(self):
        from scipy.sparse import csr_matrix
        from core.standard_x_coverage import coverage_text
        model,_=fixture()
        strokes=[stroke(2,[point(-1500),point(-1510)])]
        index={"2":(csr_matrix([[1,0]],dtype=np.uint8),np.array([1.,3.]))}
        result=optimize_group_x(model,strokes,np.eye(4),np.eye(4),settings(),
                                backend=ComputeBackend("cpu"),coverage_index=index)["2"]
        self.assertEqual(result["percent"],100.)
        self.assertEqual(result["coverage_percent"],25.)
        self.assertFalse(result["all_surface_samples_covered"])
        self.assertEqual(result["tested_positions"],len(search_grid(-2,2,5,0)))
        self.assertEqual(result["generated_surface_ceiling_percent"],25.)
        verify_coverage_trace(result,settings(),0.)
        self.assertEqual(coverage_text(99.999999,False),"99.99%")

    def test_area_priority_over_waypoint_count(self):
        from scipy.sparse import csr_matrix
        model,_=fixture()
        strokes=[stroke(1,[point(-1500),point(-1510)]*20),
                 stroke(1,[point(1500),point(1510)])]
        hits=np.zeros((40,3),np.uint8)
        hits[:39,0]=1; hits[39,1:]=1
        index={"1":(csr_matrix(hits),np.array([1.,3.,3.]))}
        for backend in (ComputeBackend("cpu"),emulated_gpu()):
            result=optimize_group_x(model,strokes,np.eye(4),np.eye(4),settings(),
                                    backend=backend,coverage_index=index)["1"]
            self.assertLess(result["world_x_m"],0.)
            self.assertAlmostEqual(result["coverage_percent"],600./7.)
            self.assertLess(result["percent"],10.)

    def test_full_area_search_chooses_nearest_x_and_grid_both_directions(self):
        from scipy.sparse import csr_matrix
        model,_=fixture()
        strokes=[stroke(1,[point(0),point(10)])]
        index={"1":(csr_matrix([[1,1]],dtype=np.uint8),np.array([1.,3.]))}
        grid=search_grid(-.3,.4,50.,.02)
        self.assertAlmostEqual(grid[0],.02)
        self.assertTrue(np.any(grid<.02) and np.any(grid>.02))
        result=optimize_group_x(model,strokes,np.eye(4),np.eye(4),settings(),
                                backend=ComputeBackend("cpu"),coverage_index=index)["1"]
        self.assertEqual(result["world_x_m"],0.)
        self.assertTrue(result["all_surface_samples_covered"])
        self.assertEqual(result["tested_positions"],len(search_grid(-2,2,5,0)))
        verify_coverage_trace(result,settings(),0.)

    def test_graph_exhausts_both_directions_and_finds_better_x_far_from_current(self):
        from scipy.sparse import csr_matrix
        import copy
        model,_=fixture()
        product=np.eye(4); product[0,3]=5.9
        robot=np.eye(4); robot[0,3]=4.5
        strokes=[stroke(2,[point(0),point(10)])]
        bounds=settings(4.,6.,10.)
        index={"2":(csr_matrix([[1,0]],dtype=np.uint8),np.array([89.,11.]))}
        a=optimize_group_x(model,strokes,product,robot,bounds,
                          backend=ComputeBackend("cpu"),coverage_index=index)["2"]
        b=optimize_group_x(model,strokes,product,robot,bounds,
                          backend=emulated_gpu(),coverage_index=index)["2"]
        self.assertEqual(a["coverage_curve"],b["coverage_curve"])
        self.assertLess(a["world_x_m"],5.9)
        self.assertEqual(a["coverage_percent"],89.)
        verify_coverage_trace(a,bounds,5.9)
        rows=a["coverage_curve"]
        self.assertEqual(rows[0][0],4.)
        self.assertEqual(rows[-1][0],6.)
        for x in (4.,5.,5.9):
            self.assertTrue(any(abs(row[0]-x)<1e-9 for row in rows))
        self.assertEqual(len(rows),a["grid_positions"])
        for mutate in (lambda v:v["coverage_curve"].pop(),
                       lambda v:v["coverage_curve"].__setitem__(0,v["coverage_curve"][1]),
                       lambda v:v.__setitem__("world_x_m",6.)):
            broken=copy.deepcopy(a); mutate(broken)
            with self.assertRaises(ValueError): verify_coverage_trace(broken,bounds,5.9)

    def test_gpu_failure_and_cancel(self):
        model,_=fixture()
        strokes=[stroke(1,[point(-1500),point(-1510)]*20)]
        b=emulated_gpu()
        with patch("Standard_World_X._mask",side_effect=lambda xp,*args: (_ for _ in ()).throw(RuntimeError("CUDA failure")) if xp is not np else original(xp,*args)):
            result=optimize_group_x(model,strokes,np.eye(4),np.eye(4),settings(),backend=b)
        self.assertEqual(result["1"]["percent"],100.)
        self.assertEqual(b.name,"CPU")
        def stop(): raise InterruptedError("cancel")
        with self.assertRaises(InterruptedError):
            optimize_group_x(model,strokes,np.eye(4),np.eye(4),settings(),backend=b,stop=stop)

from Standard_World_X import _mask as original
