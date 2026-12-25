"""Offline group-specific coordinate and export simulation."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from core.confirmed_world_x import confirmed_choices,confirm_strokes,confirmed_x,export_group_jobs,group_records,FIELD,BATCH
from core.standard_waypoints import route_records
from core.standard_drafts import draft_route_records,expand_standard_drafts
from core.trajectory_x_search import ordered_groups


class ConfirmedWorldXTest(unittest.TestCase):
    def test_choices_and_draft_expansion(self):
        strokes=[dict(surface_group_id=g,patch_id=g,points=[
            dict(nozzle=np.array([i,0.,50.]),surface=np.array([i,0.,0.]),
                 normal=np.array([0.,0.,1.]),face=0,quat=np.array([1.,0.,0.,0.]))
            for i in range(3)]) for g in (1,2)]
        result=dict(world_x_groups={"1":{"world_x_m":.5},"2":{"world_x_m":.7}},
                    world_x_candidate_archive={"groups":{"1":{"positions_m":[.5,.6]},"2":{"positions_m":[.7]}}})
        choices=confirmed_choices(result,strokes)
        self.assertEqual(choices,{"1":[.5,.6],"2":[.7]})
        confirm_strokes(strokes,{"1":.6,"2":.7})
        dense=route_records(strokes,1.,np.eye(4),150.)
        self.assertEqual([confirmed_x(r,0.) for r in ordered_groups(dense).values()],[.6,.7])
        drafts=draft_route_records(strokes,1.,np.eye(4),150.,5.)
        expanded=expand_standard_drafts(drafts,1.,np.eye(4),5.)
        self.assertEqual([confirmed_x(r,0.) for r in ordered_groups(expanded).values()],[.6,.7])
        self.assertEqual(len({r[BATCH] for r in expanded}),1)

    def test_export_separate_corrected_world_x_with_existing_writer(self):
        groups=[]
        rmat=Rotation.from_euler("z",.3).as_matrix()
        for index,x in enumerate((.45,.65),1):
            transform=np.eye(4); transform[:3,:3]=rmat
            transform[:3,3]=rmat@np.array([x,.2,.3])
            rows=[dict(group_id=index,stroke_id=index-1,spray_on=True,
                       surface_point_source="PICKED_SURFACE",nozzle_point_product=[0,0,0],
                       quaternion_product_xyzw=[0,0,0,1],_repeat_count=1) for i in range(2)]
            report={"results":[dict(index=i,status="PASS",group_id=1,product_position_source_units=[i*5,0,50],
                         product_quaternion_xyzw=[0,0,0,1]) for i in range(2)]}
            corrected=group_records(rows,report)
            poses=[list(rmat@(np.array([i*5,0,50])*.001)+transform[:3,3])+list(Rotation.from_matrix(rmat).as_quat()) for i in range(2)]
            plan=dict(status="JOINT_GEOMETRY_ONLY",robot="robot1",world_x_m=x,painting_speed_mm_s=150.,
                      joint_names=[f"openarmx_left_joint{i}" for i in range(1,8)],sections=[
                         dict(section=1,source_rows=[1,2],poses=poses,segments=[dict(kind="paint",positions=[[0.]*7,[.01]*7])])])
            groups.append(dict(selected_x_m=x,validated_job=dict(plan=plan,records=corrected,robot_product_transform=transform.tolist())))
        with tempfile.TemporaryDirectory() as directory:
            dest=export_group_jobs(directory,dict(groups=groups),"mm",150.)
            files=sorted(dest.glob("*.csv"))
            self.assertEqual(len(files),2)
            for actual,g in zip(files,groups):
                meta=json.loads(Path(str(actual)+".plan.json").read_text())
                self.assertEqual(meta["world_x_m"],g["selected_x_m"])
                self.assertEqual(meta["robot_product_transform"],g["validated_job"]["robot_product_transform"])
                with actual.open() as f:
                    rows=list(csv.DictReader(f))
                np.testing.assert_allclose([float(rows[0][k]) for k in ("x","y","z")],
                                           g["validated_job"]["plan"]["sections"][0]["poses"][0][:3])
                self.assertTrue(Path(str(actual)+".joints.json").is_file())
            with self.assertRaises(ValueError):
                export_group_jobs(directory,dict(groups=[groups[0],{}]),"mm",150.)
            self.assertEqual(len(list(Path(directory).iterdir())),1)
