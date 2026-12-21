"""Offline tests of cuRobo integration contracts, not a CUDA simulation."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from AT3_CuRobo import BASE,TIP,JOINTS,chain_urdf,best_connected,wxyz
from AT3_Proposal import exact_path,try_proposal
from Axial_IK import AxialIK
from test_axial_ik import make_model
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.at3_curobo import Session,interpreter


def fixture():
    model=make_model()
    root=ET.Element("robot",name="test_robot")
    parent=BASE;ET.SubElement(root,"link",name=parent)
    for i,(xyz,r,index,axis) in enumerate(model.chain):
        child=TIP if i==len(model.chain)-1 else f"link{i}"
        ET.SubElement(root,"link",name=child)
        name=f"fixed{i}" if index is None else JOINTS[index]
        j=ET.SubElement(root,"joint",name=name,type="fixed" if index is None else "revolute")
        ET.SubElement(j,"parent",link=parent);ET.SubElement(j,"child",link=child)
        ET.SubElement(j,"origin",xyz=" ".join(map(str,xyz)),rpy=" ".join(map(str,Rotation.from_matrix(r).as_euler("xyz"))))
        if index is not None:
            ET.SubElement(j,"axis",xyz=" ".join(map(str,axis)))
            ET.SubElement(j,"limit",lower="-2",upper="2",effort="10",velocity="2")
        parent=child
    desc=ET.tostring(root,encoding="unicode")
    return desc,AxialIK(desc,BASE,TIP,JOINTS)


class Tests(unittest.TestCase):
    def setUp(self):
        self.model=make_model()
        self.q=np.array([-.2,-.5,.2,.7,.1,.1,.2])
        self.hints={};self.targets=[]
        for i,q in enumerate([self.q,self.q+np.array([.001,0,0,0,0,0,0])],1):
            p,r,*_=self.model.fk(q)
            x,y,z=p;qx,qy,qz,qw=Rotation.from_matrix(r).as_quat()
            self.targets.append(SimpleNamespace(row_index=i,x=x,y=y,z=z,qx=qx,qy=qy,qz=qz,qw=qw))
            self.hints[str(i)]=q.tolist()

    def test_chain_and_wxyz(self):
        desc,m=fixture()
        trimmed=chain_urdf(desc)
        n=AxialIK(trimmed,BASE,TIP,JOINTS)
        np.testing.assert_allclose(n.fk(self.q)[0],m.fk(self.q)[0])
        np.testing.assert_allclose(wxyz(np.eye(3)),[1,0,0,0])
        with self.assertRaises(ValueError):chain_urdf(desc,joints=JOINTS[::-1])

    def test_connected_ladder(self):
        q=np.zeros((3,2,7));q[:,1]=1.;q[1,0]=.1;q[2,0]=.2
        ok=np.ones((3,2),bool)
        np.testing.assert_allclose(best_connected(q,ok,np.zeros(7)),q[:,0])
        ok[1]=False
        self.assertIsNone(best_connected(q,ok,np.zeros(7)))
        ok[1,1]=True;ok[2,1]=False
        self.assertIsNone(best_connected(q,ok,np.zeros(7)))

    def test_exact_path_rejects_wrong_fk_and_bounds_and_jump(self):
        self.assertIsNotNone(exact_path(self.model,self.targets,self.hints,.26))
        bad={**self.hints,"2":[9]*7}
        self.assertIsNone(exact_path(self.model,self.targets,bad,.26))
        bad={**self.hints,"2":self.q.tolist()}
        # position difference larger than tolerance
        self.assertIsNone(exact_path(self.model,self.targets,bad,.26))
        self.assertIsNone(exact_path(self.model,self.targets,self.hints,.0001))

    def test_gpu_proposal_needs_original_geometry_and_dynamics(self):
        n=Mock(axial_model=self.model,MAX_CARTESIAN_JUMP_RAD=.26)
        n._fixed_x_timing_profile={"old":1}
        n.sampled_axial_stroke.return_value=None
        self.assertIsNone(try_proposal(n,None,self.targets,self.hints))
        n.fixed_x_preflight.assert_not_called()
        result=(1,2,3,"AXIAL_GRAPH_SAMPLED_COMPLETE")
        n.sampled_axial_stroke.return_value=result
        n.fixed_x_preflight.return_value=(result,result[3],"collision")
        self.assertIsNone(try_proposal(n,None,self.targets,self.hints))
        self.assertEqual(n._fixed_x_timing_profile,{"old":1})
        n.fixed_x_preflight.return_value=(result,result[3],None)
        with patch("Painting_Plan.capture_section",return_value={}) as capture:
            self.assertEqual(try_proposal(n,None,self.targets,self.hints),(result,result[3]))
            capture.assert_called_once()
        n.sampled_axial_stroke.assert_called_with(None,self.targets,unittest.mock.ANY,source_knots=True)

    def test_cpu_mode_ignores_gpu_environment(self):
        with patch.dict(os.environ,{"OPENARMX_COMPUTE_BACKEND":"cpu","OPENARMX_CUROBO_PYTHON":sys.executable}):
            self.assertIsNone(interpreter(Path(__file__).parent))
        with patch.dict(os.environ,{"OPENARMX_COMPUTE_BACKEND":"auto","OPENARMX_CUROBO":"0","OPENARMX_CUROBO_PYTHON":sys.executable}):
            self.assertIsNone(interpreter(Path(__file__).parent))

    def test_rank_never_discards_x(self):
        s=Mock(spec=Session);s.log=Mock()
        s.request.return_value=dict(counts=[0,1,1],seconds=.1)
        xs=[.1,.3,.2]
        ranked,info=Session.rank(s,np.zeros((2,3)),np.stack([np.eye(3)]*2),xs,0.,np.array([1.,0.,0.]),[])
        self.assertEqual(ranked,[.3,.2,.1]);self.assertEqual(info["ranked"],3)
        s.request.return_value=dict(counts=[0],seconds=.1)
        with self.assertRaises(ValueError):
            Session.rank(s,np.zeros((2,3)),np.stack([np.eye(3)]*2),xs,0.,np.array([1.,0.,0.]),[])

    def test_proposal_preserves_stroke_boundaries(self):
        s=Mock(spec=Session);s.log=Mock()
        s.request.return_value=dict(joints=np.zeros((2,7)).tolist(),seconds=.1,method="IK")
        rows=[dict(group_id=1,stroke_id=i) for i in [1,1,2,2]]
        hints=Session.propose(s,rows,np.zeros((4,3)),np.stack([np.eye(3)]*4),np.eye(4))
        self.assertEqual(list(hints),["1","2","3","4"]);self.assertEqual(s.request.call_count,2)
        s.request.return_value=dict(joints=None,seconds=.1,method="IK")
        self.assertIsNone(Session.propose(s,rows,np.zeros((4,3)),np.stack([np.eye(3)]*4),np.eye(4)))


if __name__=="__main__":unittest.main()
