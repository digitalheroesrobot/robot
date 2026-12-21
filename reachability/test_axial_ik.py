"""Offline regression for axial IK, generated synthetic poses (not customer routes)."""
import math
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from Axial_IK import AxialIK


def make_model():
    xyz = ['0 0 .058','-.0205 0 .081','.02 0 .099','0 .031002 .14181',
           '0 -.0309 .126','.037426 0 .131','-.0375 0 0']
    axes = ['0 0 1','-1 0 0','0 0 1','0 1 0','0 0 1','1 0 0','0 -1 0']
    names = [f'j{i}' for i in range(1,8)]
    def fixed(n,p,c,x,r):
        return f'<joint name="{n}" type="fixed"><parent link="{p}"/><child link="{c}"/><origin xyz="{x}" rpy="{r}"/></joint>'
    urdf='<robot name="fixture">'+fixed('base','body','l0','0 .031 .735','-1.5708 0 0')
    for i in range(7):
        rpy = '-1.5708 0 0' if i==1 else '0 0 0'
        urdf += (f'<joint name="{names[i]}" type="revolute"><parent link="l{i}"/>'
                 f'<child link="l{i+1}"/><origin xyz="{xyz[i]}" rpy="{rpy}"/>'
                 f'<axis xyz="{axes[i]}"/><limit lower="-2" upper="2"/></joint>')
    urdf+=fixed('hand','l7','hand','0 0 .07','0 1.5707 0')+fixed('tcp','hand','tcp','0 0 .2','0 0 0')+'</robot>'
    return AxialIK(urdf,'body','tcp',names)


class AxialTests(unittest.TestCase):
    def setUp(self):
        self.m = make_model()
        self.q = np.array([-.2,-.5,.2,.7,.1,.1,.2])

    def test_jacobians_match_finite_difference(self):
        p,r,j,k = self.m.fk(self.q)
        for i in range(7):
            perturbed = self.q.copy(); perturbed[i]+=1e-7
            pp,rr,_,_=self.m.fk(perturbed)
            np.testing.assert_allclose(j[:,i],(pp-p)/1e-7,atol=1e-6)
            np.testing.assert_allclose(k[:,i],(rr[:,2]-r[:,2])/1e-7,atol=1e-6)

    def test_axis_only_solution_preserves_position_and_direction(self):
        p,r,_,_=self.m.fk(self.q)
        requested=r@Rotation.from_rotvec([0,0,math.radians(35)]).as_matrix()
        result=self.m.solve(p,requested,self.q+.02)
        self.assertIsNotNone(result)
        recovered,roll,ep,ea=result
        self.assertLess(ep,1e-5);self.assertLess(ea,1e-4)
        self.assertTrue(np.all(recovered>=self.m.lower) and np.all(recovered<=self.m.upper))
        self.assertAlmostEqual(roll,-35,delta=5)

    def test_solve_reuses_only_exact_iterate_and_still_checks_final_fk(self):
        p,r,_,_=self.m.fk(self.q)
        def solver(residual,seed,jac,**kwargs):
            residual(seed); jac(seed.copy())
            moved=seed.copy(); moved[0]+=1e-6
            residual(moved); jac(moved.copy())
            return SimpleNamespace(x=seed.copy())
        with patch("Axial_IK.least_squares",side_effect=solver):
            with patch.object(self.m,"fk",wraps=self.m.fk) as fk:
                self.assertIsNotNone(self.m.solve(p,r,self.q))
                self.assertEqual(fk.call_count,3) # two distinct iterates + final check

    def test_unreachable_point_not_accepted(self):
        self.assertIsNone(self.m.solve(np.array([10.,10.,10.]),np.eye(3),self.q))

    def test_sampled_geometry_rejects_wrong_cartesian_path(self):
        qs=[self.q,self.q+np.array([.003,0,0,0,0,0,0])]
        targets=[];path=[]
        for q in qs:
            p,r,_,_=self.m.fk(q)
            targets.append(SimpleNamespace(**dict(zip(['x','y','z','qx','qy','qz','qw'],[*p,*Rotation.from_matrix(r).as_quat()]))))
            path.append((q,0.,0.,0.))
        self.assertIsNotNone(self.m.checked_samples(targets,path))
        targets[1].x+=.01
        self.assertIsNone(self.m.checked_samples(targets,path))

    def test_shared_pose_samples_preserve_density_and_reject_invalid_samples(self):
        qs=[self.q,self.q+np.array([.003,0,0,0,0,0,0])]
        targets=[];path=[]
        for q in qs:
            p,r,_,_=self.m.fk(q)
            targets.append(SimpleNamespace(**dict(zip(['x','y','z','qx','qy','qz','qw'],[*p,*Rotation.from_matrix(r).as_quat()]))))
            path.append((q,0.,0.,0.))
        expected=self.m.checked_samples(targets,path)
        calls=[]
        with patch.object(self.m,"fk",wraps=self.m.fk) as fk:
            actual=self.m.checked_samples_with_pose(targets,path,stop=lambda:None,
                sample_validator=lambda i,a,q,p,r: calls.append((i,a,q.copy(),p.copy(),r.copy())) or True)
            self.assertEqual(fk.call_count,len(expected))
        self.assertEqual(len(actual),len(expected))
        self.assertEqual(len(calls),len(expected))
        for (i,a,q),(ei,ea,eq),callback in zip(actual,expected,calls):
            self.assertEqual((i,a),(ei,ea))
            np.testing.assert_array_equal(q,eq)
            np.testing.assert_array_equal(q,callback[2])
        self.assertIsNone(self.m.checked_samples_with_pose(targets,path,
            sample_validator=lambda i,a,*_: i==0 or a>=1.))
        # The added callback cannot turn a failed Cartesian check into a pass.
        targets[1].x+=.01
        self.assertIsNone(self.m.checked_samples_with_pose(targets,path,
            sample_validator=lambda *_:True))

    def test_collision_rejections_do_not_create_path(self):
        p,r,_,_=self.m.fk(self.q)
        target=SimpleNamespace(**dict(zip(['x','y','z','qx','qy','qz','qw'],[*p,*Rotation.from_matrix(r).as_quat()])))
        self.assertEqual(self.m.candidates([target],self.q,count=2,valid=lambda _:False),[])


if __name__=='__main__':
    unittest.main()

