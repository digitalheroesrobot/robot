"""Offline regression tests for production geometry recommendations."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.painting_geometry import classify_painting_geometry, recommended_methods, face_type_colors, TYPES


def cylinder(radius=40.,inward=False,complete=True):
    n=36; angle=np.arange(n)*2*np.pi/n
    rim=np.c_[radius*np.cos(angle),radius*np.sin(angle),np.zeros(n)]
    v=np.r_[rim,rim+[0,0,50.]]
    f=np.array([[i,(i+1)%n,n+(i+1)%n] for i in range(n)]+
               [[i,n+(i+1)%n,n+i] for i in range(n)])
    if not complete:f=np.delete(f,[0,n],axis=0)
    return v,f[:,::-1] if inward else f


def disk():
    n=36; angle=np.arange(n)*2*np.pi/n
    return np.r_[[[0.,0.,0.]],np.c_[40*np.cos(angle),40*np.sin(angle),np.zeros(n)]],np.array([[0,i+1,(i+1)%n+1] for i in range(n)])


def square(vertical=False):
    v=np.array([[0.,0.,0.],[100.,0.,0.],[100.,60.,0.],[0.,60.,0.]])
    return v[:,[0,2,1]] if vertical else v,np.array([[0,1,2],[0,2,3]])


class TestPaintingGeometry(unittest.TestCase):
    def classify(self,v,f,classification='curved',vertical=(0,0,1)):
        return classify_painting_geometry(v,f,np.full(len(f),13),[dict(patch_id=13,classification=classification)],vertical)

    def test_inward_and_outward_cylinder(self):
        for inward,kind,method in [(True,'hole','internal_circular'),(False,'circle','circular')]:
            v,f=cylinder(inward=inward); p=self.classify(v,f)['patches'][0]
            self.assertEqual((p['type'],p['recommended_method']),(kind,method))

    def test_small_and_incomplete_bore_remain_visible(self):
        for params in [dict(radius=10),dict(complete=False)]:
            v,f=cylinder(inward=True,**params); p=self.classify(v,f)['patches'][0]
            self.assertEqual(p['type'],'hole'); self.assertIsNone(p['recommended_method'])

    def test_disk(self):
        p=self.classify(*disk(),classification='planar')['patches'][0]
        self.assertEqual((p['type'],p['recommended_method']),('circle','circular'))

    def test_orientation_and_recommendation_refresh(self):
        original=self.classify(*square(),classification='planar')
        self.assertEqual(original['patches'][0]['type'],'surface')
        self.assertEqual(recommended_methods(original,[0,1,0]),{13:'side_surface'})
        side=self.classify(*square(True),classification='planar')
        self.assertEqual(side['patches'][0]['type'],'side_surface')
        self.assertEqual(recommended_methods(side,[0,1,0]),{13:'auto'})

    def test_preserve_every_face_and_original_patch_id(self):
        v1,f1=square(True);v2,f2=disk()
        v=np.r_[v1,v2+[0,0,200]];f=np.r_[f1,f2+len(v1)]
        labels=np.r_[np.full(len(f1),40),np.full(len(f2),8)]
        v0,f0,l0=v.copy(),f.copy(),labels.copy()
        c=classify_painting_geometry(v,f,labels,[dict(patch_id=i,classification='planar') for i in (40,8)])
        self.assertEqual(c['counts'],{'circle':1,'side_surface':1})
        self.assertEqual({p['patch_id'] for p in c['patches']},{40,8})
        self.assertEqual(sum(p['face_count'] for p in c['patches']),len(f))
        for a,b in [(v,v0),(f,f0),(labels,l0)]:np.testing.assert_array_equal(a,b)
        colors=face_type_colors(labels,c)
        self.assertEqual(colors.shape,(len(f),3))
        self.assertFalse(np.array_equal(colors[0],colors[-1]))

    def test_uncertain_and_invalid_are_not_recommended(self):
        v,f=square(); c=self.classify(v,f,classification='uncertain')
        self.assertEqual(c['patches'][0]['type'],'review')
        self.assertEqual(recommended_methods(c,[0,0,1]),{})
        f[0]=[0,0,1]; c=self.classify(v,f,classification='planar')
        self.assertEqual(c['patches'][0]['type'],'invalid')
        self.assertEqual(recommended_methods(c,[0,0,1]),{})
        self.assertEqual(len(set(color for _,color in TYPES.values())),len(TYPES))

    def test_invalid_vertical(self):
        with self.assertRaises(ValueError):self.classify(*square(),vertical=[0,0,0])


if __name__=='__main__':unittest.main()
