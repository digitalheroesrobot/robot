"""Offline regression tests for production geometry recommendations."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.painting_geometry import (classify_painting_geometry, recommended_methods, face_type_colors, TYPES,
    geometry_patch_neighbors, automatic_painting_groups, effective_painting_catalogue, mixed_painting_groups)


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


    def test_exact_edge_neighbors_not_point_contacts_or_nearby_faces(self):
        # Independent triangle vertex indices, like a triangulated STEP/STL.
        v=np.array([[0,0,0],[1,0,0],[1,0,1],
                    [1,0,1],[1,0,0],[2,0,0],
                    [2,0,0],[3,0,0],[3,0,1],
                    [1,1e-4,1],[1,1e-4,0],[2,1e-4,0]],float)
        f=np.arange(12).reshape(4,3); labels=np.array([10,20,30,40])
        self.assertEqual(geometry_patch_neighbors(v,f,labels),{10:{20},20:{10}})
        c=classify_painting_geometry(v,f,labels,[dict(patch_id=p,classification='planar') for p in labels])
        g={r['patch_id']:r['group_id'] for r in c['patches']}
        self.assertEqual(g[10],g[20])
        self.assertEqual(len(set(g.values())),3)
        self.assertEqual(c['group_count'],3)

    def test_same_type_components_and_review_are_separate(self):
        records=[dict(patch_id=p,type=kind,recommended_method=method) for p,kind,method in
                 [(1,'side_surface','side_surface'),(2,'side_surface','side_surface'),
                  (3,'circle','circular'),(4,'side_surface','side_surface'),
                  (5,'hole',None),(6,'hole',None)]]
        edges={1:{2},2:{1,3},3:{2,4},4:{3},5:{6},6:{5}}
        g=automatic_painting_groups(records,edges)
        self.assertEqual(g[1],g[2])
        self.assertNotEqual(g[2],g[4])
        self.assertNotEqual(g[2],g[3])
        self.assertNotEqual(g[5],g[6])
        self.assertEqual(g,automatic_painting_groups(list(reversed(records)),edges))

    def test_group_and_method_override_preserves_original_catalogue(self):
        import copy
        v,f=square(True)
        c=self.classify(v,f,classification='planar')
        original=copy.deepcopy(c)
        edited=effective_painting_catalogue(c,overrides={'13':{'group_id':99,'method':'circular'}})
        self.assertEqual(edited['patches'][0]['group_id'],99)
        self.assertEqual(edited['patches'][0]['type'],'circle')
        self.assertEqual(edited['patches'][0]['recommended_method'],'circular')
        self.assertEqual(c,original)
        rotated=effective_painting_catalogue(c,[0,1,0],{'13':{'group_id':99,'method':'circular'}})
        self.assertEqual(rotated['patches'][0]['group_id'],99)
        self.assertEqual(rotated['patches'][0]['type'],'circle')
        review=effective_painting_catalogue(c,overrides={'13':{'method':None}})
        self.assertEqual(review['patches'][0]['type'],'review')
        self.assertIsNone(review['patches'][0]['recommended_method'])

    def test_group_type_validation(self):
        self.assertEqual(mixed_painting_groups({1:7,2:7},{1:'side_surface',2:'circular'}),[7])
        self.assertEqual(mixed_painting_groups({1:7,2:7},{1:'internal_circular',2:'internal_helical'}),[])
        self.assertEqual(mixed_painting_groups({1:7,2:8},{1:'side_surface',2:'circular'}),[])


if __name__=='__main__':unittest.main()
