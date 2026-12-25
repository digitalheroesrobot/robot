"""Offline regression tests for production geometry recommendations."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))
from core.painting_geometry import (classify_painting_geometry, recommended_methods, face_type_colors, TYPES,
    geometry_patch_neighbors, automatic_painting_groups, effective_painting_catalogue, mixed_painting_groups,
    surface_picker_rgba, surface_click_patch, SURFACE_BACKGROUND_ALPHA, SURFACE_EXCLUDED_RGB, independent_painting_targets)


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

    def test_robot_shared_assignments_and_linked_holes(self):
        from core.painting_geometry import assign_robot_area, robot_painting_mask, robot_area_colors, painting_area_counts
        catalogue={"patches":[{"patch_id":5,"attached_to":2},{"patch_id":2},{"patch_id":3}]}
        owners,assigned=assign_robot_area({},[2,9],{2,3,5},catalogue,"robot1")
        self.assertEqual(owners,{2:("robot1",),5:("robot1",)})
        self.assertEqual(assigned,{2,5})
        owners,_=assign_robot_area(owners,[5,3],{2,3,5},catalogue,"robot3")
        self.assertEqual(owners,{2:("robot1","robot3"),3:("robot3",),5:("robot1","robot3")})
        labels=np.array([2,3,5,7]); approved=np.array([True,False,True,True])
        for robot in ("robot1","robot3"):
            np.testing.assert_array_equal(robot_painting_mask(labels,approved,owners,robot),[True,False,True,False])
        self.assertFalse(robot_painting_mask(labels,approved,owners,"robot2").any())
        owners,_=assign_robot_area(owners,[2],{2,3,5},catalogue,"robot2")
        self.assertEqual(owners[2],("robot1","robot2","robot3"))
        self.assertEqual(owners[2],owners[5])
        counts=painting_area_counts({2,3,5,7},owners)
        self.assertEqual(counts,dict(assigned=3,overlap=2,unassigned=1,
                                     per_robot={"robot1":2,"robot2":2,"robot3":3}))
        colors=robot_area_colors(labels,owners)
        np.testing.assert_array_equal(colors[0],colors[2])
        self.assertFalse(np.array_equal(colors[0],colors[3]))
        self.assertFalse(np.array_equal(colors[0],colors[1]))
        unchanged,_=assign_robot_area(owners,[2],{2,3,5},catalogue,"robot2")
        self.assertEqual(unchanged,owners)
        owners,_=assign_robot_area(owners,[2],{2,3,5},catalogue,None)
        self.assertEqual(owners,{3:("robot3",)})

    def test_legacy_assignment_migration_and_unique_coverage(self):
        import json
        from core.painting_geometry import assigned_robots, assign_robot_area, painting_area_counts
        old={1:"robot1",2:"robot2"}
        updated,_=assign_robot_area(old,[1],{1,2},{},"robot3")
        self.assertEqual(updated,{1:("robot1","robot3"),2:("robot2",)})
        roundtrip=json.loads(json.dumps(updated))
        self.assertEqual(assigned_robots(roundtrip["1"]),("robot1","robot3"))
        self.assertEqual(assigned_robots(["robot2","robot2","invalid"]),("robot2",))
        self.assertEqual(assigned_robots("invalid"),())
        self.assertEqual(painting_area_counts({1,2},updated)["assigned"],2)
        self.assertEqual(painting_area_counts({1,2},updated)["unassigned"],0)

    def test_nearest_assignment_preserves_shared_owners_and_approved_scope(self):
        from core.painting_geometry import complete_nearest_painting_areas
        vertices=[];faces=[]
        for x in (0.,1.,9.,10.,20.,11.):
            n=len(vertices)
            vertices.extend(((x,0,0),(x,1,0),(x,0,1)))
            faces.append((n,n+1,n+2))
        labels=np.arange(6)
        owners={0:("robot1","robot3"),3:("robot2",)}
        eligible={0,1,2,3,5}
        catalogue={"patches":[{"patch_id":5,"attached_to":1}]}
        new,changed=complete_nearest_painting_areas(vertices,faces,labels,eligible,owners,catalogue)
        self.assertEqual(changed,{1,2,5})
        self.assertEqual(new,{0:("robot1","robot3"),1:("robot1","robot3"),2:("robot2",),
                              3:("robot2",),5:("robot1","robot3")})
        self.assertNotIn(4,new)
        self.assertEqual(owners,{0:("robot1","robot3"),3:("robot2",)})
        self.assertEqual(complete_nearest_painting_areas(vertices,faces,labels,eligible,new,catalogue),(new,set()))
        self.assertEqual(complete_nearest_painting_areas(vertices,faces,labels,eligible,{},catalogue),({},set()))

    def test_route_exclusion_rgb_marks_every_excluded_triangle_opaquely(self):
        from core.painting_geometry import route_exclusion_rgb
        rgb=np.array([[168,168,168],[20,40,50],[168,168,168],[30,40,50]],np.uint8)
        before=rgb.copy()
        result=route_exclusion_rgb(rgb,[True,False,True,False])
        np.testing.assert_array_equal(result,[[255,48,48],[20,40,50],[255,48,48],[30,40,50]])
        np.testing.assert_array_equal(rgb,before)
        np.testing.assert_array_equal(route_exclusion_rgb(rgb,None),rgb)

    def test_viewer_route_rgb_and_simulation_rgb_are_separate(self):
        import ast
        from types import SimpleNamespace
        path=Path(__file__).with_name("viewer_3d.py")
        if not path.exists():path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/ui/viewer_3d.py"
        method=next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.FunctionDef)
                    and n.name=="_interactive_paint_rgb")
        ns={"np":np,"map_film_thickness_to_rgb":lambda thickness,target:np.full((len(thickness),3),168,np.uint8)}
        exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),"exec"),ns)
        viewer=SimpleNamespace(current_mesh=SimpleNamespace(faces=[0,1,2]),
            _interactive_spray_face_thickness_um=np.zeros(3),_interactive_spray_paint_target_um=20.,
            _interactive_spray_display_mode="film",_interactive_route_generation_only=True,
            _interactive_spray_excluded_face_mask=np.array([True,False,True]))
        color=ns["_interactive_paint_rgb"]
        np.testing.assert_array_equal(color(viewer),[[255,48,48],[168,168,168],[255,48,48]])
        viewer._interactive_spray_excluded_face_mask=np.array([False,True,False])
        np.testing.assert_array_equal(color(viewer),[[168,168,168],[255,48,48],[168,168,168]])
        viewer._interactive_route_generation_only=False
        np.testing.assert_array_equal(color(viewer),np.full((3,3),168,np.uint8))

    def test_partial_assignment_can_continue_without_reviewing_every_surface(self):
        import ast
        from types import SimpleNamespace, MethodType
        from unittest.mock import Mock
        path=Path(__file__).with_name("main_window.py")
        if not path.exists():path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/app/main_window.py"
        methods={"_painting_area_ready","_painting_area_complete","_sync_painting_area_completion",
                 "_robot_paintable_mask","_refresh_stage2_action_visibility"}
        nodes=[n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.FunctionDef) and n.name in methods]
        ns={"STAGE_SURFACE_IDENTIFICATION":2,"STAGE_SPRAY_TRAJECTORY":3}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),ns)
        window=SimpleNamespace(_eligible_painting_areas=lambda:{1,2},
            _all_patches_inspected=lambda:False,painting_area_assignments={1:("robot1","robot3"),3:("robot2",)},
            stage_completed={2:False},active_stage=2,current_stage2_result={},_operation_running=False,
            selected_robot="robot1",patch_inspection_status_label=Mock(),start_analysis_button=Mock())
        for name in methods:setattr(window,name,MethodType(ns[name],window))
        window._stage_available=lambda stage:window._painting_area_ready()
        self.assertTrue(window._painting_area_ready())
        self.assertFalse(window._painting_area_complete())
        window._refresh_stage2_action_visibility()
        window.start_analysis_button.setEnabled.assert_called_with(True)
        window.start_analysis_button.setText.assert_called_with("SPRAY TRAJECTORY")
        window.patch_inspection_status_label.show.assert_called_once()
        window._sync_painting_area_completion()
        self.assertFalse(window.stage_completed[2])
        window.stage_completed[2]=True  # operator proceeds with partial assignment
        window._sync_painting_area_completion()
        self.assertTrue(window.stage_completed[2])
        labels=np.array([1,2,3]); allowed=np.ones(3,dtype=bool)
        np.testing.assert_array_equal(window._robot_paintable_mask(labels,allowed),[True,False,False])
        window.selected_robot="robot2"
        self.assertFalse(window._robot_paintable_mask(labels,allowed).any())
        window.painting_area_assignments={3:("robot2",)}
        self.assertFalse(window._painting_area_ready())
        window._sync_painting_area_completion()
        self.assertFalse(window.stage_completed[2])
        window._refresh_stage2_action_visibility()
        window.start_analysis_button.setEnabled.assert_called_with(False)
        window.painting_area_assignments={1:("robot1",),2:("robot2",)}
        window._all_patches_inspected=lambda:True
        self.assertTrue(window._painting_area_complete())
        window._sync_painting_area_completion()
        self.assertTrue(window.stage_completed[2])

    def test_shift_selection_toggles_without_replacing_previous_selection(self):
        import ast
        from types import SimpleNamespace
        from unittest.mock import Mock
        path=Path(__file__).with_name("main_window.py")
        if not path.exists():path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/app/main_window.py"
        method=next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.FunctionDef)
                    and n.name=="_toggle_selected_surface")
        ns={"STAGE_SURFACE_IDENTIFICATION":2}
        exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),"exec"),ns)
        window=SimpleNamespace(_operation_running=False,active_stage=2,patch_inspection={1:{},2:{}},
                               _highlighted_patch_row_ids={1},viewer=Mock(),status_bar=Mock(),_show_full_product_view=Mock())
        def highlight(ids,primary):window._highlighted_patch_row_ids=set(ids)
        window._highlight_patch_rows=highlight
        toggle=ns["_toggle_selected_surface"]
        toggle(window,2)
        self.assertEqual(window._highlighted_patch_row_ids,{1,2})
        toggle(window,1)
        self.assertEqual(window._highlighted_patch_row_ids,{2})
        toggle(window,2)
        window._show_full_product_view.assert_called_once()

    def test_assignment_mesh_fingerprint_changes_with_geometry_or_units(self):
        from core.painting_geometry import painting_area_fingerprint
        v,f=square()
        labels=[1,2]
        key=painting_area_fingerprint(v,f,labels,"mm")
        self.assertEqual(key,painting_area_fingerprint(v.copy(),f.copy(),labels,"mm"))
        self.assertNotEqual(key,painting_area_fingerprint(v,f,[2,1],"mm"))
        self.assertNotEqual(key,painting_area_fingerprint(v,f,labels,"m"))

    def test_inward_and_outward_cylinder(self):
        for inward,kind,method in [(True,'hole','internal_circular'),(False,'circle','circular')]:
            v,f=cylinder(inward=inward); p=self.classify(v,f)['patches'][0]
            self.assertEqual((p['type'],p['recommended_method']),(kind,method))

    def test_small_and_incomplete_bore_remain_visible(self):
        for params in [dict(radius=10),dict(complete=False)]:
            v,f=cylinder(inward=True,**params); p=self.classify(v,f)['patches'][0]
            self.assertEqual(p['type'],'hole'); self.assertEqual(p['recommended_method'],'auto')

    def flange(self,radius=10.,threshold=45.,two_rims=False):
        v,f=cylinder(radius,inward=True)
        n=36;a=np.arange(n)*2*np.pi/n
        faces=[f]; labels=[np.full(len(f),1)]
        patches=[dict(patch_id=1,classification='curved')]
        for pid,z,inner in [(2,50.,n)]+([(3,0.,0)] if two_rims else []):
            base=len(v)
            v=np.r_[v,np.c_[70*np.cos(a),70*np.sin(a),np.full(n,z)]]
            g=np.array([[base+i,base+(i+1)%n,inner+(i+1)%n] for i in range(n)]+
                       [[base+i,inner+(i+1)%n,inner+i] for i in range(n)])
            faces.append(g if z else g[:,::-1])
            labels.append(np.full(len(g),pid))
            patches.append(dict(patch_id=pid,classification='planar'))
        labels=np.concatenate(labels);faces=np.concatenate(faces)
        return classify_painting_geometry(v,faces,labels,patches,sprayer_diameter_mm=threshold),labels

    def test_small_flange_hole_inherits_parent_without_independent_target(self):
        result,labels=self.flange()
        by_id={r['patch_id']:r for r in result['patches']}
        child,parent=by_id[1],by_id[2]
        self.assertEqual(child['attached_to'],2)
        self.assertEqual(child['group_id'],parent['group_id'])
        self.assertEqual(child['type'],'circle')
        self.assertEqual(result['group_count'],1)
        self.assertAlmostEqual(child['diameter_mm'],20.)
        self.assertEqual(recommended_methods(result,[0,0,1]),{2:'circular'})
        allowed=np.ones(len(labels),bool)
        np.testing.assert_array_equal(independent_painting_targets(labels,allowed,result),labels==2)
        self.assertTrue(allowed.all()) # full CAD/paint decision preserved
        self.assertEqual(sum(r['face_count'] for r in result['patches']),len(labels))

    def test_large_equal_and_standalone_holes_not_attached(self):
        for radius in (22.5,35.):
            result,_=self.flange(radius)
            child,parent=result['patches']
            self.assertIsNone(child.get('attached_to'))
            self.assertEqual(child['type'],'hole')
            self.assertNotEqual(child['group_id'],parent['group_id'])
        v,f=cylinder(10.,True)
        result=classify_painting_geometry(v,f,np.ones(len(f),int),
            [dict(patch_id=1,classification='curved')],sprayer_diameter_mm=45.)
        self.assertIsNone(result['patches'][0].get('attached_to'))

    def test_profile_and_parent_edit_inheritance(self):
        result,_=self.flange(two_rims=True)
        by_id={r['patch_id']:r for r in result['patches']}
        self.assertEqual(by_id[1]['attached_to'],2)
        self.assertNotEqual(by_id[2]['group_id'],by_id[3]['group_id'])
        changed=effective_painting_catalogue(result,overrides={'2':{'group_id':91},'1':{'group_id':92}})
        self.assertEqual(changed['patches'][0]['group_id'],91)
        restored=effective_painting_catalogue(result,sprayer_diameter_mm=15.)
        self.assertNotIn('attached_to',restored['patches'][0])
        self.assertEqual(restored['patches'][0]['type'],'hole')
        self.assertEqual(restored['patches'][0]['recommended_method'],'auto')
        self.assertEqual(restored['group_count'],3)
        self.assertEqual(result['patches'][0]['attached_to'],2)

    def test_atx_dialog_filters_attached_targets_but_preserves_worker_cad(self):
        import ast
        path=Path(__file__).with_name("main_window.py")
        if not path.exists():path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/app/main_window.py"
        node=next(n for n in ast.walk(ast.parse(path.read_text()))
                  if isinstance(n,ast.FunctionDef) and n.name=="_analyse_trajectory_x")
        calls=[n for n in ast.walk(node) if isinstance(n,ast.Call)]
        dialog=next(n for n in calls if isinstance(n.func,ast.Name) and n.func.id=="StandardWaypointDialog")
        worker=next(n for n in calls if isinstance(n.func,ast.Name) and n.func.id=="OperationWorker")
        self.assertEqual(dialog.args[3].id,"target_allowed")
        self.assertEqual([a.id for a in worker.args[3:8]],["vertices","faces","labels","allowed","selected"])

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

    def test_uncertain_defaults_to_automatic_but_invalid_is_not_recommended(self):
        v,f=square(); c=self.classify(v,f,classification='uncertain')
        self.assertEqual(c['patches'][0]['type'],'surface')
        self.assertEqual(recommended_methods(c,[0,0,1]),{13:'auto'})
        f[0]=[0,0,1]; c=self.classify(v,f,classification='planar')
        self.assertEqual(c['patches'][0]['type'],'invalid')
        self.assertEqual(recommended_methods(c,[0,0,1]),{})
        self.assertEqual(len(set(color for _,color in TYPES.values())),len(TYPES))

    def test_legacy_catalogue_automatic_fallback_keeps_ids_and_invalid_blocked(self):
        legacy={"patches":[dict(patch_id=1,group_id=4,type="review",recommended_method=None),
                           dict(patch_id=2,group_id=5,type="invalid",recommended_method=None)]}
        result=effective_painting_catalogue(legacy)
        self.assertEqual(result["patches"][0]["recommended_method"],"auto")
        self.assertEqual(result["patches"][0]["group_id"],4)
        self.assertIsNone(result["patches"][1]["recommended_method"])
        self.assertEqual(result["patches"][1]["type"],"invalid")
        self.assertIsNone(legacy["patches"][0]["recommended_method"])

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
        self.assertEqual(review['patches'][0]['type'],'surface')
        self.assertEqual(review['patches'][0]['recommended_method'],'auto')

    def test_group_type_validation(self):
        self.assertEqual(mixed_painting_groups({1:7,2:7},{1:'side_surface',2:'circular'}),[7])
        self.assertEqual(mixed_painting_groups({1:7,2:7},{1:'internal_circular',2:'internal_helical'}),[])
        self.assertEqual(mixed_painting_groups({1:7,2:8},{1:'side_surface',2:'circular'}),[])



    def test_picker_highlights_only_original_surface_and_keeps_exclusions(self):
        colors=np.array([[0,10,20],[0,10,20],[30,40,50],[60,70,80]],np.uint8)
        labels=np.array([11,11,20,31])
        original=colors.copy()
        result=surface_picker_rgba(colors,labels,11,{20})
        np.testing.assert_array_equal(result[:2,:3],colors[:2])
        np.testing.assert_array_equal(result[2,:3],SURFACE_EXCLUDED_RGB)
        np.testing.assert_array_equal(result[3,:3],colors[3])
        np.testing.assert_array_equal(result[:,3],[255,255,SURFACE_BACKGROUND_ALPHA,SURFACE_BACKGROUND_ALPHA])
        np.testing.assert_array_equal(colors,original)
        group=surface_picker_rgba(colors,labels,(11,20),{20})
        np.testing.assert_array_equal(group[:,3],[255,255,255,SURFACE_BACKGROUND_ALPHA])
        np.testing.assert_array_equal(group[2,:3],SURFACE_EXCLUDED_RGB)
        restored=surface_picker_rgba(colors,labels,None,{20})
        np.testing.assert_array_equal(restored[:,3],255)
        np.testing.assert_array_equal(restored[2,:3],SURFACE_EXCLUDED_RGB)
        np.testing.assert_array_equal(surface_picker_rgba(colors,labels,20,{20})[2],
                                      [*SURFACE_EXCLUDED_RGB,255])

    def test_assignment_selection_keeps_all_surfaces_opaque(self):
        from core.painting_geometry import robot_area_colors
        labels=np.array([11,11,20,31,40])
        memberships={11:("robot1",),20:("robot1","robot2","robot3"),31:("robot3",)}
        colors=robot_area_colors(labels,memberships)
        original=colors.copy()
        rgba=surface_picker_rgba(colors,labels,(11,20),{40},opaque_selection=True)
        np.testing.assert_array_equal(rgba[:,3],255)
        self.assertFalse(np.array_equal(rgba[0,:3],colors[0]))
        self.assertFalse(np.array_equal(rgba[2,:3],colors[2])) # bright shared area is highlighted too
        np.testing.assert_array_equal(rgba[3,:3],colors[3])
        np.testing.assert_array_equal(rgba[4,:3],SURFACE_EXCLUDED_RGB)
        restored=surface_picker_rgba(colors,labels,None,{40},opaque_selection=True)
        np.testing.assert_array_equal(restored[:4,:3],colors[:4])
        np.testing.assert_array_equal(colors,original)

    def test_cell_mapping_never_uses_overlay_or_out_of_range_indices(self):
        labels=np.array([100,9,-1,9])
        self.assertEqual(surface_click_patch(labels,1),9)
        self.assertEqual(surface_click_patch(labels,3),9)
        for cell in (-1,2,4,100):
            self.assertIsNone(surface_click_patch(labels,cell))

    def test_central_picker_reuses_framebuffer_callback_and_repeated_focus(self):
        import ast
        from types import SimpleNamespace
        from unittest.mock import Mock,patch
        path=Path(__file__).with_name("viewer_3d.py")
        if not path.exists():path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/ui/viewer_3d.py"
        node=next(n for n in ast.walk(ast.parse(path.read_text()))
                  if isinstance(n,ast.FunctionDef) and n.name=="_on_surface_picker_click")
        clock=Mock(side_effect=[1.,1.2,2.,3.])
        ns=dict(time=SimpleNamespace(monotonic=clock),
                QApplication=SimpleNamespace(styleHints=lambda:SimpleNamespace(mouseDoubleClickInterval=lambda:400)))
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),ns)
        picker=Mock(); actor=object();picker.Pick.return_value=True;picker.GetActor.return_value=actor
        picker.GetCellId.return_value=1
        widget=Mock();widget.width.return_value=400;widget.height.return_value=300
        interactor=Mock();interactor.GetRenderWindow.return_value.GetSize.return_value=(800,600)
        view=SimpleNamespace(display_mode="patches",patch_labels=np.array([10,20]),
            _pose_actor=actor,_interactive_spray_active=False,_hook_pick_active=False,isVisible=lambda:True,
            _last_surface_click=None,selected_patch_id=None,_patch_cell_picker=picker,
            plotter=SimpleNamespace(interactor=widget,iren=SimpleNamespace(interactor=interactor),renderer=object()),
            patch_selected=Mock(),surface_reclicked=Mock(),surface_shift_clicked=Mock())
        def focus(pid):
            view.selected_patch_id=pid
            view._last_surface_click=None
        view.set_selected_patch=focus
        convert=Mock(return_value=(100,499))
        with patch.dict(sys.modules,{"ui.standard_surface_picker":SimpleNamespace(framebuffer_position=convert)}):
            handler=ns["_on_surface_picker_click"]
            handler(view,(50,50))
            view.patch_selected.emit.assert_called_once_with(20)
            view.surface_reclicked.emit.assert_not_called()
            convert.assert_called_once_with((50,50),(400,300),(800,600))
            handler(view,(50,50))
            view.surface_reclicked.emit.assert_called_once_with(20)
            self.assertEqual(view.patch_selected.emit.call_count,1)
            # A later slow repeat is ordinary single-surface inspection.
            handler(view,(50,50))
            handler(view,(50,50))
            self.assertEqual(view.surface_reclicked.emit.call_count,1)
            handler(view,(50,50),shift=True)
            view.surface_shift_clicked.emit.assert_called_once_with(20)
            self.assertEqual(view.patch_selected.emit.call_count,3)
            picker.GetActor.return_value=object()
            handler(view,(50,50))
            self.assertIsNone(view._last_surface_click)
            view.display_mode="trajectory"
            handler(view,(50,50))
            self.assertEqual(view.patch_selected.emit.call_count,3)

    def test_double_click_selects_group_without_editing_decisions(self):
        import ast
        from types import SimpleNamespace
        from unittest.mock import Mock
        path=Path(__file__).with_name("main_window.py")
        if not path.exists():path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/app/main_window.py"
        node=next(n for n in ast.walk(ast.parse(path.read_text()))
                  if isinstance(n,ast.FunctionDef) and n.name=="_on_viewer_surface_reclicked")
        ns=dict(STAGE_SURFACE_IDENTIFICATION=2,DECISION_PAINT="paint",DECISION_NO_PAINT="no_paint")
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),ns)
        states={20:dict(inspected=True,decision="paint"),21:dict(inspected=False,decision="requires"),
                22:dict(inspected=True,decision="no_paint"),23:dict(inspected=True,decision="paint")}
        original={p:dict(state) for p,state in states.items()}
        records=[dict(patch_id=20,group_id=7),dict(patch_id=21,group_id=7),
                 dict(patch_id=22,group_id=7),dict(patch_id=23,group_id=8)]
        window=SimpleNamespace(_operation_running=False,active_stage=2,patch_inspection=states,
            viewer=Mock(),_highlight_patch_rows=Mock(),_effective_geometry_groups=lambda:{"patches":records},
            status_bar=Mock())
        click=ns["_on_viewer_surface_reclicked"]
        click(window,20)
        window.viewer.set_selected_surface_group.assert_called_once_with((20,21,22),20)
        window._highlight_patch_rows.assert_called_once_with((20,21,22),20,scroll=True)
        self.assertEqual(states,original)
        self.assertEqual(window.selected_patch_id,20)
        window._operation_running=True
        click(window,23)
        self.assertEqual(window.viewer.set_selected_surface_group.call_count,1)

    def test_group_highlight_clears_to_single_and_full_product(self):
        import ast
        from types import SimpleNamespace
        from unittest.mock import Mock
        path=Path(__file__).with_name("main_window.py")
        if not path.exists():path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/app/main_window.py"
        tree=ast.parse(path.read_text())
        names={"_highlight_patch_rows","_highlight_patch_row","_show_full_product_view"}
        nodes=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in names]
        ns={}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),ns)
        rows={i:{"row":Mock(),"select_button":Mock()} for i in (1,2,3)}
        window=SimpleNamespace(patch_row_widgets=rows,viewer=Mock(display_mode="patches",patch_labels=[1,2,3]),
                               status_bar=Mock(),_refresh_area_buttons=Mock())
        window._highlight_patch_rows=lambda ids,primary=None,scroll=True:ns["_highlight_patch_rows"](window,ids,primary,scroll)
        window._highlight_patch_rows((1,2),1,False)
        self.assertEqual(window._highlighted_patch_row_ids,{1,2})
        ns["_highlight_patch_row"](window,3,False)
        for i in (1,2):rows[i]["row"].setStyleSheet.assert_called_with("")
        self.assertEqual(window._highlighted_patch_row_ids,{3})
        ns["_show_full_product_view"](window)
        window.viewer.set_selected_patch.assert_called_once_with(None)
        rows[3]["row"].setStyleSheet.assert_called_with("")
        self.assertEqual(window._highlighted_patch_row_ids,set())

    def test_viewer_group_focus_clears_on_single_click(self):
        import ast
        from types import SimpleNamespace
        from unittest.mock import Mock
        path=Path(__file__).with_name("viewer_3d.py")
        if not path.exists():path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/ui/viewer_3d.py"
        tree=ast.parse(path.read_text())
        nodes=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in
               ("set_selected_patch","set_selected_surface_group")]
        ns=dict(np=np)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),ns)
        view=SimpleNamespace(display_mode="patches",patch_labels=np.array([1,2,3]),selected_patch_id=1,
                             _refresh_surface_picker_colors=Mock())
        ns["set_selected_surface_group"](view,[2,1],1)
        self.assertEqual(view._selected_surface_group,(1,2))
        ns["set_selected_patch"](view,1)
        self.assertIsNone(view._selected_surface_group)
        self.assertEqual(view._refresh_surface_picker_colors.call_count,2)
        with self.assertRaises(ValueError):ns["set_selected_surface_group"](view,[1,99],1)

    def test_list_row_click_does_not_consume_editor_events_and_focuses_viewer(self):
        import ast
        from types import SimpleNamespace
        from unittest.mock import Mock
        path=Path(__file__).with_name("main_window.py")
        if not path.exists():path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/app/main_window.py"
        tree=ast.parse(path.read_text())
        row=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=="SurfaceSelectionRow")
        node=next(n for n in row.body if isinstance(n,ast.FunctionDef) and n.name=="eventFilter")
        ns=dict(QEvent=SimpleNamespace(MouseButtonPress=1,MouseButtonDblClick=2),Qt=SimpleNamespace(LeftButton=1,ShiftModifier=2),
                QLabel=type("Label",(),{}),QPushButton=type("Button",(),{}))
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),ns)
        widget=SimpleNamespace(surface_id=32,surfaceFocused=Mock(),groupFocused=Mock(),surfaceShiftFocused=Mock())
        event=SimpleNamespace(type=lambda:1,button=lambda:1,modifiers=lambda:0)
        self.assertFalse(ns["eventFilter"](widget,object(),event))
        widget.surfaceFocused.emit.assert_called_once_with(32)
        event.button=lambda:2
        self.assertFalse(ns["eventFilter"](widget,object(),event))
        self.assertEqual(widget.surfaceFocused.emit.call_count,1)
        event.type=lambda:2;event.button=lambda:1
        self.assertTrue(ns["eventFilter"](widget,ns["QLabel"](),event))
        widget.groupFocused.emit.assert_called_once_with(32)
        self.assertFalse(ns["eventFilter"](widget,object(),event))
        self.assertEqual(widget.groupFocused.emit.call_count,1)
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="_select_patch_in_viewer")
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),ns)
        window=SimpleNamespace(patch_inspection={32:{}},viewer=Mock(),_highlight_patch_row=Mock(),status_bar=Mock())
        ns["_select_patch_in_viewer"](window,32)
        window.viewer.select_surface_patch.assert_called_once_with(32)
        window._highlight_patch_row.assert_called_once_with(32,scroll=False)

    def test_surface_hud_editors_scroll_and_show_defaults(self):
        """Exercise actual isolated Qt widgets, without importing ROS or the 3D viewer."""
        import ast
        import os
        from types import SimpleNamespace
        from unittest.mock import Mock
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        try:
            from PySide6 import QtCore, QtGui, QtWidgets
        except ImportError:
            try:
                from PySide2 import QtCore, QtGui, QtWidgets
            except ImportError:
                self.skipTest("Qt widgets unavailable")
        path=Path(__file__).with_name("main_window.py")
        if not path.exists():path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/app/main_window.py"
        tree=ast.parse(path.read_text())
        names={"SurfaceListComboBox","SurfaceReviewCheckBox","SurfaceSelectionRow","_scroll_surface_list",
               "_surface_group_choices","_fill_surface_group_selector"}
        ns={**vars(QtCore),**vars(QtGui),**vars(QtWidgets),
            "DECISION_PAINT":"paint","DECISION_NO_PAINT":"no_paint","DECISION_REQUIRES_INSPECTION":"requires"}
        nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
        build=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="_build_patch_rows")
        exec(compile(ast.Module(body=nodes+[build],type_ignores=[]),str(path),"exec"),ns)
        app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        scroll=QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.resize(370,220)
        body=QtWidgets.QWidget()
        hud_style=next(n.args[0].value for n in ast.walk(tree)
                       if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                       and n.func.attr=="setStyleSheet" and isinstance(n.func.value,ast.Attribute)
                       and n.func.value.attr=="patch_rows_container")
        body.setStyleSheet(hud_style)
        layout=QtWidgets.QVBoxLayout(body)
        panel=QtWidgets.QWidget()
        records=[dict(patch_id=i,type="side_surface",recommended_method="side_surface",group_id=i+1,
                      reason="Vertical surface") for i in range(8)]
        records[1].update(type="circle",recommended_method="circular",reason="Circular face")
        records[2].update(type="hole",recommended_method=None,reason="Bore needs review")
        decisions=["paint","no_paint","requires"]+["paint"]*5
        window=SimpleNamespace(patch_inspection={i:dict(inspected=i!=2,decision=decisions[i]) for i in range(8)},
            _clear_patch_rows=Mock(),patch_inspection_panel=panel,patch_rows_layout=layout,patch_row_widgets={},
            _effective_geometry_groups=lambda:{"patches":records},_select_patch_in_viewer=Mock(),
            _on_viewer_surface_reclicked=Mock(),_toggle_selected_surface=Mock(),_on_patch_inspected_changed=Mock(),_on_patch_decision_changed=Mock(),_edit_geometry_group=Mock())
        ns["_build_patch_rows"](window)
        scroll.setWidget(body)
        scroll.show()
        app.processEvents()
        try:
            first=window.patch_row_widgets[0]
            self.assertEqual(first["checkbox"].text(),"")
            self.assertTrue(first["checkbox"].isChecked())
            self.assertIn("Vertical side surface",first["type_marker"].text())
            self.assertEqual(first["method"].currentData(),"side_surface")
            self.assertEqual(window.patch_row_widgets[1]["method"].currentText(),"Circular")
            self.assertEqual(window.patch_row_widgets[2]["method"].currentText(),"Automatic")
            self.assertEqual(window.patch_row_widgets[2]["method"].findText("Needs review"),-1)
            for editor in (first["method"],first["decision"],first["group"]):
                self.assertGreaterEqual(editor.height(),26, f"Collapsed {editor.accessibleName()}: {editor.height()}px")
                self.assertTrue(editor.currentText())
            self.assertEqual(first["group"].currentData(),1)
            self.assertEqual(first["group"].currentText(),"1")
            self.assertEqual(first["group"].itemData(first["group"].count()-1),9)
            # The real Qt double-click on the row header must not be undone by
            # a second ordinary QPushButton.clicked signal on mouse release.
            button=first["select_button"]
            pos=QtCore.QPointF(button.rect().center())
            for typ,buttons in [(QtCore.QEvent.MouseButtonPress,QtCore.Qt.LeftButton),
                                (QtCore.QEvent.MouseButtonRelease,QtCore.Qt.NoButton)]:
                app.sendEvent(button,QtGui.QMouseEvent(typ,pos,QtCore.Qt.LeftButton,buttons,QtCore.Qt.NoModifier))
            single_count=window._select_patch_in_viewer.call_count
            for typ,buttons in [(QtCore.QEvent.MouseButtonDblClick,QtCore.Qt.LeftButton),
                                (QtCore.QEvent.MouseButtonRelease,QtCore.Qt.NoButton)]:
                app.sendEvent(button,QtGui.QMouseEvent(typ,pos,QtCore.Qt.LeftButton,buttons,QtCore.Qt.NoModifier))
            window._on_viewer_surface_reclicked.assert_called_once_with(0)
            self.assertEqual(window._select_patch_in_viewer.call_count,single_count)
            for i,expected in enumerate(decisions):
                self.assertEqual(window.patch_row_widgets[i]["decision"].currentData(),expected)
                self.assertEqual(window.patch_row_widgets[i]["decision"].currentText(),
                                 {"paint":"Paint","no_paint":"No Paint","requires":"Review required"}[expected])
                self.assertTrue(window.patch_row_widgets[i]["method"].currentText())
            checkbox=first["checkbox"]
            pos=QtCore.QPointF(checkbox.rect().center())
            checked=checkbox.grab().toImage().pixelColor(5,5)
            for typ,buttons in [(QtCore.QEvent.MouseButtonPress,QtCore.Qt.LeftButton),
                                (QtCore.QEvent.MouseButtonRelease,QtCore.Qt.NoButton)]:
                app.sendEvent(checkbox,QtGui.QMouseEvent(typ,pos,QtCore.Qt.LeftButton,buttons,QtCore.Qt.NoModifier))
            self.assertFalse(checkbox.isChecked())
            self.assertNotEqual(checked,checkbox.grab().toImage().pixelColor(5,5))
            window._on_patch_inspected_changed.assert_called_once_with(0,False)
            for editor in (first["decision"],first["method"],first["group"]):
                editor.setFocus()
                app.processEvents()
                scroll.verticalScrollBar().setValue(0)
                pos=editor.rect().center()
                event=QtGui.QWheelEvent(QtCore.QPointF(pos),QtCore.QPointF(editor.mapToGlobal(pos)),
                    QtCore.QPoint(0,0),QtCore.QPoint(0,-120),QtCore.Qt.NoButton,QtCore.Qt.NoModifier,
                    QtCore.Qt.NoScrollPhase,False)
                app.sendEvent(editor,event)
                self.assertGreater(scroll.verticalScrollBar().value(),0)
                self.assertEqual(first["decision"].currentData(),"paint")
                self.assertEqual(first["method"].currentData(),"side_surface")
                self.assertEqual(first["group"].currentData(),1)
            window._on_patch_decision_changed.assert_not_called()
            window._edit_geometry_group.assert_not_called()
            # Explicit selections still work and newly allocated groups become normal options.
            first["group"].setCurrentIndex(first["group"].findData(9))
            window._edit_geometry_group.assert_called_once_with(0,group_id=9)
            window._edit_geometry_group.reset_mock()
            records[0]["group_id"]=9
            choices=ns["_surface_group_choices"]({"patches":records})
            self.assertEqual(choices[-1],("New: 10",10))
            ns["_fill_surface_group_selector"](first["group"],choices,9)
            self.assertEqual(first["group"].currentText(),"9")
            window._edit_geometry_group.assert_not_called()
        finally:
            scroll.close()
            panel.close()

    def test_mapper_updates_transparency_in_place(self):
        import ast
        from types import SimpleNamespace
        from unittest.mock import Mock
        path=Path(__file__).with_name("viewer_3d.py")
        if not path.exists():path=Path(__file__).resolve().parents[1]/"openarmx-painting-robot/ui/viewer_3d.py"
        node=next(n for n in ast.walk(ast.parse(path.read_text()))
                  if isinstance(n,ast.FunctionDef) and n.name=="_refresh_surface_picker_colors")
        ns={}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),ns)
        rgba=np.zeros((2,4),np.uint8)
        mesh=Mock();mesh.cell_data={"Surface Selection RGBA":rgba}
        viewer=SimpleNamespace(display_mode="patches",_surface_selection_mesh=mesh,
            _surface_selection_base_rgb=np.array([[10,20,30],[40,50,60]],np.uint8),
            patch_labels=np.array([1,2]),selected_patch_id=1,_surface_excluded_ids=set(),
            _pose_actor=Mock(),_product_edge_actor=Mock(),plotter=Mock())
        refresh=ns["_refresh_surface_picker_colors"]
        refresh(viewer)
        np.testing.assert_array_equal(rgba,[[10,20,30,255],[40,50,60,SURFACE_BACKGROUND_ALPHA]])
        mesh.GetCellData.return_value.GetArray.return_value.Modified.assert_called_once()
        viewer._pose_actor.GetMapper.return_value.Update.assert_called_once()
        viewer.plotter.render.assert_called_once()
        # Assignment mode never fades the neighboring cells or the CAD contours.
        viewer._surface_robot_assignments={}
        refresh(viewer)
        np.testing.assert_array_equal(rgba[:,3],255)
        viewer._product_edge_actor.GetProperty.return_value.SetOpacity.assert_called_with(.92)
        from core.painting_geometry import robot_area_colors
        expected=robot_area_colors(viewer.patch_labels,{})
        np.testing.assert_array_equal(rgba[1,:3],expected[1])
        self.assertFalse(np.array_equal(rgba[0,:3],expected[0]))
        viewer._surface_robot_assignments=None
        viewer._selected_surface_group=(1,2)
        refresh(viewer)
        np.testing.assert_array_equal(rgba[:,3],255)
        viewer._selected_surface_group=None
        viewer.selected_patch_id=None
        refresh(viewer)
        np.testing.assert_array_equal(rgba[:,3],255)


if __name__=='__main__':unittest.main()
