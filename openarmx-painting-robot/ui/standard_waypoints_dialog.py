"""Isolated CAD patch selection; never changes the main route viewer."""
import json
import time
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkCellPicker,vtkHardwareSelector
from vtkmodules.vtkCommonDataModel import vtkDataObject
from PySide6.QtCore import Qt,QTimer,QEvent
from PySide6.QtGui import QColor,QBrush
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,
    QListWidgetItem,QDialogButtonBox,QProgressBar,QPlainTextEdit)
from core.standard_waypoints import (patch_neighbors,connected_patches,preview_world_points,
    visible_patch_ids,surface_list_state,PROGRESS_PREFIX)
from core.standard_spray_patterns import METHOD_LABELS
from ui.standard_selection_layout import build_surface_selection_layout,focus_surface_row,apply_surface_click
from ui.standard_surface_picker import SurfaceClickObserver,framebuffer_position


def _apply_camera(plot, camera):
    plot.camera_position=(camera["position"],camera["focal"],camera["up"])
    plot.camera.SetParallelProjection(camera["parallel"])
    plot.camera.SetParallelScale(camera["parallel_scale"])
    plot.camera.SetViewAngle(camera["angle"])
    plot.renderer.ResetCameraClippingRange()
    plot.render()


def _robot_view(plot, vertices, base):
    """View the product from the installed robot's base direction."""
    center=(vertices.min(axis=0)+vertices.max(axis=0))/2.
    direction=np.asarray(base)[:3,3]*1000.-center
    norm=np.linalg.norm(direction)
    if norm<1e-8:
        return
    direction/=norm
    span=max(1.,float(np.linalg.norm(np.ptp(vertices,axis=0))))
    up=np.array([0.,0.,1.])
    if abs(np.dot(up,direction))>.95:
        up=np.array([0.,1.,0.])
    plot.camera_position=(center+direction*span*2.2,center,up)
    plot.camera.SetParallelScale(span*.65)
    plot.renderer.ResetCameraClippingRange()
    plot.render()


def _view_controls(layout, plot, vertices, camera, robot_bases, current_robot):
    main=QPushButton("Match main viewer")
    layout.addWidget(main)
    main.clicked.connect(lambda:_apply_camera(plot,camera))
    from_robot=QPushButton("View from selected robot")
    layout.addWidget(from_robot)
    from_robot.clicked.connect(lambda:_robot_view(plot,vertices,robot_bases[current_robot()]))
    plot.add_axes()
    _apply_camera(plot,camera)


class StandardProgressDialog(QDialog):
    """Live terminal and stage-local progress; no invented overall percentage."""
    def __init__(self,cancel,parent=None):
        super().__init__(parent)
        self.setWindowTitle("Generating standard waypoints — Robot 1")
        self.setWindowModality(Qt.WindowModal)
        self.resize(850,520)
        self._cancel=cancel
        self._finished=False
        self._start=time.monotonic()
        self._event_time=self._start
        self._event={}
        self._screen_started=None
        root=QVBoxLayout(self)
        self.stage=QLabel("Preparing standard waypoints…"); self.stage.setWordWrap(True); root.addWidget(self.stage)
        self.time_label=QLabel(); root.addWidget(self.time_label)
        self.bar=QProgressBar(); self.bar.setRange(0,0); root.addWidget(self.bar)
        self.log=QPlainTextEdit(); self.log.setReadOnly(True); self.log.document().setMaximumBlockCount(2000)
        root.addWidget(self.log,1)
        self.cancel_button=QPushButton("Cancel generation"); root.addWidget(self.cancel_button)
        self.cancel_button.clicked.connect(self.request_cancel)
        self.timer=QTimer(self); self.timer.timeout.connect(self.tick); self.timer.start(250)
        self.tick()

    def update_progress(self,line):
        if line.startswith(PROGRESS_PREFIX):
            try:
                event=json.loads(line[len(PROGRESS_PREFIX):])
                self._event=event; self._event_time=time.monotonic()
                if event.get("stage")=="model" and self._screen_started is None:
                    self._screen_started=self._event_time
                message=event["message"]
                self.stage.setText(message)
                done,total=event.get("done"),event.get("total")
                if total is not None and total>0 and done is not None:
                    self.bar.setRange(0,int(total)); self.bar.setValue(int(done))
                    self.bar.setFormat("%v / %m (current stage)")
                else:
                    self.bar.setRange(0,0)
                line=message
            except (ValueError,KeyError,TypeError):
                pass
        self.log.appendPlainText(line)
        self.tick()

    def tick(self):
        elapsed=int(time.monotonic()-self._start)
        label=f"Elapsed {elapsed//60:02d}:{elapsed%60:02d}"
        remaining=self._event.get("remaining_s")
        if self._event.get("stage")=="ik" and remaining is not None:
            left=max(0.,remaining-(time.monotonic()-self._event_time))
            label+=f" · current robot budget remaining: {left:.0f} s"
        elif self._event.get("stage")=="geometry" and remaining is not None:
            label+=f" · estimated remaining passes on current surface: ~{remaining:.0f} s"
        elif self._event.get("stage")=="complete":
            label+=" · finished"
        else:
            label+=" · remaining time not yet known"
        if self._screen_started is not None and self._event.get("stage") not in ("complete","screen"):
            label+=f" · screen timeout remaining: {max(0.,150.-(time.monotonic()-self._screen_started)):.0f} s"
        self.time_label.setText(label)

    def request_cancel(self):
        if not self._finished and self.cancel_button.isEnabled():
            self.cancel_button.setEnabled(False)
            self.log.appendPlainText("Cancellation requested; waiting for the current operation to stop.")
            self._cancel()

    def reject(self):
        if self._finished:
            super().reject()
        else:
            self.request_cancel()

    def finish(self):
        self._finished=True
        self.timer.stop()
        self.tick()
        super().accept()


class _SurfaceItem(QListWidgetItem):
    def __init__(self,patch,count):
        super().__init__()
        self.patch=patch
        self.description=f"Surface {patch}  ({count} triangles)"
        self.rank=patch
        self.setText(self.description)

    def __lt__(self,other):
        return self.rank<other.rank


class StandardWaypointDialog(QDialog):
    def __init__(self, vertices, faces, labels, allowed, parent=None, *, world_product, camera, robot_bases, robot, allow_side_surface=False, recommended_methods=None, group_assignments=None, unresolved_patches=None):
        super().__init__(parent)
        self.setWindowTitle("Generate standard waypoints — select surfaces")
        self.labels=np.asarray(labels); self.allowed=np.asarray(allowed,bool)
        self.geometry_group_mode=group_assignments is not None
        self.unresolved_patches=set(unresolved_patches or ())
        if self.geometry_group_mode:
            from core.standard_waypoints import sync_surface_groups
            self.group_assignments=sync_surface_groups(set(self.labels[self.allowed].tolist()),group_assignments)
        else:
            self.group_assignments={}
        self._initial_geometry_groups=dict(self.group_assignments)
        self._group_edit_patch=None
        self.neighbors=patch_neighbors(faces,labels,allowed)
        self.items={}
        self.method_overrides={int(p):method for p,method in (recommended_methods or {}).items()
                               if method in METHOD_LABELS and (allow_side_surface or method!="side_surface")}
        self._initial_geometry_methods=dict(self.method_overrides)
        self.visible_patches=None
        self._visibility_key=None
        self._picked_visibility=None
        self._last_viewer_item=None
        self._checking_visibility=False
        self._closing=False
        self.plot=QtInteractor(self)
        layout=build_surface_selection_layout(self,self.plot,{k:v for k,v in METHOD_LABELS.items() if allow_side_surface or k!="side_surface"})
        self.group_id=layout.group_id
        self.group_hint=layout.group_hint
        self.group_id.valueChanged.connect(self.change_group_id)
        vertices=preview_world_points(vertices,world_product)
        self.mesh=pv.PolyData(vertices,np.column_stack((np.full(len(faces),3),faces)).ravel())
        self.mesh.cell_data["selection"]=np.zeros(len(faces),dtype=np.uint8)
        self.actor=self.plot.add_mesh(self.mesh,scalars="selection",
                                    cmap=["#656c73","#2ebba0","#b9c2cb","#ffbf55","#83f2da"],
                                    clim=[0,4],show_scalar_bar=False,preference="cell")
        self.view_summary=layout.view_summary
        self.show_all=layout.show_all
        self.select_group_button=None
        if self.geometry_group_mode:
            self.show_all.setChecked(True)
            self.select_group_button=QPushButton("Select highlighted group")
            self.select_group_button.clicked.connect(self.select_highlighted_group)
            self.group_hint.parentWidget().layout().addWidget(self.select_group_button)
            self.group_id.setToolTip("Assigned automatically by geometry. Edit any highlighted surface; IDs persist when unchecked.")
        self.list=layout.surface_list
        for patch in sorted(set(self.labels[self.allowed].tolist())):
            item=_SurfaceItem(patch,np.count_nonzero(self.allowed & (self.labels==patch)))
            item.setFlags(item.flags()|Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked); self.list.addItem(item); self.items[patch]=item
        self.list.itemChanged.connect(self.refresh)
        self.list.currentItemChanged.connect(self.on_list_highlight)
        self.show_all.toggled.connect(self.refresh)
        self.default_method=layout.default_method
        self.default_method.setToolTip("Contour: existing parallel section passes; Circular: rings or cylindrical cross-sections; Internal circular/helical: verified inward cylindrical surfaces with sampled gun insertion checks; Automatic: chooses internal circular for recognized bores, circular for round exterior faces, otherwise contour. Geometry Analysis suggestions appear as editable per-surface overrides; the default applies to surfaces without an override.")
        self.patch_method=layout.patch_method
        self.highlighted_label=layout.highlighted_label
        self.patch_method.setToolTip("Override the spray method for the highlighted surface only.")
        self.default_method.currentIndexChanged.connect(self.refresh)
        self.patch_method.currentIndexChanged.connect(self.change_patch_method)
        self.connected=layout.connected
        if self.geometry_group_mode:
            self.connected.setText("Include all surfaces in highlighted group")
            self.connected.setToolTip("Repeated 3D click checks or unchecks the entire assigned painting group.")
        self.visible_button=layout.visible_button; self.visible_button.setEnabled(False)
        self.visible_button.clicked.connect(self.select_visible)
        layout.select_all.clicked.connect(lambda checked=False:self.set_all(True))
        layout.clear.clicked.connect(lambda checked=False:self.set_all(False))
        self.summary=layout.summary
        buttons=layout.buttons
        self.ok=buttons.button(QDialogButtonBox.Ok)
        for button in buttons.buttons():
            button.installEventFilter(self)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject)
        iren=self.plot.iren.interactor
        self.picker=vtkCellPicker(); self.picker.SetTolerance(.0005); self.picker.InitializePickList(); self.picker.AddPickList(self.actor); self.picker.PickFromListOn()
        self.click_observer=SurfaceClickObserver(self.plot,self.on_surface_click)
        self.refresh()
        layout.world_label.setText(f"World X = {world_product[0,3]:.3f} m · {robot.upper()}")
        _view_controls(layout.view_row,self.plot,vertices,camera,robot_bases,lambda:robot)
        # Debounce camera motions, including programmatic camera buttons and
        # wheel zoom. Never perform OpenGL selection inside an interaction callback.
        self.visibility_timer=QTimer(self); self.visibility_timer.setSingleShot(True)
        self.visibility_timer.setInterval(160)
        self.visibility_timer.timeout.connect(self.update_visibility)
        self.observed_camera=self.plot.camera
        self.camera_id=self.observed_camera.AddObserver("ModifiedEvent",self.schedule_visibility)
        self.end_id=iren.AddObserver("EndInteractionEvent",self.schedule_visibility)
        self.configure_id=iren.AddObserver("ConfigureEvent",self.schedule_visibility)

    def keyPressEvent(self,event):
        if event.key() in (Qt.Key_Return,Qt.Key_Enter):
            if self.group_id.isEnabled() and self.group_id.hasFocus():
                self.group_id.interpretText()
            event.accept()
            return
        super().keyPressEvent(event)

    def eventFilter(self,watched,event):
        if event.type()==QEvent.KeyPress and event.key() in (Qt.Key_Return,Qt.Key_Enter):
            # Enter must never click Generate or Cancel, even when focused.
            event.accept()
            return True
        return super().eventFilter(watched,event)

    def showEvent(self,event):
        super().showEvent(event)
        if hasattr(self,"visibility_timer"):
            self.schedule_visibility()

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,"visibility_timer"):
            self.schedule_visibility()

    def schedule_visibility(self,*_):
        if not self._closing and not self._checking_visibility:
            self.visibility_timer.start()

    def camera_visibility_key(self):
        renderer=self.plot.renderer
        origin=renderer.GetOrigin(); size=renderer.GetSize()
        if min(size)<=1:
            return
        camera=renderer.GetActiveCamera()
        return (tuple(origin),tuple(size),camera.GetPosition(),camera.GetFocalPoint(),
             camera.GetViewUp(),camera.GetParallelProjection(),camera.GetParallelScale(),
             camera.GetViewAngle(),camera.GetClippingRange(),camera.GetWindowCenter())

    def update_visibility(self):
        if self._closing or not self.isVisible():
            return
        key=self.camera_visibility_key()
        if key is None or key==self._visibility_key:
            return
        renderer=self.plot.renderer
        origin,size=key[:2]
        self._checking_visibility=True
        try:
            # Real framebuffer cell-ID pass: occluded and off-screen triangles
            # do not appear in the result. Keep excluded geometry in the pass.
            selector=vtkHardwareSelector()
            selector.SetRenderer(renderer)
            selector.SetFieldAssociation(vtkDataObject.FIELD_ASSOCIATION_CELLS)
            selector.SetArea(origin[0],origin[1],origin[0]+size[0]-1,origin[1]+size[1]-1)
            self.visible_patches=visible_patch_ids(selector.Select(),self.actor,self.labels,self.allowed)
            if self._picked_visibility is not None and self._picked_visibility[0]==key:
                if self.visible_patches is not None:
                    self.visible_patches.add(self._picked_visibility[1])
            else:
                self._picked_visibility=None
            self._visibility_key=key
        except Exception:
            self.visible_patches=None
            self._visibility_key=None
        finally:
            try:
                self.refresh()
            finally:
                self._checking_visibility=False

    def update_surface_list(self,selected):
        states=surface_list_state(self.items,selected,self.visible_patches,self.show_all.isChecked())
        if self.geometry_group_mode:
            states.sort(key=lambda row:(self.group_assignments[row[0]],row[0]))
        blocked=self.list.blockSignals(True)
        try:
            for rank,(patch,state,shown) in enumerate(states):
                item=self.items[patch]; item.rank=rank
                suffix={"visible":" · In view","hidden":" · Out of view","unknown":""}[state]
                method=self.method_overrides.get(patch,self.default_method.currentData())
                group_suffix=f" · Group {self.group_assignments[patch]}" if patch in selected else ""
                method_text=METHOD_LABELS[method]
                if self.geometry_group_mode:
                    group_suffix=f"Group {self.group_assignments[patch]} · "
                    if patch in self.unresolved_patches and patch not in self.method_overrides:
                        method_text="Needs review"
                    item.setText(group_suffix+f"Surface {patch} · {method_text}"+suffix)
                else:
                    item.setText(f"Surface {patch}"+group_suffix+f" · {method_text}"+suffix)
                item.setToolTip(item.text()+" · "+item.description)
                item.setForeground(QBrush(QColor({"visible":"#75dfc6","hidden":"#8c9aa8","unknown":"#b9c2cb"}[state])))
            self.list.sortItems()
            for patch,_,shown in states:
                self.items[patch].setHidden(not shown)
        finally:
            self.list.blockSignals(blocked)
        visible=self.visible_patches
        self.visible_button.setEnabled(bool(visible))
        if visible is None:
            self.view_summary.setText("Camera visibility unavailable — showing all approved surfaces.")
        else:
            hidden_checked=len(selected-visible)
            self.view_summary.setText(f"{len(visible)} of {len(self.items)} approved surfaces in view"
                +(f" · {hidden_checked} selected outside view" if hidden_checked else ""))

    def select_visible(self):
        if self.visible_patches is None:
            return
        self.list.blockSignals(True)
        for patch in self.visible_patches:
            self.items[patch].setCheckState(Qt.Checked)
        self.list.blockSignals(False); self.refresh()

    def selected(self):
        return {patch for patch,item in self.items.items() if item.checkState()==Qt.Checked}

    def selected_methods(self):
        return {patch:self.method_overrides.get(patch,self.default_method.currentData())
                for patch in self.selected()}

    def selected_painting_groups(self):
        return {patch:self.group_assignments[patch] for patch in self.selected()}

    def geometry_group_edits(self):
        if not self.geometry_group_mode:return {}
        changes={}
        for p in self.items:
            edit={}
            if self.group_assignments[p]!=self._initial_geometry_groups[p]:edit["group_id"]=self.group_assignments[p]
            method=self.method_overrides.get(p)
            if method!=self._initial_geometry_methods.get(p):edit["method"]=method
            if edit:changes[p]=edit
        return changes

    def select_highlighted_group(self):
        current=self.list.currentItem()
        if current is None or current.isHidden():return
        gid=self.group_assignments[current.patch]
        blocked=self.list.blockSignals(True)
        try:
            for p,item in self.items.items():
                if self.group_assignments[p]==gid:item.setCheckState(Qt.Checked)
        finally:self.list.blockSignals(blocked)
        self.refresh()

    def change_group_id(self,value):
        current=self.list.currentItem()
        if (current is None or current.isHidden() or (not self.geometry_group_mode and current.checkState()!=Qt.Checked)
                or current.patch!=self._group_edit_patch or int(value)<1):
            return
        self.group_assignments[current.patch]=int(value)
        self.refresh()

    def change_patch_method(self,*_):
        current=self.list.currentItem()
        if current is None or current.isHidden():
            return
        method=self.patch_method.currentData()
        if method is None and self.geometry_group_mode:
            # "Use default" is an explicit method choice in the production list.
            self.method_overrides[current.patch]=self.default_method.currentData()
        elif method is None:
            self.method_overrides.pop(current.patch,None)
        else:
            self.method_overrides[current.patch]=method
        self.refresh()

    def set_all(self,state):
        self.list.blockSignals(True)
        for item in self.items.values(): item.setCheckState(Qt.Checked if state else Qt.Unchecked)
        self.list.blockSignals(False); self.refresh()

    def refresh(self,*_):
        from core.standard_waypoints import sync_surface_groups
        selected=self.selected()
        if not self.geometry_group_mode:
            self.group_assignments=sync_surface_groups(selected,self.group_assignments)
        self.update_surface_list(selected)
        colors=np.where(self.allowed,np.where(np.isin(self.labels,list(selected)),1,2),0).astype(np.uint8)
        current=self.list.currentItem()
        blocked=self.patch_method.blockSignals(True)
        highlighted=current is not None and not current.isHidden()
        self.highlighted_label.setText(f"Surface {current.patch} — spray method" if highlighted else "Highlighted surface method")
        self.patch_method.setEnabled(highlighted)
        method=self.method_overrides.get(current.patch) if current is not None else None
        self.patch_method.setCurrentIndex(max(0,self.patch_method.findData(method)))
        self.patch_method.blockSignals(blocked)
        if current is not None and not current.isHidden():
            colors[self.allowed&(self.labels==current.patch)]=4 if current.patch in selected else 3
        self.mesh.cell_data["selection"]=colors
        self.mesh.Modified(); self.plot.render()
        editable=highlighted and (self.geometry_group_mode or current.patch in selected)
        patch=current.patch if editable else None
        blocked=self.group_id.blockSignals(True)
        try:
            # A camera/visibility refresh must not replace a partially typed ID.
            if patch!=self._group_edit_patch or not self.group_id.hasFocus():
                self.group_id.setSpecialValueText("" if editable else "—")
                self.group_id.setMinimum(1 if editable else 0)
                self.group_id.setValue(self.group_assignments[patch] if editable else 0)
            self._group_edit_patch=patch
            self.group_id.setEnabled(editable)
        finally:
            self.group_id.blockSignals(blocked)
        self.group_hint.setText(f"Surface {patch} · press Enter to save" if editable else
                                ("Highlight any surface to edit its Group ID." if self.geometry_group_mode
                                 else "Highlight a checked surface to edit its Group ID."))
        assigned={self.group_assignments[p] for p in selected}
        message=f"{len(selected)} surfaces selected · {len(assigned)} groups"
        valid=bool(selected)
        if self.geometry_group_mode:
            from core.painting_geometry import mixed_painting_groups
            self.select_group_button.setEnabled(highlighted)
            unresolved=selected & self.unresolved_patches - set(self.method_overrides)
            mixed=mixed_painting_groups(self.selected_painting_groups(),self.selected_methods())
            if unresolved:
                message+=" · choose a method for review surfaces: "+", ".join(map(str,sorted(unresolved)))
            if mixed:
                message+=" · separate mixed surface types in groups: "+", ".join(map(str,mixed))
            valid=valid and not unresolved and not mixed
        self.summary.setWordWrap(True)
        self.summary.setText(message)
        self.ok.setEnabled(valid)

    def on_list_highlight(self,*_):
        self._last_viewer_item=None
        self.refresh()

    def on_surface_click(self,position):
        if self._closing or not self.isVisible():
            return
        render_size=self.plot.iren.interactor.GetRenderWindow().GetSize()
        pixel=framebuffer_position(position,(self.plot.width(),self.plot.height()),render_size)
        if (pixel is None or not self.picker.Pick(pixel[0],pixel[1],0,self.plot.renderer)
                or self.picker.GetActor()!=self.actor):
            self._last_viewer_item=None
            return
        face=int(self.picker.GetCellId())
        if not 0<=face<len(self.allowed) or not self.allowed[face]:
            self._last_viewer_item=None
            return
        patch=int(self.labels[face]); item=self.items[patch]
        if self.connected.isChecked() and self.geometry_group_mode:
            group={p for p,gid in self.group_assignments.items() if gid==self.group_assignments[patch]}
        else:
            group=connected_patches(patch,self.neighbors) if self.connected.isChecked() else {patch}
        # A successful cell pick is direct visibility evidence, even while
        # the camera's debounced visibility pass is still catching up.
        self._picked_visibility=(self.camera_visibility_key(),patch)
        if self.visible_patches is not None:
            self.visible_patches.add(patch)
        self._last_viewer_item=apply_surface_click(self.list,item,
            (self.items[p] for p in group),self._last_viewer_item)
        self.refresh()
        focus_surface_row(self.list,item)  # refresh can reorder the rows

    def done(self,result):
        self._closing=True
        self.visibility_timer.stop()
        self.observed_camera.RemoveObserver(self.camera_id)
        iren=self.plot.iren.interactor
        self.click_observer.close()
        iren.RemoveObserver(self.end_id); iren.RemoveObserver(self.configure_id)
        self.plot.close()
        super().done(result)


class StandardWaypointReport(QDialog):
    """Preview each installation's sample-level candidates before appending."""
    def __init__(self,vertices,faces,result,robot,report,parent=None, *, world_product,camera,robot_bases,progress_log=""):
        super().__init__(parent)
        from PySide6.QtWidgets import QComboBox,QTabWidget
        self.setWindowTitle("Standard waypoints — fixed-X numerical preview")
        self.resize(1100,680)
        self.result=result
        self.world_product=np.asarray(world_product,float).copy()
        self.preview_x=float(world_product[0,3])
        self.preview_camera=dict(camera)
        self.choice=None
        root=QVBoxLayout(self)
        note=QLabel("Light yellow: control waypoints not yet trajectory-analyzed. Numerical IK counts are in Results. "
                    "Surface: green = covered, amber = not fully covered. Finish Spray materializes guide samples.")
        note.setWordWrap(True); root.addWidget(note)
        row=QHBoxLayout(); root.addLayout(row,1)
        self.plot=QtInteractor(self); row.addWidget(self.plot,3)
        vertices=preview_world_points(vertices,world_product)
        self.preview_vertices=vertices.copy()
        mesh=pv.PolyData(vertices,np.column_stack((np.full(len(faces),3),faces)).ravel())
        self.coverage_mesh=mesh
        coverage=result.get("coverage")
        if coverage is not None:
            fraction=np.asarray(coverage["face_fraction"])
            target=np.asarray(coverage["target_mask"],bool)
            mesh.cell_data["coverage"]=np.where(target,np.where(fraction>=1.-1e-9,2,1),0)
            self.mesh_actor=self.plot.add_mesh(mesh,scalars="coverage",cmap=["#8291a2","#dca24c","#4c9885"],
                               clim=[0,2],show_scalar_bar=False,preference="cell",opacity=.65)
        else:
            self.mesh_actor=self.plot.add_mesh(mesh,color="#8291a2",opacity=.65)
        sidebar=QVBoxLayout(); row.addLayout(sidebar,2)
        self.robot=QComboBox(); self.robot.addItems(list(robot_bases)); self.robot.setCurrentText(robot)
        self.robot.setEnabled(self.robot.count()>1)
        sidebar.addWidget(QLabel("Preview robot")); sidebar.addWidget(self.robot)
        self.group=QComboBox()
        from core.standard_x_coverage import coverage_text
        recommendations=result.get("world_x_groups",{})
        for gid,info in sorted(recommendations.items(),key=lambda item:int(item[0])):
            self.group.addItem(f"Group {gid} — X {info['world_x_m']:.4f} m · {coverage_text(info['coverage_percent'],info['all_surface_samples_covered'])} surface coverage",gid)
        for gid in sorted(set(result.get("group_coverage",{}))-set(recommendations),key=int):
            self.group.addItem(f"Group {gid} — 0% surface coverage · no strokes",gid)
        if not self.group.count():
            self.group.addItem("All strokes — configured X",None)
        sidebar.addWidget(QLabel("Product World X / surface group")); sidebar.addWidget(self.group)
        tabs=QTabWidget()
        text=QPlainTextEdit(); text.setReadOnly(True); text.setPlainText("\n".join(report))
        tabs.addTab(text,"Results")
        terminal=QPlainTextEdit(); terminal.setReadOnly(True); terminal.setPlainText(progress_log)
        tabs.addTab(terminal,"Progress log")
        from ui.standard_coverage_graph import StandardCoverageGraph
        self.coverage_graph=StandardCoverageGraph(self)
        tabs.addTab(self.coverage_graph,"Coverage graph")
        if recommendations: tabs.setCurrentWidget(self.coverage_graph)
        sidebar.addWidget(tabs,1)
        sidebar.addWidget(QLabel(f"Append to active route: {robot.upper()}"))
        self.target_robot=robot
        all_button=QPushButton("Append all ideal strokes"); sidebar.addWidget(all_button)
        all_button.clicked.connect(lambda:self.choose("all"))
        candidate=QPushButton("Append all-point IK candidate strokes"); sidebar.addWidget(candidate)
        groups=(result["screen"] or {}).get(robot,[])
        candidate.setEnabled(any(g and all(x=="IK_CANDIDATE" for x in g) for g in groups))
        candidate.clicked.connect(lambda:self.choose("candidates"))
        cancel=QPushButton("Cancel"); sidebar.addWidget(cancel); cancel.clicked.connect(self.reject)
        self.actors=[]
        self.robot.currentTextChanged.connect(self.refresh)
        self.group.currentIndexChanged.connect(lambda _:self.refresh(self.robot.currentText()))
        _view_controls(sidebar,self.plot,self.preview_vertices,self.preview_camera,robot_bases,self.robot.currentText)
        self.refresh(robot)

    def refresh(self,name):
        for actor in self.actors: self.plot.remove_actor(actor,render=False)
        self.actors=[]
        from core.waypoint_display import UNANALYZED_COLOR
        gid=self.group.currentData()
        self.coverage_graph.set_group(gid,self.result.get("world_x_groups",{}).get(gid))
        pose=self.world_product.copy()
        if gid is not None:
            recommendation=self.result.get("world_x_groups",{}).get(gid)
            if recommendation is not None: pose[0,3]=recommendation["world_x_m"]
            coverage=self.result.get("group_coverage",{}).get(gid)
            if coverage is not None:
                fraction=np.asarray(coverage["face_fraction"])
                target=np.asarray(coverage["target_mask"],bool)
                self.coverage_mesh.cell_data["coverage"]=np.where(target,np.where(fraction>=1.-1e-9,2,1),0)
        shift=1000.*(pose[0,3]-self.world_product[0,3])
        delta=1000.*(pose[0,3]-self.preview_x)
        self.mesh_actor.SetPosition(float(shift),0.,0.)
        if delta:
            self.preview_vertices[:,0]+=delta
            for key in ("position","focal"):
                self.preview_camera[key]=np.asarray(self.preview_camera[key],float)+[delta,0.,0.]
            camera=self.plot.camera
            camera.SetPosition(*(np.asarray(camera.GetPosition())+[delta,0.,0.]))
            camera.SetFocalPoint(*(np.asarray(camera.GetFocalPoint())+[delta,0.,0.]))
            self.preview_x=float(pose[0,3])
        samples=[]
        for s in self.result["strokes"]:
            if gid is not None and str(s["surface_group_id"])!=gid:
                continue
            indexes=s.get("control_indices",list(range(len(s["points"]))))
            samples.extend(s["points"][index]["surface"] for index in indexes)
            guide=preview_world_points([p["surface"] for p in s["points"]],pose)
            if len(guide)>1:
                line=pv.PolyData(guide)
                line.lines=np.asarray([len(guide),*range(len(guide))],dtype=np.int64)
                self.actors.append(self.plot.add_mesh(line,color="#ffffff" if not s.get("coverage_repair") else "#fbbf24",
                    opacity=.45,line_width=2,reset_camera=False,pickable=False,render=False))
        if samples:
            self.actors.append(self.plot.add_points(preview_world_points(samples,pose),
                color=UNANALYZED_COLOR,point_size=7,render_points_as_spheres=True,reset_camera=False,render=False))
        self.plot.renderer.ResetCameraClippingRange()
        self.plot.render()

    def choose(self,choice):
        self.choice=choice; self.accept()

    def done(self,result):
        self.plot.close()
        super().done(result)

