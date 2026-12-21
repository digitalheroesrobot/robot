"""Isolated CAD patch selection; never changes the main route viewer."""
import json
import time
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkCellPicker,vtkHardwareSelector
from vtkmodules.vtkCommonDataModel import vtkDataObject
from PySide6.QtCore import Qt,QTimer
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
    def __init__(self, vertices, faces, labels, allowed, parent=None, *, world_product, camera, robot_bases, robot, painting_groups=False):
        super().__init__(parent)
        self.setWindowTitle("Generate conveyor waypoints — assign painting groups" if painting_groups else "Generate standard waypoints — select surfaces")
        self.group_assignments={}
        self.grouping_enabled=painting_groups
        self.labels=np.asarray(labels); self.allowed=np.asarray(allowed,bool)
        self.neighbors=patch_neighbors(faces,labels,allowed)
        self.items={}
        self.method_overrides={}
        self.visible_patches=None
        self._visibility_key=None
        self._picked_visibility=None
        self._last_viewer_item=None
        self._checking_visibility=False
        self._closing=False
        self.plot=QtInteractor(self)
        layout=build_surface_selection_layout(self,self.plot,METHOD_LABELS,painting_groups=painting_groups)
        self.group_id=layout.group_id
        if self.group_id is not None:
            self.group_id.valueChanged.connect(self.change_group_id)
        vertices=preview_world_points(vertices,world_product)
        self.mesh=pv.PolyData(vertices,np.column_stack((np.full(len(faces),3),faces)).ravel())
        self.mesh.cell_data["selection"]=np.zeros(len(faces),dtype=np.uint8)
        self.actor=self.plot.add_mesh(self.mesh,scalars="selection",
                                    cmap=["#656c73","#2ebba0","#b9c2cb","#ffbf55","#83f2da"],
                                    clim=[0,4],show_scalar_bar=False,preference="cell")
        self.view_summary=layout.view_summary
        self.show_all=layout.show_all
        self.list=layout.surface_list
        for patch in sorted(set(self.labels[self.allowed].tolist())):
            item=_SurfaceItem(patch,np.count_nonzero(self.allowed & (self.labels==patch)))
            item.setFlags(item.flags()|Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked); self.list.addItem(item); self.items[patch]=item
        self.list.itemChanged.connect(self.refresh)
        self.list.currentItemChanged.connect(self.on_list_highlight)
        self.show_all.toggled.connect(self.refresh)
        self.default_method=layout.default_method
        self.default_method.setToolTip("Contour: existing parallel section passes; Circular: rings or cylindrical cross-sections; Internal circular/helical: verified inward cylindrical surfaces with sampled gun insertion checks; Automatic: chooses internal circular for recognized bores, circular for round exterior faces, otherwise contour.")
        self.patch_method=layout.patch_method
        self.highlighted_label=layout.highlighted_label
        self.patch_method.setToolTip("Override the spray method for the highlighted surface only.")
        self.default_method.currentIndexChanged.connect(self.refresh)
        self.patch_method.currentIndexChanged.connect(self.change_patch_method)
        self.connected=layout.connected
        self.visible_button=layout.visible_button; self.visible_button.setEnabled(False)
        self.visible_button.clicked.connect(self.select_visible)
        layout.select_all.clicked.connect(lambda checked=False:self.set_all(True))
        layout.clear.clicked.connect(lambda checked=False:self.set_all(False))
        self.summary=layout.summary
        buttons=layout.buttons
        self.ok=buttons.button(QDialogButtonBox.Ok)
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
        blocked=self.list.blockSignals(True)
        try:
            for rank,(patch,state,shown) in enumerate(states):
                item=self.items[patch]; item.rank=rank
                suffix={"visible":" · In view","hidden":" · Out of view","unknown":""}[state]
                method=self.method_overrides.get(patch,self.default_method.currentData())
                group_suffix=(f" · Group {self.group_assignments[patch]}" if patch in self.group_assignments else " · Unassigned") if self.grouping_enabled else ""
                item.setText(f"Surface {patch}"+group_suffix+f" · {METHOD_LABELS[method]}"+suffix)
                item.setToolTip(item.description+" · "+METHOD_LABELS[method]+suffix)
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

    def change_group_id(self,value):
        current=self.list.currentItem()
        if current is None or current.isHidden():
            return
        if value>0:
            self.group_assignments[current.patch]=int(value)
        else:
            self.group_assignments.pop(current.patch,None)
        self.refresh()

    def change_patch_method(self,*_):
        current=self.list.currentItem()
        if current is None or current.isHidden():
            return
        method=self.patch_method.currentData()
        if method is None:
            self.method_overrides.pop(current.patch,None)
        else:
            self.method_overrides[current.patch]=method
        self.refresh()

    def set_all(self,state):
        self.list.blockSignals(True)
        for item in self.items.values(): item.setCheckState(Qt.Checked if state else Qt.Unchecked)
        self.list.blockSignals(False); self.refresh()

    def refresh(self,*_):
        selected=self.selected()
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
        if self.group_id is not None:
            blocked=self.group_id.blockSignals(True)
            self.group_id.setEnabled(highlighted)
            self.group_id.setValue(self.group_assignments.get(current.patch,0) if highlighted else 0)
            self.group_id.blockSignals(blocked)
        missing=selected-self.group_assignments.keys() if self.grouping_enabled else set()
        assigned={self.group_assignments[p] for p in selected if p in self.group_assignments}
        self.summary.setText(f"{len(selected)} surfaces selected"+(f" · {len(assigned)} groups · {len(missing)} unassigned" if self.grouping_enabled else ""))
        self.ok.setEnabled(bool(selected) and not missing)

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
        self.world_product=world_product
        self.choice=None
        root=QVBoxLayout(self)
        note=QLabel("Light yellow: control waypoints not yet trajectory-analyzed. Numerical IK counts are in Results. "
                    "Surface: green = covered, amber = not fully covered. Finish Spray materializes guide samples.")
        note.setWordWrap(True); root.addWidget(note)
        row=QHBoxLayout(); root.addLayout(row,1)
        self.plot=QtInteractor(self); row.addWidget(self.plot,3)
        vertices=preview_world_points(vertices,world_product)
        mesh=pv.PolyData(vertices,np.column_stack((np.full(len(faces),3),faces)).ravel())
        coverage=result.get("coverage")
        if coverage is not None:
            fraction=np.asarray(coverage["face_fraction"])
            target=np.asarray(coverage["target_mask"],bool)
            mesh.cell_data["coverage"]=np.where(target,np.where(fraction>=1.-1e-9,2,1),0)
            self.plot.add_mesh(mesh,scalars="coverage",cmap=["#8291a2","#dca24c","#4c9885"],
                               clim=[0,2],show_scalar_bar=False,preference="cell",opacity=.65)
        else:
            self.plot.add_mesh(mesh,color="#8291a2",opacity=.65)
        sidebar=QVBoxLayout(); row.addLayout(sidebar,2)
        self.robot=QComboBox(); self.robot.addItems(list(robot_bases)); self.robot.setCurrentText(robot)
        self.robot.setEnabled(self.robot.count()>1)
        sidebar.addWidget(QLabel("Preview robot")); sidebar.addWidget(self.robot)
        tabs=QTabWidget()
        text=QPlainTextEdit(); text.setReadOnly(True); text.setPlainText("\n".join(report))
        tabs.addTab(text,"Results")
        terminal=QPlainTextEdit(); terminal.setReadOnly(True); terminal.setPlainText(progress_log)
        tabs.addTab(terminal,"Progress log")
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
        self.refresh(robot)
        _view_controls(sidebar,self.plot,vertices,camera,robot_bases,self.robot.currentText)

    def refresh(self,name):
        for actor in self.actors: self.plot.remove_actor(actor,render=False)
        self.actors=[]
        from core.waypoint_display import UNANALYZED_COLOR
        samples=[]
        for s in self.result["strokes"]:
            indexes=s.get("control_indices",list(range(len(s["points"]))))
            samples.extend(s["points"][index]["surface"] for index in indexes)
            guide=preview_world_points([p["surface"] for p in s["points"]],self.world_product)
            if len(guide)>1:
                line=pv.PolyData(guide)
                line.lines=np.asarray([len(guide),*range(len(guide))],dtype=np.int64)
                self.actors.append(self.plot.add_mesh(line,color="#ffffff" if not s.get("coverage_repair") else "#fbbf24",
                    opacity=.45,line_width=2,reset_camera=False,pickable=False,render=False))
        if samples:
            self.actors.append(self.plot.add_points(preview_world_points(samples,self.world_product),
                color=UNANALYZED_COLOR,point_size=7,render_points_as_spheres=True,reset_camera=False,render=False))
        self.plot.render()

    def choose(self,choice):
        self.choice=choice; self.accept()

    def done(self,result):
        self.plot.close()
        super().done(result)


class ConveyorWaypointReport(QDialog):
    """Read-only Robot 1 group preview at each candidate's actual starting X."""
    def __init__(self,vertices,faces,result,parent=None,*,world_product,camera,robot_bases,progress_log=""):
        super().__init__(parent)
        from PySide6.QtWidgets import QComboBox,QTabWidget
        self.setWindowTitle("Robot 1 — automatic conveyor X-window preview")
        self.resize(1180,760)
        self.result=result
        self.preview=result["automatic_conveyor"]
        self.product=np.asarray(world_product,float).copy()
        self.vertices=np.asarray(vertices,float)
        self.faces=np.column_stack((np.full(len(faces),3),faces)).ravel()
        self.camera=camera; self.robot_bases=robot_bases
        root=QVBoxLayout(self)
        note=QLabel("NUMERICAL PREVIEW ONLY — Moving-scene collision, continuous controller timing, "
                    "and spray-off transfers have not passed Analyse Trajectory 2. No export or motion is enabled.")
        note.setStyleSheet("color: #D97706; font-weight: bold;")
        note.setWordWrap(True); root.addWidget(note)
        row=QHBoxLayout(); root.addLayout(row,1)
        self.plot=QtInteractor(self); row.addWidget(self.plot,3)
        sidebar=QVBoxLayout(); row.addLayout(sidebar,2)
        p=self.preview
        self.group=QComboBox()
        self.group_summaries=p.get("painting_group_summaries")
        if self.group_summaries is not None:
            for g in self.group_summaries:
                x="No complete window" if g["start_x"] is None else f"X {g['start_x']*1000:.1f} mm"
                self.group.addItem(f"Group {g['group_id']} · {x}")
        else:
            for n,g in enumerate(p["groups"],1):
                self.group.addItem(f"Group {n} · Surface {g['patch_id']} · X {g['start_x']*1000:.1f} mm")
        if not (self.group_summaries or p["groups"]):
            self.group.addItem("No scheduled numerical group")
            self.group.setEnabled(False)
        sidebar.addWidget(QLabel("Preview at starting product X")); sidebar.addWidget(self.group)
        self.details=QLabel(); self.details.setWordWrap(True); sidebar.addWidget(self.details)
        tabs=QTabWidget(); sidebar.addWidget(tabs,1)
        lines=[
            "Robot 1 only · hypothetical new product at configured entry X",
            f"Conveyor: {p['conveyor_speed_mm_s']:.1f} mm/s, +World X",
            f"Configured painting speed: {p['painting_speed_mm_s']:.1f} mm/s",
            f"Entry/exit: {p['entry_x_m']*1000:.1f} / {p['exit_x_m']*1000:.1f} mm",
            f"Source waypoints scheduled: {p['scheduled_source_waypoints']}/{p['source_waypoints']}",
            f"Source edges scheduled: {p['planned_edges']}/{p['source_edges']}",
            f"Numerical schedule complete: {'YES' if p['complete_numerical_schedule'] else 'NO'}",
            f"Ideal selected-surface coverage: {result['coverage']['after_percent']:.2f}%",
            f"Scheduled candidate geometric coverage (not motion certified): "
            f"{p.get('geometric_candidate_coverage_percent',0) if p.get('geometric_candidate_all_samples_covered') else min(99.99,p.get('geometric_candidate_coverage_percent',0)):.2f}%",
            f"Search {p['elapsed_s']:.1f}s · backend {p['backend']} · {p['gpu_calls']} GPU calls",
            "Transfer durations are joint-rate lower bounds only. Actual cycle time is not validated.",
            "", "User-defined painting groups:" if self.group_summaries is not None else "Candidate strokes:"]
        if self.group_summaries is not None:
            for g in self.group_summaries:
                area=g.get("geometric_coverage_percent")
                percent="not measured" if area is None else f"{area:.2f}%"
                lines.append(f"Group {g['group_id']} · surfaces {g['surface_ids']} · "
                    f"{g['scheduled_waypoints']}/{g['source_waypoints']} waypoints · "
                    f"{g['scheduled_strokes']}/{g['source_strokes']} strokes · geometric coverage {percent}")
                if g["start_x"] is not None:
                    lines.append(f"  X {g['start_x']*1000:.1f}–{g['end_x']*1000:.1f} mm · "
                        f"t {g['start_s']:.3f}–{g['end_s']:.3f} s · paint {g['paint_time_s']:.3f}s · "
                        f"transfer lower bound {g['transfer_lower_bound_s']:.3f}s / available {g['available_transfer_s']:.3f}s")
                    lines.append(f"  Product travel {g['distance_m']*1000:.1f} mm · internal transfer lower bound {g['internal_transfer_lower_bound_s']:.3f}s")
                    lines.append(f"  Gap from previous end {g['distance_from_previous_end_m']*1000:.1f} mm · "
                        f"selected speed {g['min_selected_speed_mm_s']:.1f}–{g['max_selected_speed_mm_s']:.1f} mm/s")
                    if g["available_paint_time_s"] is not None:
                        required=g["minimum_average_speed_mm_s"]
                        speed_text="unavailable" if required is None else f"{required:.1f} mm/s"
                        lines.append(f"  Available group time {g['available_group_time_s']:.3f}s · paint time budget "
                            f"{g['available_paint_time_s']:.3f}s · minimum average speed {speed_text} (optimistic)")
                    else:
                        lines.append("  Stationary product: no conveyor-imposed paint deadline.")
                if g["missing_geometry_surfaces"]:
                    lines.append(f"  No generated stroke for surfaces {g['missing_geometry_surfaces']}")
                if g.get("schedule_requires_revalidation"):
                    lines.append("  Timing invalidated by post-search geometric rejection.")
            lines.append("\nContinuous spray strokes (separate, never joined):")
        for n,g in enumerate(p["groups"],1):
            lines.append(f"{n}. Group {g.get('painting_group_id',n)} · Surface {g['patch_id']} · {g['waypoint_count']} samples · "
                         f"X {g['start_x']*1000:.1f}–{g['end_x']*1000:.1f} mm · "
                         f"{g['duration_s']:.3f}s · {g['speed_mm_s']:.1f} mm/s · t {g['start_s']:.3f}–{g['end_s']:.3f}s")
        lines.append("\nUnscheduled source strokes (not discarded):")
        lines.extend(f"Surface {g['patch_id']} · source stroke {g['stroke_index']+1}, "
                     f"points {g['first']+1}–{g['last']+1}: {g['reason']}" for g in p["unresolved"])
        report=QPlainTextEdit(); report.setReadOnly(True); report.setPlainText("\n".join(lines))
        tabs.addTab(report,"Schedule")
        terminal=QPlainTextEdit(); terminal.setReadOnly(True); terminal.setPlainText(progress_log)
        tabs.addTab(terminal,"Progress log")
        close=QPushButton("Close preview"); sidebar.addWidget(close); close.clicked.connect(self.reject)
        self.group.currentIndexChanged.connect(self.refresh)
        self.refresh(0)

    def refresh(self,index):
        self.plot.clear()
        product=self.product.copy()
        groups=self.preview["groups"]
        if self.group_summaries is not None:
            summary=self.group_summaries[index] if 0<=index<len(self.group_summaries) else None
            strokes=[g for g in groups if summary and g.get("painting_group_id")==summary["group_id"]]
        else:
            summary=None
            strokes=[groups[index]] if 0<=index<len(groups) else []
        if strokes:
            product[0,3]=strokes[0]["start_x"]
        vertices=preview_world_points(self.vertices,product)
        mesh=pv.PolyData(vertices,self.faces)
        self.plot.add_mesh(mesh,color="#8291a2",opacity=.65)
        for group in strokes:
            stroke=self.result["strokes"][group["stroke_index"]]
            points=stroke["points"][group["first"]:group["last"]+1]
            # The yellow paths share the displayed group start pose, so all
            # group geometry is visible. Cyan paths are time-shifted separately.
            surface=preview_world_points([p["surface"] for p in points],product)
            nozzle=preview_world_points([p["nozzle"] for p in points],product)
            line=pv.PolyData(nozzle)
            line.lines=np.asarray([len(nozzle),*range(len(nozzle))],dtype=np.int64)
            self.plot.add_mesh(line,color="#fbbf24",line_width=3)
            self.plot.add_points(surface,color="#fbbf24",point_size=7,render_points_as_spheres=True)
            length=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(nozzle,axis=0),axis=1))]
            if length[-1]>0.:
                moving=nozzle.copy()
                moving[:,0]+=1000.*(group["start_x"]-product[0,3]+(group["end_x"]-group["start_x"])*length/length[-1])
                trace=pv.PolyData(moving)
                trace.lines=line.lines.copy()
                self.plot.add_mesh(trace,color="#22d3ee",line_width=2)
        if summary:
            area=summary.get("geometric_coverage_percent")
            text="not measured" if area is None else f"{area:.2f}%"
            self.details.setText(f"Group {summary['group_id']}: {summary['scheduled_waypoints']}/{summary['source_waypoints']} "
                f"waypoints, geometric coverage {text}. Yellow: group geometry at start X; cyan: nominal moving TCP traces. "
                "Disconnected strokes are not joined.")
        elif strokes:
            self.details.setText(f"{strokes[0]['waypoint_count']} connected numerical candidates. Yellow: start-pose path; cyan: nominal moving TCP trace.")
        else:
            self.details.setText("No complete numerical group found; all selected geometry remains available in the original workflow.")
        base=np.asarray(self.robot_bases["robot1"])[:3,3]*1000.
        self.plot.add_points(np.asarray([base]),color="#22d3ee",point_size=11,render_points_as_spheres=True)
        self.plot.add_axes()
        _robot_view(self.plot,vertices,self.robot_bases["robot1"])
        self.plot.render()

    def done(self,result):
        self.plot.close()
        super().done(result)
