"""Isolated CAD patch selection; never changes the main route viewer."""
import json
import time
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkCellPicker
from PySide6.QtCore import Qt,QTimer
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,
    QListWidget,QListWidgetItem,QDialogButtonBox,QCheckBox,QProgressBar,QPlainTextEdit)
from core.standard_waypoints import (patch_neighbors,connected_patches,preview_world_points,PROGRESS_PREFIX)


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
        self.setWindowTitle("Generating standard waypoints")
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


class StandardWaypointDialog(QDialog):
    def __init__(self, vertices, faces, labels, allowed, parent=None, *, world_product, camera, robot_bases, robot):
        super().__init__(parent)
        self.setWindowTitle("Generate standard waypoints — select surfaces")
        self.resize(1050,650)
        self.labels=np.asarray(labels); self.allowed=np.asarray(allowed,bool)
        self.neighbors=patch_neighbors(faces,labels,allowed)
        self.items={}
        root=QVBoxLayout(self)
        root.addWidget(QLabel("Click a surface to toggle its CAD patch. Orbit by dragging. Only approved paintable faces can be selected."))
        row=QHBoxLayout(); root.addLayout(row,1)
        self.plot=QtInteractor(self)
        row.addWidget(self.plot,3)
        vertices=preview_world_points(vertices,world_product)
        self.mesh=pv.PolyData(vertices,np.column_stack((np.full(len(faces),3),faces)).ravel())
        self.mesh.cell_data["selection"]=np.zeros(len(faces),dtype=np.uint8)
        self.actor=self.plot.add_mesh(self.mesh,scalars="selection",cmap=["#656c73","#2ebba0","#b9c2cb"],
                                    clim=[0,2],show_scalar_bar=False,preference="cell")
        sidebar=QVBoxLayout(); row.addLayout(sidebar,1)
        self.list=QListWidget(); sidebar.addWidget(self.list)
        for patch in sorted(set(self.labels[self.allowed].tolist())):
            item=QListWidgetItem(f"Surface {patch}  ({np.count_nonzero(self.allowed & (self.labels==patch))} triangles)")
            item.setFlags(item.flags()|Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked); self.list.addItem(item); self.items[patch]=item
        self.list.itemChanged.connect(self.refresh)
        self.connected=QCheckBox("Include connected approved patches")
        sidebar.addWidget(self.connected)
        for label,state in (("Select all approved",True),("Clear selection",False)):
            button=QPushButton(label); sidebar.addWidget(button)
            button.clicked.connect(lambda checked=False,s=state:self.set_all(s))
        self.summary=QLabel(); sidebar.addWidget(self.summary)
        buttons=QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Generate and screen")
        self.ok=buttons.button(QDialogButtonBox.Ok)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject); root.addWidget(buttons)
        self.press=None
        iren=self.plot.iren.interactor
        self.press_id=iren.AddObserver("LeftButtonPressEvent",self.on_press,1.0)
        self.release_id=iren.AddObserver("LeftButtonReleaseEvent",self.on_release,1.0)
        self.picker=vtkCellPicker(); self.picker.SetTolerance(.0005); self.picker.InitializePickList(); self.picker.AddPickList(self.actor); self.picker.PickFromListOn()
        self.refresh()
        sidebar.addWidget(QLabel(f"World X = {world_product[0,3]:.3f} m · {robot.upper()}"))
        _view_controls(sidebar,self.plot,vertices,camera,robot_bases,lambda:robot)

    def selected(self):
        return {patch for patch,item in self.items.items() if item.checkState()==Qt.Checked}

    def set_all(self,state):
        self.list.blockSignals(True)
        for item in self.items.values(): item.setCheckState(Qt.Checked if state else Qt.Unchecked)
        self.list.blockSignals(False); self.refresh()

    def refresh(self,*_):
        selected=self.selected()
        self.mesh.cell_data["selection"]=np.where(self.allowed,np.where(np.isin(self.labels,list(selected)),1,2),0).astype(np.uint8)
        self.mesh.Modified(); self.plot.render()
        self.summary.setText(f"{len(selected)} surfaces selected")
        self.ok.setEnabled(bool(selected))

    def on_press(self,obj,event):
        self.press=tuple(obj.GetEventPosition())

    def on_release(self,obj,event):
        position=tuple(obj.GetEventPosition())
        if self.press is None or max(abs(a-b) for a,b in zip(self.press,position))>5:
            return
        if not self.picker.Pick(position[0],position[1],0,self.plot.renderer): return
        if self.picker.GetActor()!=self.actor: return
        face=int(self.picker.GetCellId())
        if not 0<=face<len(self.allowed) or not self.allowed[face]: return
        patch=int(self.labels[face]); item=self.items[patch]
        state=Qt.Unchecked if item.checkState()==Qt.Checked else Qt.Checked
        group=connected_patches(patch,self.neighbors) if self.connected.isChecked() else {patch}
        self.list.blockSignals(True)
        for p in group: self.items[p].setCheckState(state)
        self.list.blockSignals(False); self.refresh()

    def done(self,result):
        iren=self.plot.iren.interactor
        iren.RemoveObserver(self.press_id); iren.RemoveObserver(self.release_id)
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
        root.addWidget(QLabel("Green: IK candidate   Orange: unresolved   Gray: untested / no model. Numerical only — not collision certified."))
        row=QHBoxLayout(); root.addLayout(row,1)
        self.plot=QtInteractor(self); row.addWidget(self.plot,3)
        vertices=preview_world_points(vertices,world_product)
        mesh=pv.PolyData(vertices,np.column_stack((np.full(len(faces),3),faces)).ravel())
        self.plot.add_mesh(mesh,color="#8291a2",opacity=.65)
        sidebar=QVBoxLayout(); row.addLayout(sidebar,2)
        self.robot=QComboBox(); self.robot.addItems(["robot1","robot2","robot3"]); self.robot.setCurrentText(robot)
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
        groups=(self.result["screen"] or {}).get(name)
        colors={"IK_CANDIDATE":"#2ebba0","UNRESOLVED":"#f59e0b","UNTESTED":"#b0b7c0"}
        samples={k:[] for k in colors}
        for i,s in enumerate(self.result["strokes"]):
            states=groups[i] if groups is not None else ["UNTESTED"]*len(s["points"])
            for point,state in zip(s["points"],states):
                samples[state].append(point["surface"])
        for state,points in samples.items():
            if points:
                self.actors.append(self.plot.add_points(preview_world_points(points,self.world_product),color=colors[state],
                    point_size=7,render_points_as_spheres=True,reset_camera=False))
        self.plot.render()

    def choose(self,choice):
        self.choice=choice; self.accept()

    def done(self,result):
        self.plot.close()
        super().done(result)
