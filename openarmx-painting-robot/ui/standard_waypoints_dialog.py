"""Isolated CAD patch selection; never changes the main route viewer."""
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkCellPicker
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,
    QListWidget,QListWidgetItem,QDialogButtonBox,QCheckBox)
from core.standard_waypoints import patch_neighbors,connected_patches


class StandardWaypointDialog(QDialog):
    def __init__(self, vertices, faces, labels, allowed, parent=None):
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
    def __init__(self,vertices,faces,result,robot,report,parent=None):
        super().__init__(parent)
        from PySide6.QtWidgets import QComboBox,QPlainTextEdit
        self.setWindowTitle("Standard waypoints — fixed-X numerical preview")
        self.resize(1100,680)
        self.result=result
        self.choice=None
        root=QVBoxLayout(self)
        root.addWidget(QLabel("Green: IK candidate   Orange: unresolved   Gray: untested / no model. Numerical only — not collision certified."))
        row=QHBoxLayout(); root.addLayout(row,1)
        self.plot=QtInteractor(self); row.addWidget(self.plot,3)
        mesh=pv.PolyData(vertices,np.column_stack((np.full(len(faces),3),faces)).ravel())
        self.plot.add_mesh(mesh,color="#8291a2",opacity=.65)
        sidebar=QVBoxLayout(); row.addLayout(sidebar,2)
        self.robot=QComboBox(); self.robot.addItems(["robot1","robot2","robot3"]); self.robot.setCurrentText(robot)
        sidebar.addWidget(QLabel("Preview robot")); sidebar.addWidget(self.robot)
        text=QPlainTextEdit(); text.setReadOnly(True); text.setPlainText("\n".join(report)); sidebar.addWidget(text,1)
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
        self.refresh(robot); self.plot.reset_camera()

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
                self.actors.append(self.plot.add_points(np.asarray(points),color=colors[state],
                    point_size=7,render_points_as_spheres=True,reset_camera=False))
        self.plot.render()

    def choose(self,choice):
        self.choice=choice; self.accept()

    def done(self,result):
        self.plot.close()
        super().done(result)
