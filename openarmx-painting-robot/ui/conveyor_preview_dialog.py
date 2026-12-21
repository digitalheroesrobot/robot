"""Independent offline 3D preview. No MoveIt requests, robot control or settings writes."""
import math
import time

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                              QPushButton, QSlider, QComboBox, QCheckBox)
from scipy.spatial.transform import Rotation
from vtkmodules.vtkCommonMath import vtkMatrix4x4

from core.conveyor_preview import points_to_world


def vtk_matrix(values):
    result = vtkMatrix4x4()
    for i in range(4):
        for j in range(4):
            result.SetElement(i,j,float(values[i,j]))
    return result


class ConveyorPreviewDialog(QDialog):
    def __init__(self, parent, preview, mesh, source_scale_m, world_robot, reference):
        super().__init__(parent)
        self.setWindowTitle("Conveyor trajectory — offline visualization")
        self.resize(1100,740)
        self.preview = preview
        self.world_robot = world_robot
        self.reference = reference
        self.current_s = 0.
        self._closed = False
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._advance)
        layout = QVBoxLayout(self)
        warning = QLabel("KINEMATIC PREVIEW ONLY — no robot motion commands; moving collisions and spray-off transfers are not validated.")
        warning.setWordWrap(True)
        layout.addWidget(warning)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.plotter = QtInteractor(self)
        layout.addWidget(self.plotter.interactor,1)
        self.plotter.set_background("#14202a")
        self.plotter.add_axes()

        # Copy CAD mesh. Main window product, paint data and settings are untouched.
        product = pv.wrap(mesh).copy(deep=True)
        product.points = np.asarray(product.points,dtype=float)*float(source_scale_m)
        self.product_actor = self.plotter.add_mesh(product,color="#BBC6D0",
            opacity=.85,show_edges=False,pickable=False,render=False)
        self.product_actor.SetUserMatrix(vtk_matrix(preview.product_pose(reference,0.)))

        colors = ("#48D597","#58B5FF","#F3BA63","#C79AFF","#EF839E")
        self.paths = []
        self.groups = QComboBox()
        self.groups.addItem("Jump to group start",None)
        for index,group in enumerate(preview.groups):
            points = points_to_world(group.positions,world_robot)
            color = colors[index % len(colors)]
            point_actor = self.plotter.add_mesh(pv.PolyData(points),color=color,
                style="points",point_size=7,render_points_as_spheres=True,
                pickable=False,render=False)
            line_actor = None
            if len(points)>1:
                line = pv.PolyData(points)
                line.lines = np.asarray([len(points),*range(len(points))],dtype=np.int64)
                line_actor = self.plotter.add_mesh(line,color=color,line_width=2,
                    lighting=False,pickable=False,render=False)
            self.paths.append((group.group_id,point_actor,line_actor))
            self.groups.addItem(f"Group {group.group_id} | X={preview.entry_x_m*1000+preview.speed_m_s*1000*group.times[0]:.3f} mm",float(group.times[0]))

        # Reference point and direction of the real robot base; not a robot model.
        base=world_robot[:3,3]
        self.plotter.add_mesh(pv.Sphere(radius=.012,center=base),
            color="#D8D8D8",pickable=False,render=False)
        self.plotter.add_point_labels([base],[f"{preview.robot.upper()} base"],
            show_points=False,font_size=11,always_visible=True,render=False)
        # Mark TCP and exact +Z spray axis; axis length is purely illustrative.
        self.tcp_actor=self.plotter.add_mesh(pv.Sphere(radius=.006),
            color="#FFED83",pickable=False,render=False)
        self.axis_actor=self.plotter.add_mesh(pv.Arrow(start=(0,0,0),
            direction=(0,0,1),scale=.04),color="#FFED83",pickable=False,render=False)
        self.tcp_actor.SetVisibility(False)
        self.axis_actor.SetVisibility(False)
        self.plotter.show_grid(xlabel="World X (m)",ylabel="World Y (m)",zlabel="World Z (m)")
        self.groups.currentIndexChanged.connect(self._jump_group)
        controls = QHBoxLayout()
        self.play = QPushButton("Play")
        self.play.clicked.connect(self._toggle)
        controls.addWidget(self.play)
        for label, callback in (("Previous waypoint",lambda: self._step(-1)),
                                ("Next waypoint",lambda: self._step(1)),
                                ("Reset to entry",lambda: self._seek(0.))):
            button = QPushButton(label)
            button.clicked.connect(callback)
            controls.addWidget(button)
        controls.addWidget(self.groups,1)
        self.all_paths = QCheckBox("Show all group paths")
        self.all_paths.setChecked(True)
        self.all_paths.toggled.connect(lambda _: self._show(self.current_s))
        controls.addWidget(self.all_paths)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        controls.addWidget(close)
        layout.addLayout(controls)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0,max(1,math.ceil(preview.end_s*1000)))
        self.slider.valueChanged.connect(lambda v:self._seek(min(v/1000.,preview.end_s)))
        layout.addWidget(self.slider)
        self.plotter.reset_camera()
        self._show(0.)

    def _show(self,t):
        frame=self.preview.sample(t)
        self.current_s=frame.time_s
        self.product_actor.SetUserMatrix(vtk_matrix(self.preview.product_pose(self.reference,t)))
        for gid,point,line in self.paths:
            visible=self.all_paths.isChecked() or gid==frame.group_id
            point.SetVisibility(visible)
            if line is not None:
                line.SetVisibility(visible)
        if frame.position_robot_m is not None:
            world_pos=points_to_world(frame.position_robot_m,self.world_robot)
            orientation=self.world_robot[:3,:3] @ Rotation.from_quat(frame.quaternion_robot).as_matrix()
            nozzle_transform=np.eye(4)
            nozzle_transform[:3,:3]=orientation
            nozzle_transform[:3,3]=world_pos
            for actor in (self.tcp_actor,self.axis_actor):
                actor.SetUserMatrix(vtk_matrix(nozzle_transform))
                actor.SetVisibility(True)
            waypoint=f" | waypoint {frame.waypoint_index}" if frame.waypoint_index is not None else ""
            xyz=", ".join(f"{v:.6f}" for v in frame.position_robot_m)
            quat=", ".join(f"{v:.6f}" for v in frame.quaternion_robot)
            pose=(f"\nTCP robot XYZ (m): {xyz} | XYZW: {quat}"
                  f"\nTCP World XYZ (mm): {world_pos[0]*1000:.3f}, {world_pos[1]*1000:.3f}, {world_pos[2]*1000:.3f}")
            group=f" | Group {frame.group_id}{waypoint}"
        else:
            self.tcp_actor.SetVisibility(False)
            self.axis_actor.SetVisibility(False)
            group=pose=""
        self.status.setText(f"Entry clock {t:.4f} / {self.preview.end_s:.4f} s | Product World X {frame.product_x_m*1000:.3f} mm | {self.preview.speed_m_s*1000:g} mm/s | {frame.phase}{group}{pose}")
        self.slider.blockSignals(True)
        self.slider.setValue(round(t*1000))
        self.slider.blockSignals(False)
        self.plotter.render()

    def _pause(self):
        self.timer.stop()
        self.play.setText("Play")

    def _seek(self,t):
        self._pause()
        self._show(float(t))

    def _jump_group(self,index):
        t=self.groups.itemData(index)
        if t is not None:
            self._seek(t)
            self.groups.blockSignals(True)
            self.groups.setCurrentIndex(0)
            self.groups.blockSignals(False)

    def _step(self,direction):
        times=self.preview.waypoint_times
        if direction>0:
            index=np.searchsorted(times,self.current_s+1e-9,side="right")
            index=min(index,len(times)-1)
        else:
            index=np.searchsorted(times,self.current_s-1e-9,side="left")-1
            index=max(index,0)
        self._seek(float(times[index]))

    def _toggle(self):
        if self.timer.isActive():
            self._pause()
        else:
            if self.current_s>=self.preview.end_s:
                self._show(0.)
            self._play_start=time.monotonic()-self.current_s
            self.play.setText("Pause")
            self.timer.start()

    def _advance(self):
        t=min(time.monotonic()-self._play_start,self.preview.end_s)
        self._show(t)
        if t>=self.preview.end_s:
            self._pause()

    def done(self,result):
        self._pause()
        if not self._closed:
            self._closed=True
            self.plotter.close()
        super().done(result)

