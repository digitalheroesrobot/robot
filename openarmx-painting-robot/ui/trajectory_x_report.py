"""Non-executable independent pose report, with a World X station selector."""
import csv
import json
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,
    QPushButton,QFileDialog,QMessageBox,QTabWidget,QWidget)
from core.standard_waypoints import preview_world_points
from ui.standard_waypoints_dialog import _apply_camera
from ui.atx_group_graph import ATXGroupGraph
from core.atx_group_availability import catalogue_filename,surfaces_without_sparse_controls


class ATXPoseReport(QDialog):
    def __init__(self,vertices,faces,product,camera,result,parent=None):
        super().__init__(parent)
        self.result=result
        self.ranked_group=None
        self.vertices=vertices; self.faces=faces; self.product=product; self.camera=camera
        self.setWindowTitle("Robot 1 — Analyse Trajectory X (independent poses)")
        self.resize(1100,780)
        layout=QVBoxLayout(self)
        grid=result["world_x_m"]
        best=result["best_x_m"]
        headline=QLabel(f"World X {grid[0]:.3f}–{grid[-1]:.3f} m · {len(result['poses'])} sparse controls · "
            + (f"Best tested X {best:.4f} m: {result['best_pass_count']} passed" if best is not None else "No passed poses")
            + f" · {'Full sampled scan' if result['complete'] else 'PARTIAL scan (budget)'} · {result['elapsed_s']:.1f}s")
        headline.setWordWrap(True); layout.addWidget(headline)
        zones=result.get("best_zone_sampled_m",[])
        zone=QLabel("High-count sampled X bands (at least 80% of best fully checked station): "
            + (", ".join(f"{a:.4f}–{b:.4f} m" for a,b in zones) if zones else "None fully checked"))
        zone.setWordWrap(True); layout.addWidget(zone)
        note=QLabel("Green: pose + live collision check passed. Orange: attempted, unresolved. "
            "Grey: not checked or outside conservative reach bound. No connecting lines, motion, acceleration, "
            "painting speed or coating coverage certification. This report cannot be executed.")
        if result.get("loaded_from_file"):
            note.setText("LOADED HISTORICAL ATX RESULT — no IK or collision scan was rerun. "
                "Saved pass counts are historical planning hints; live validation is required for any motion. "
                +note.text())
        missing=surfaces_without_sparse_controls(result)
        if missing:
            note.setText(note.text()+"\nUNCOVERED: selected surfaces without sparse controls: "
                +", ".join(map(str,missing))+". Pose percentages exclude these surfaces.")
        note.setWordWrap(True); layout.addWidget(note)
        self.station=QComboBox()
        self.stations={s["index"]:s for s in result["stations"]}
        for i,x in enumerate(grid):
            s=self.stations.get(i)
            desc=f"{len(s['solutions'])}/{len(result['poses'])} passed" if s else "untested"
            self.station.addItem(f"X={x:.5f} m · {desc}",i)
        layout.addWidget(self.station)
        self.tabs=QTabWidget(self); layout.addWidget(self.tabs,1)
        self.graph=ATXGroupGraph(result,self)
        self.tabs.addTab(self.graph,"Group availability vs X")
        view=QWidget(self); view_layout=QVBoxLayout(view)
        self.info=QLabel(); view_layout.addWidget(self.info)
        self.plot=QtInteractor(view); view_layout.addWidget(self.plot.interactor,1)
        self.tabs.addTab(view,"3D waypoints")
        self.graph.station_selected.connect(self.station.setCurrentIndex)
        self.graph.show_3d.connect(lambda:self.tabs.setCurrentIndex(1))
        self.tabs.currentChanged.connect(lambda index:self.draw() if index==1 else None)
        controls=QHBoxLayout()
        for label,handler in (("Prepare rank 1 spray group",self.prepare_group),("Export pose CSV",self.export_csv),("Export reusable ATX JSON",self.export_json),("Close",self.accept)):
            b=QPushButton(label); b.clicked.connect(handler); controls.addWidget(b)
        layout.addLayout(controls)
        self.station.currentIndexChanged.connect(self.draw)
        if best is not None: self.station.setCurrentIndex(grid.index(best))
        self.draw()

    def prepare_group(self):
        gid=self.graph.groups.currentData()
        if gid is not None:
            if self.graph.data[gid]["best_pass_count"]<2:
                QMessageBox.warning(self,"ATX rank 1","This group has fewer than two confirmed sparse poses; no continuous ranked route can be prepared.")
                return
            self.ranked_group=int(gid)
            self.accept()

    def done(self,result):
        self.plot.close()
        super().done(result)

    def draw(self,*_):
        i=self.station.currentData()
        if i is None: return
        self.graph.set_station(i)
        if self.tabs.currentIndex()!=1: return
        x=self.result["world_x_m"][i]
        s=self.stations.get(i,{})
        passed={r["pose_index"] for r in s.get("solutions",[])}
        attempted=set(s.get("checked_ids",[]))
        self.info.setText(f"{len(passed)} passed · {len(attempted-passed)} unresolved · "
            f"{len(self.result['poses'])-len(attempted)} not IK-checked · "
            f"reach upper bound {self.result['reach_bound_counts'][i]}")
        matrix=self.product.copy(); matrix[0,3]=x
        self.plot.clear()
        points=preview_world_points(self.vertices,matrix)
        mesh=pv.PolyData(points,np.c_[np.full(len(self.faces),3),self.faces].ravel())
        self.plot.add_mesh(mesh,color="#8796a5",opacity=.65)
        nozzle=preview_world_points([p["nozzle_mm"] for p in self.result["poses"]],matrix)
        for ids,color in ((passed,"#26d97b"),(attempted-passed,"#efad45"),
                          (set(range(len(nozzle)))-attempted,"#9ca3af")):
            if ids:
                self.plot.add_points(nozzle[sorted(ids)],color=color,point_size=10,render_points_as_spheres=True)
        camera=dict(self.camera)
        delta=np.array([1000*(x-self.product[0,3]),0,0])
        for k in ("position","focal"): camera[k]=(np.asarray(camera[k])+delta).tolist()
        _apply_camera(self.plot,camera)
        self.plot.render()

    def export_json(self):
        path,_=QFileDialog.getSaveFileName(self,"Export independent pose catalogue",catalogue_filename(self.result),"JSON (*.json)")
        if not path: return
        try:
            if not path.lower().endswith(".json"):path+=".json"
            with open(path,"w",encoding="utf-8") as f: json.dump(self.result,f,allow_nan=False,indent=2)
        except Exception as exc: QMessageBox.warning(self,"ATX export",str(exc))

    def export_csv(self):
        path,_=QFileDialog.getSaveFileName(self,"Export independently passed poses","robot1_atx_pose_catalogue.csv","CSV (*.csv)")
        if not path: return
        try:
            with open(path,"w",encoding="utf-8",newline="") as f:
                writer=csv.writer(f)
                writer.writerow(["catalogue_kind","pose_id","surface_id","group_id","world_x_m",
                    "tcp_product_x_mm","tcp_product_y_mm","tcp_product_z_mm",
                    "tcp_robot_x_m","tcp_robot_y_m","tcp_robot_z_m","qx","qy","qz","qw",
                    *self.result["joint_names"]])
                for station in self.result["stations"]:
                    for row in station["solutions"]:
                        p=self.result["poses"][row["pose_index"]]
                        writer.writerow(["ATX_INDEPENDENT_POSE_NOT_EXECUTABLE",p["pose_id"],p["surface_id"],p["group_id"],
                            station["x_m"],*p["nozzle_mm"],*row["tcp_robot_m"],*row["quaternion_robot_xyzw"],*row["joints_rad"]])
        except Exception as exc: QMessageBox.warning(self,"ATX export",str(exc))
