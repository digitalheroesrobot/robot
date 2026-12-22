"""Non-executable independent pose report, with a World X station selector."""
import csv
import json
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,
    QPushButton,QFileDialog,QMessageBox,QTabWidget,QWidget)
from core.standard_waypoints import preview_world_points
from ui.standard_waypoints_dialog import _apply_camera
from ui.atx_group_graph import ATXGroupGraph
from core.atx_group_availability import catalogue_filename,surfaces_without_sparse_controls


class ATXPoseReport(QDialog):
    def __init__(self,vertices,faces,product,camera,result,parent=None,*,prepared=None,availability=None):
        super().__init__(parent)
        self.result=result
        self.provisional=result.get("status")=="ATX_HOLE_IK_PROVISIONAL"
        self.pass_label="IK-provisional" if self.provisional else "passed"
        self.selected_routes=[]
        self.finish_requested=False
        self.routes=(prepared or {}).get("groups",[])
        self.failed_groups=(prepared or {}).get("failed_groups",[])
        self.route_plot=None; self.plot=None
        self._station_drawn=None; self._route_drawn=None; self._closing=False
        self.vertices=vertices; self.faces=faces; self.product=product; self.camera=camera
        self.setWindowTitle("Robot 1 — Analyse Trajectory X ("+("Hole IK only — PROVISIONAL" if self.provisional else "independent poses")+")")
        self.resize(1100,780)
        layout=QVBoxLayout(self)
        grid=result["world_x_m"]
        best=result["best_x_m"]
        headline=QLabel(f"World X {grid[0]:.3f}–{grid[-1]:.3f} m · {len(result['poses'])} sparse controls · "
            + (f"Best tested X {best:.4f} m: {result['best_pass_count']} {self.pass_label}" if best is not None else f"No {self.pass_label} poses")
            + f" · {'Full sampled scan' if result['complete'] else 'PARTIAL scan'} · {result['elapsed_s']:.1f}s")
        headline.setWordWrap(True); layout.addWidget(headline)
        if result.get("interruption_reason"):
            warning=QLabel("Scan interrupted: "+str(result["interruption_reason"]))
            warning.setWordWrap(True);layout.addWidget(warning)
        zones=result.get("best_zone_sampled_m",[])
        zone=QLabel("High-count sampled X bands (at least 80% of best fully checked station): "
            + (", ".join(f"{a:.4f}–{b:.4f} m" for a,b in zones) if zones else "None fully checked"))
        zone.setWordWrap(True); layout.addWidget(zone)
        note=QLabel("Green: pose + live collision check passed. Orange: attempted, unresolved. "
            "Grey: not checked or outside conservative reach bound. No connecting lines, motion, acceleration, "
            "painting speed or coating coverage certification. This report cannot be executed.")
        if self.provisional:
            note.setText("PROVISIONAL HOLE MODE — Blue: IK/FK and joint bounds passed only. "
                "Robot collision checking was NOT performed. AT2 must validate the entire route. "
                "Orange: unresolved. Grey: not checked/outside bound. Not executable.")
        if result.get("loaded_from_file"):
            note.setText("LOADED HISTORICAL ATX RESULT — no IK or collision scan was rerun. "
                "Saved counts are historical planning hints; live validation is required for any motion. "
                +note.text())
        missing=surfaces_without_sparse_controls(result)
        if missing:
            note.setText(note.text()+"\nNo direct sparse controls on surfaces: "
                +", ".join(map(str,missing))+". Pose percentages exclude these surfaces; neighboring spray coverage is separate.")
        note.setWordWrap(True); layout.addWidget(note)
        self.station=QComboBox()
        self.stations={s["index"]:s for s in result["stations"]}
        for i,x in enumerate(grid):
            s=self.stations.get(i)
            desc=f"{len(s['solutions'])}/{len(result['poses'])} {self.pass_label}" if s else "untested"
            self.station.addItem(f"X={x:.5f} m · {desc}",i)
        layout.addWidget(self.station)
        self.tabs=QTabWidget(self); layout.addWidget(self.tabs,1)
        self.graph=ATXGroupGraph(result,self,availability=availability)
        self.tabs.addTab(self.graph,"Group availability vs X")
        view=QWidget(self); view_layout=QVBoxLayout(view)
        self.info=QLabel(); view_layout.addWidget(self.info)
        self.station_view=view; self.station_layout=view_layout
        self.tabs.addTab(view,"3D waypoints")
        self.graph.station_selected.connect(self.station.setCurrentIndex)
        self.graph.show_3d.connect(lambda:self.tabs.setCurrentIndex(1))
        self.tabs.currentChanged.connect(self._draw_visible_tab)
        if prepared is not None:
            summary=QLabel(f"{len(self.routes)} available group(s) · {len(self.failed_groups)} unavailable. "
                "Save sparse controls, then Finish Spray Path interpolates and checks the route. "
                "AT2 and AT4 must still be run.")
            if self.failed_groups:
                summary.setText(summary.text()+"\n"+"\n".join(
                    f"Group {r['group']}: {r['reason']}" for r in self.failed_groups))
            summary.setWordWrap(True); layout.addWidget(summary)
        if self.routes:
            route_view=QWidget(self); route_layout=QVBoxLayout(route_view)
            self.route_choice=QComboBox()
            for route in self.routes:
                self.route_choice.addItem(f"Group {route['group']} — X={route['start_x_m']:.6f} m")
            route_layout.addWidget(self.route_choice)
            self.route_info=QLabel(); self.route_info.setWordWrap(True); route_layout.addWidget(self.route_info)
            self.route_view=route_view; self.route_layout=route_layout
            self.tabs.addTab(route_view,"Provisional sparse groups" if self.provisional else "Available sparse groups")
            self.route_choice.currentIndexChanged.connect(self.draw_route)
        controls=QHBoxLayout()
        if self.routes:
            save=QPushButton(f"Save Group {self.routes[0]['group']}")
            save.clicked.connect(self.save_group); controls.addWidget(save)
            self.route_choice.currentIndexChanged.connect(
                lambda i:save.setText(f"Save Group {self.routes[i]['group']}"))
            finish=QPushButton("Finish Spray Path")
            finish.clicked.connect(self.finish_groups); controls.addWidget(finish)
        for label,handler in (("Export pose CSV",self.export_csv),("Export reusable ATX JSON",self.export_json),("Close",self.reject)):
            b=QPushButton(label); b.clicked.connect(handler); controls.addWidget(b)
        layout.addLayout(controls)
        self.station.currentIndexChanged.connect(self.draw)
        if best is not None: self.station.setCurrentIndex(grid.index(best))
        self.draw()
        # Open the report immediately on its availability graph. Create VTK
        # renderers only when a visible 3D preview is requested.
        self.tabs.setCurrentIndex(0)

    def _draw_visible_tab(self,index):
        if index==1:
            QTimer.singleShot(0,self.draw)
        elif index==2:
            QTimer.singleShot(0,self.draw_route)

    def confirm_partial(self,routes):
        partial=[r["group"] for r in routes if r.get("uncovered_pose_ids") or r.get("uncovered_surface_ids")]
        if not partial and not self.failed_groups:return True
        detail=("Partial groups: "+", ".join(map(str,partial))+". " if partial else "")
        detail+=("Unavailable groups: "+", ".join(str(r["group"]) for r in self.failed_groups)+". "
                 if self.failed_groups else "")
        return QMessageBox.question(self,"Incomplete ATX coverage",detail+
            "Only the shown available controls will be saved; omitted poses/surfaces remain unplanned. Continue?",
            QMessageBox.Yes|QMessageBox.No,QMessageBox.No)==QMessageBox.Yes

    def save_group(self):
        routes=[self.routes[self.route_choice.currentIndex()]]
        if self.confirm_partial(routes):
            self.selected_routes=routes
            self.accept()

    def finish_groups(self):
        if self.confirm_partial(self.routes):
            self.selected_routes=list(self.routes)
            self.finish_requested=True
            self.accept()

    def draw_route(self,*_):
        if self._closing or self.tabs.currentIndex()!=2 or not self.routes:
            return
        index=self.route_choice.currentIndex()
        if index==self._route_drawn:
            return
        route=self.routes[index]
        if self.route_plot is None:
            self.route_plot=QtInteractor(self.route_view,auto_update=False)
            self.route_layout.addWidget(self.route_plot.interactor,1)
        self.route_info.setText(f"{len(route['covered_pose_ids'])}/{route['total']} sparse poses · "
            f"X {route['start_x_m']:.6f}–{route['end_x_m']:.6f} m · "
            "Sparse controls only; speed and length calculated on Finish Spray Path.\n"+
            "; ".join(f"Surface {r['surface_id']}: {r['retained']}/{r['total']} poses"
                      for r in route.get("surface_pose_coverage",[])))
        if self.provisional:
            self.route_info.setText(self.route_info.text()+"\nPROVISIONAL: full robot collision checks required at AT2.")
        if route.get("single_station"):
            self.route_info.setText(self.route_info.text()+
                "\nTerminal single X: configured minimum speed on Finish. "
                "Any forward timing is provisional until AT4 passes; if it does not fit, stationary AT2 only.")
        if route.get("uncovered_surface_ids"):
            self.route_info.setText(self.route_info.text()+ "\nNo retained direct controls on surfaces: "+
                ", ".join(map(str,route["uncovered_surface_ids"])))
        coverage=route.get("standard_geometry_coverage",{})
        if coverage:
            self.route_info.setText(self.route_info.text()+"\nStandard geometry sampled coverage (before IK filtering): "+
                "; ".join(f"Surface {p}: {v:.1f}%" for p,v in sorted(coverage.items(),key=lambda x:int(x[0]))))
        matrix=self.product.copy();matrix[0,3]=route["start_x_m"]
        self.route_plot.clear()
        xyz=preview_world_points(self.vertices,matrix)
        self.route_plot.add_mesh(pv.PolyData(xyz,np.c_[np.full(len(self.faces),3),self.faces].ravel()),
                                 color="#8796a5",opacity=.65,render=False)
        pts=preview_world_points([p["nozzle_mm"] for p in route["poses"]],matrix)
        self.route_plot.add_points(pts,color="#ffdf65",point_size=10,render_points_as_spheres=True,render=False)
        camera=dict(self.camera)
        delta=np.array([1000*(matrix[0,3]-self.product[0,3]),0,0])
        for k in ("position","focal"):camera[k]=(np.asarray(camera[k])+delta).tolist()
        _apply_camera(self.route_plot,camera)
        self._route_drawn=index

    def done(self,result):
        self._closing=True
        if self.plot is not None:self.plot.close()
        if self.route_plot is not None:self.route_plot.close()
        super().done(result)

    def draw(self,*_):
        if self._closing: return
        i=self.station.currentData()
        if i is None: return
        self.graph.set_station(i)
        if self.tabs.currentIndex()!=1 or i==self._station_drawn: return
        if self.plot is None:
            self.plot=QtInteractor(self.station_view,auto_update=False)
            self.station_layout.addWidget(self.plot.interactor,1)
        x=self.result["world_x_m"][i]
        s=self.stations.get(i,{})
        passed={r["pose_index"] for r in s.get("solutions",[])}
        attempted=set(s.get("checked_ids",[]))
        self.info.setText(f"{len(passed)} {self.pass_label} · {len(attempted-passed)} unresolved · "
            f"{len(self.result['poses'])-len(attempted)} not IK-checked · "
            f"reach upper bound {self.result['reach_bound_counts'][i]}")
        matrix=self.product.copy(); matrix[0,3]=x
        self.plot.clear()
        points=preview_world_points(self.vertices,matrix)
        mesh=pv.PolyData(points,np.c_[np.full(len(self.faces),3),self.faces].ravel())
        self.plot.add_mesh(mesh,color="#8796a5",opacity=.65,render=False)
        nozzle=preview_world_points([p["nozzle_mm"] for p in self.result["poses"]],matrix)
        for ids,color in ((passed,"#70a5ff" if self.provisional else "#26d97b"),(attempted-passed,"#efad45"),
                          (set(range(len(nozzle)))-attempted,"#9ca3af")):
            if ids:
                self.plot.add_points(nozzle[sorted(ids)],color=color,point_size=10,render_points_as_spheres=True,render=False)
        camera=dict(self.camera)
        delta=np.array([1000*(x-self.product[0,3]),0,0])
        for k in ("position","focal"): camera[k]=(np.asarray(camera[k])+delta).tolist()
        _apply_camera(self.plot,camera)
        self._station_drawn=i

    def export_json(self):
        path,_=QFileDialog.getSaveFileName(self,"Export independent pose catalogue",catalogue_filename(self.result),"JSON (*.json)")
        if not path: return
        try:
            if not path.lower().endswith(".json"):path+=".json"
            with open(path,"w",encoding="utf-8") as f: json.dump({k:v for k,v in self.result.items() if k!="_standard_geometry"},f,allow_nan=False,indent=2)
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
                        writer.writerow(["ATX_HOLE_IK_PROVISIONAL_NOT_EXECUTABLE" if self.provisional else "ATX_INDEPENDENT_POSE_NOT_EXECUTABLE",p["pose_id"],p["surface_id"],p["group_id"],
                            station["x_m"],*p["nozzle_mm"],*row["tcp_robot_m"],*row["quaternion_robot_xyzw"],*row["joints_rad"]])
        except Exception as exc: QMessageBox.warning(self,"ATX export",str(exc))
