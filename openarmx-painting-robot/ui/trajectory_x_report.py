"""Non-executable independent pose report, with a World X station selector."""
import csv
import json
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,
    QPushButton,QFileDialog,QMessageBox,QTabWidget,QWidget,QCheckBox)
from core.standard_waypoints import preview_world_points
from ui.standard_waypoints_dialog import _apply_camera
from ui.atx_group_graph import ATXGroupGraph
from core.atx_group_availability import catalogue_filename,surfaces_without_sparse_controls,selected_windows as read_selected_windows,selected_pose_rows


class ATXPoseReport(QDialog):
    def __init__(self,vertices,faces,product,camera,result,parent=None,*,prepared=None,availability=None, optimize_side=True, selected_windows=None, excluded_groups=(), side_context=None):
        super().__init__(parent)
        self.result=result
        self.provisional=result.get("status")=="ATX_HOLE_IK_PROVISIONAL"
        self.pass_label="IK-provisional" if self.provisional else "passed"
        self.selected_routes=[]
        self.finish_requested=False
        self.routes=list((prepared or {}).get("groups",[]))
        self.failed_groups=list((prepared or {}).get("failed_groups",[]))
        from core.atx_side_surface import side_group_ids
        self._side_groups=side_group_ids(result)
        self._optimize_side=optimize_side
        self._side_context=side_context
        self._excluded_groups=set(excluded_groups)
        self._selected_windows=read_selected_windows(result,selected_windows)
        self.routes=[r for r in self.routes if r["group"] not in self._excluded_groups]
        self.failed_groups=[r for r in self.failed_groups if r["group"] not in self._excluded_groups]
        self._availability=availability
        self._window_dirty=False
        self.route_plot=None; self.plot=None
        self._station_drawn=None; self._route_drawn=None; self._closing=False
        self.vertices=vertices; self.faces=faces; self.product=product; self.camera=camera
        self.setWindowTitle(result.get("robot_name","robot1").upper()+" — Analyse Trajectory X ("+("Hole IK only — PROVISIONAL" if self.provisional else "independent poses")+")")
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
        # Range selectors operate on the exact sampled station indices,
        # rather than inferring feasibility between arbitrary coordinates.
        window_controls=QHBoxLayout()
        self.window_start=QComboBox();self.window_end=QComboBox()
        for i,x in enumerate(grid):
            self.window_start.addItem(f"{x:.6f} m",i)
            self.window_end.addItem(f"{x:.6f} m",i)
        window_controls.addWidget(QLabel("Start X"));window_controls.addWidget(self.window_start)
        window_controls.addWidget(QLabel("End X"));window_controls.addWidget(self.window_end)
        use=QPushButton("Use selected X area");use.clicked.connect(self.apply_window)
        window_controls.addWidget(use)
        reset=QPushButton("Use recommended area");reset.clicked.connect(self.reset_window)
        window_controls.addWidget(reset)
        self.graph.layout().addLayout(window_controls)
        self.window_info=QLabel();self.window_info.setWordWrap(True)
        self.graph.layout().addWidget(self.window_info)
        self.graph.groups.currentIndexChanged.connect(self.sync_window)
        self.window_start.currentIndexChanged.connect(self.window_edited)
        self.window_end.currentIndexChanged.connect(self.window_edited)
        view=QWidget(self); view_layout=QVBoxLayout(view)
        self.info=QLabel(); view_layout.addWidget(self.info)
        self.station_view=view; self.station_layout=view_layout
        self.tabs.addTab(view,"3D waypoints")
        self.graph.station_selected.connect(self.station.setCurrentIndex)
        self.graph.show_3d.connect(lambda:self.tabs.setCurrentIndex(1))
        self.tabs.currentChanged.connect(self._draw_visible_tab)
        if prepared is not None:
            summary=QLabel(f"{len(self.routes)} available group(s) · {len(self.failed_groups)} unavailable. "
                "Apply ATX groups to materialize and CAD-check their routes automatically. "
                "ATX uses the exact calculated length / assigned time. "
                "Speeds above the configured maximum are rejected; AT2 and AT4 must still pass the proposed speed.")
            if self._side_groups and not self._optimize_side:
                summary.setText(summary.text()+"\nSide surfaces: choose an X area, close this report, "
                    "then click OPTIMIZE SIDE SURFACE to build connected vertical strokes.")
            if self.failed_groups:
                summary.setText(summary.text()+"\n"+"\n".join(
                    f"Group {r['group']}: {r['reason']}" for r in self.failed_groups))
            summary.setWordWrap(True); layout.addWidget(summary)
        if prepared is not None:
            route_view=QWidget(self); route_layout=QVBoxLayout(route_view)
            self.route_choice=QComboBox()
            for route in self._preview_routes():
                self.route_choice.addItem(f"Group {route['group']} — X={route['start_x_m']:.6f} m"+(" — unscheduled" if route.get("preview_only") else ""))
            route_layout.addWidget(self.route_choice)
            if self._side_groups and self._optimize_side:
                self.baseline_preview=QCheckBox("Show conveyor-compensated vertical baseline")
                self.baseline_preview.setChecked(True)
                self.baseline_preview.toggled.connect(self._baseline_preview_changed)
                route_layout.addWidget(self.baseline_preview)
                self.virtual_preview=QCheckBox("Virtual strip alignment (reference only)")
                self.virtual_preview.setChecked(True)
                self.virtual_preview.toggled.connect(self._baseline_preview_changed)
                route_layout.addWidget(self.virtual_preview)
            self.route_info=QLabel(); self.route_info.setWordWrap(True); route_layout.addWidget(self.route_info)
            self.route_view=route_view; self.route_layout=route_layout
            self.tabs.addTab(route_view,"Provisional sparse groups" if self.provisional else "Available sparse groups")
            self.route_choice.currentIndexChanged.connect(self.draw_route)
            self.route_choice.currentIndexChanged.connect(self._route_group_changed)
        controls=QHBoxLayout()
        if prepared is not None:
            self.save_button=QPushButton("Apply selected ATX group")
            self.save_button.clicked.connect(self.save_group); controls.addWidget(self.save_button)
            self.finish_button=QPushButton("Apply all ATX groups")
            self.finish_button.clicked.connect(self.finish_groups); controls.addWidget(self.finish_button)
        for label,handler in (("Export pose CSV",self.export_csv),("Export reusable ATX JSON",self.export_json),("Close",self.reject)):
            b=QPushButton(label); b.clicked.connect(handler); controls.addWidget(b)
        layout.addLayout(controls)
        self.station.currentIndexChanged.connect(self.draw)
        if best is not None: self.station.setCurrentIndex(grid.index(best))
        self.draw()
        # Open the report immediately on its availability graph. Create VTK
        # renderers only when a visible 3D preview is requested.
        self.tabs.setCurrentIndex(0)
        self.sync_window()

    def window_edited(self,*_):
        self._window_dirty=True
        self.window_info.setText("X area changed — click Use selected X area to check every sampled station.")
        for name in ("save_button","finish_button"):
            button=getattr(self,name,None)
            if button is not None:button.setEnabled(False)

    def sync_window(self,*_):
        gid=self.graph.groups.currentData()
        route=next((r for r in self.routes if r["group"]==gid),None)
        grid=self.result["world_x_m"]
        deferred=gid in self._side_groups and not self._optimize_side
        excluded=gid in self._excluded_groups
        chosen=self._selected_windows.get(gid,(0,len(grid)-1))
        self.window_start.setEnabled(not excluded);self.window_end.setEnabled(not excluded)
        self.window_start.blockSignals(True);self.window_end.blockSignals(True)
        try:
            self.window_start.setCurrentIndex(chosen[0] if gid in self._selected_windows or not route else grid.index(route["start_x_m"]))
            self.window_end.setCurrentIndex(chosen[1] if gid in self._selected_windows or not route else grid.index(route["end_x_m"]))
        finally:
            self.window_start.blockSignals(False);self.window_end.blockSignals(False)
        self._window_dirty=False
        if route:
            self.window_info.setText(
                f"{'Selected' if gid in self._selected_windows else 'Recommended'} area: "
                f"{route['start_x_m']:.6f}–{route['end_x_m']:.6f} m · "
                f"{len(route['covered_pose_ids'])}/{route['total']} available controls." +
                (f" · {len(route['side_partials'])} painting runs." if route.get("side_partials") else "")+
                (f" PARTIAL: {len(route['uncovered_reachable_pose_ids'])} reachable controls remain unscheduled; approval required."
                 if route.get("baseline_first_status")=="PARTIAL_WINDOW_SINGLE_RUN" else "")+
                (f" · ADAPTIVE BASELINE ±{route['side_baseline']['corridor_mm']:.1f} mm (target ±{route['side_baseline']['target_corridor_mm']:.1f} mm); approval required."
                 if route.get("side_baseline",{}).get("adaptive_baseline") else ""))
            self.graph.plot.set_window(route["start_x_m"],route["end_x_m"])
            if hasattr(self,"route_choice"):
                index=next(i for i,r in enumerate(self.routes) if r["group"]==gid)
                self.route_choice.setCurrentIndex(index)
        elif deferred:
            self.window_info.setText("Side surface — X area retained for OPTIMIZE SIDE SURFACE. "
                                     "No connected route has been generated yet.")
            self.graph.plot.set_window(grid[chosen[0]],grid[chosen[1]])
        elif excluded:
            self.window_info.setText("This group is not part of side-surface optimization; its area is unchanged.")
            self.graph.plot.set_window(grid[chosen[0]],grid[chosen[1]])
        else:
            reason=next((r["reason"] for r in self.failed_groups if r["group"]==gid),"No available route for this group.")
            if gid in self._selected_windows:
                self.window_info.setText(f"Selected area: {grid[chosen[0]]:.6f}–{grid[chosen[1]]:.6f} m · NOT AVAILABLE: "+reason)
                self.graph.plot.set_window(grid[chosen[0]],grid[chosen[1]])
            else:
                self.window_info.setText(reason)
                self.graph.plot.set_window(None,None)
        if hasattr(self,"route_choice"):
            idx=next((i for i,r in enumerate(self._preview_routes()) if r["group"]==gid),-1)
            if idx>=0:self.route_choice.setCurrentIndex(idx)
        if hasattr(self,"save_button"):self.save_button.setEnabled(bool(route))
        if hasattr(self,"finish_button"):self.finish_button.setEnabled(bool(self.routes))

    def _preview_routes(self):
        return self.routes+[r["preview_route"] for r in self.failed_groups if "preview_route" in r]

    def _route_group_changed(self,index):
        previews=self._preview_routes()
        if not 0<=index<len(previews) or self._window_dirty:return
        gid=previews[index]["group"]
        graph_index=self.graph.groups.findData(gid)
        if graph_index>=0 and graph_index!=self.graph.groups.currentIndex():
            self.graph.groups.setCurrentIndex(graph_index)

    def _refresh_route_choices(self):
        if hasattr(self,"route_choice"):
            self.route_choice.blockSignals(True)
            try:
                self.route_choice.clear()
                for route in self._preview_routes():
                    self.route_choice.addItem(f"Group {route['group']} — X={route['start_x_m']:.6f}–{route['end_x_m']:.6f} m"+(" — unscheduled" if route.get("preview_only") else ""))
            finally:
                self.route_choice.blockSignals(False)
        self._route_drawn=None
        self.sync_window()
        self.draw_route()

    def apply_window(self):
        gid=self.graph.groups.currentData()
        if gid is None or gid in self._excluded_groups:return
        windows=dict(self._selected_windows)
        windows[gid]=(self.window_start.currentData(),self.window_end.currentData())
        if gid in self._side_groups and not self._optimize_side:
            lo,hi=windows[gid]
            if lo>=hi:
                QMessageBox.warning(self,"ATX X area","Select two increasing sampled X stations.")
                return
            self._selected_windows=windows
            self.sync_window()
            return
        lo,hi=windows[gid]
        if lo>=hi:
            QMessageBox.warning(self,"ATX X area","Select two increasing sampled X stations.")
            return
        selection=self._select_windows(windows)
        lost={r["group"] for r in self.routes}-{r["group"] for r in selection["groups"]}
        # Keep even an unavailable confirmed interval for catalogue export;
        # do not silently return to the recommended route. Unavailable groups
        # are removed from the applicable routes and explicitly reported.
        self._selected_windows=windows
        self.routes=selection["groups"];self.failed_groups=selection["failed_groups"]
        self._refresh_route_choices()
        if not any(r["group"]==gid for r in self.routes):
            reason=next((r["reason"] for r in self.failed_groups if r["group"]==gid),
                        "Selected X area unavailable.")
            QMessageBox.warning(self,"ATX X area",reason+" The selected area is retained for catalogue export, not motion.")
        elif lost:
            QMessageBox.warning(self,"ATX X area","Selected area retained; unavailable group(s): "+", ".join(map(str,sorted(lost))))

    def reset_window(self):
        gid=self.graph.groups.currentData()
        if gid in self._excluded_groups:return
        windows=dict(self._selected_windows);windows.pop(gid,None)
        if gid in self._side_groups and not self._optimize_side:
            self._selected_windows=windows
            self.sync_window()
            return
        selection=self._select_windows(windows)
        lost={r["group"] for r in self.routes if r["group"]!=gid}-{r["group"] for r in selection["groups"]}
        if lost:
            QMessageBox.warning(self,"ATX X area","Recommended area conflicts with group(s) "+", ".join(map(str,sorted(lost))))
            return
        self._selected_windows=windows
        self.routes=selection["groups"];self.failed_groups=selection["failed_groups"]
        self._refresh_route_choices()

    def _select_windows(self,windows):
        from core.atx_route_draft import select_sampled_groups
        selection=select_sampled_groups(self.result,availability=self._availability,
            selected_windows=windows,optimize_side=self._optimize_side,side_context=self._side_context)
        return {key:[r for r in rows if r["group"] not in self._excluded_groups]
                for key,rows in selection.items()}

    def _draw_visible_tab(self,index):
        if index==1:
            QTimer.singleShot(0,self.draw)
        elif index==2:
            QTimer.singleShot(0,self.draw_route)

    def confirm_partial(self,routes):
        partial=[r["group"] for r in routes if r.get("uncovered_pose_ids") or r.get("uncovered_surface_ids") or r.get("uncovered_guide_edges")]
        adaptive=[r for r in routes if r.get("side_baseline",{}).get("adaptive_baseline")]
        if not partial and not self.failed_groups and not adaptive:return True
        detail=("Partial groups: "+", ".join(map(str,partial))+". " if partial else "")
        detail+=("Unavailable groups: "+", ".join(str(r["group"]) for r in self.failed_groups)+". "
                 if self.failed_groups else "")
        for r in adaptive:
            b=r["side_baseline"]
            detail+=f"Group {r['group']}: preferred ±{b['target_corridor_mm']:.1f} mm was not feasible; the CAD-checked recovery needs ±{b['corridor_mm']:.1f} mm (actual deviation {b['max_deviation_mm']:.1f} mm). Selected X window and zero internal transfer time are unchanged. AT2 and AT4 must still pass. "
        return QMessageBox.question(self,"Approve provisional ATX route",detail+
            "Only scheduled controls become motion rows; unscheduled side anchors remain visible as reference points. Continue?",
            QMessageBox.Yes|QMessageBox.No,QMessageBox.No)==QMessageBox.Yes

    def save_group(self):
        if self._window_dirty:return
        gid=(self._preview_routes()[self.route_choice.currentIndex()]["group"] if self.tabs.currentIndex()==2 and self.route_choice.currentIndex()>=0
             else self.graph.groups.currentData())
        routes=[r for r in self.routes if r["group"]==gid]
        if routes and self.confirm_partial(routes):
            self.selected_routes=routes
            self.finish_requested=True
            self.accept()

    def finish_groups(self):
        if not self._window_dirty and self.routes and self.confirm_partial(self.routes):
            self.selected_routes=list(self.routes)
            self.finish_requested=True
            self.accept()

    def _baseline_preview_changed(self,*_):
        self._route_drawn=None
        self.draw_route()

    def draw_route(self,*_):
        previews=self._preview_routes()
        if self._closing or self.tabs.currentIndex()!=2 or not previews:
            return
        index=self.route_choice.currentIndex()
        if index==self._route_drawn or not 0<=index<len(previews):
            return
        route=previews[index]
        baseline=route.get("side_baseline")
        compensated=bool(baseline and hasattr(self,"baseline_preview") and self.baseline_preview.isChecked())
        fixed=bool(baseline and baseline.get("fixed_baseline"))
        virtual=bool(compensated and not fixed and hasattr(self,"virtual_preview") and self.virtual_preview.isChecked())
        if hasattr(self,"baseline_preview"):self.baseline_preview.setVisible(bool(baseline))
        if hasattr(self,"virtual_preview"):self.virtual_preview.setVisible(bool(baseline) and not fixed)
        if self.route_plot is None:
            self.route_plot=QtInteractor(self.route_view,auto_update=False)
            self.route_layout.addWidget(self.route_plot.interactor,1)
        self.route_info.setText(f"{len(route['covered_pose_ids'])}/{route['total']} sparse poses · "
            f"X {route['start_x_m']:.6f}–{route['end_x_m']:.6f} m · "
            "Sparse controls only; speed and length calculated when applying ATX.\n"+
            "; ".join(f"Surface {r['surface_id']}: {r['retained']}/{r['total']} poses"
                      for r in route.get("surface_pose_coverage",[])))
        if route.get("side_partials"):
            status=route.get("baseline_first_status")
            single=status in ("FULL_WINDOW_SINGLE_RUN","PARTIAL_WINDOW_SINGLE_RUN")
            strategy=("Fixed vertical baseline: one full-window spray-on run. " if status=="FULL_WINDOW_SINGLE_RUN"
                      else "PARTIAL COVERAGE: one checked full-window spray-on run; remaining targets retained for reanalysis. "
                      if status=="PARTIAL_WINDOW_SINGLE_RUN" else "Not schedulable as one checked spray-on run. Separate trial strokes are preview-only, not exportable. "
                      if status=="CONTINUOUS_ROUTE_UNRESOLVED" else "")
            if baseline and baseline.get("adaptive_baseline"):
                strategy=f"ADAPTIVE BASELINE (approval required): preferred ±{baseline['target_corridor_mm']:.1f} mm; recovery corridor ±{baseline['corridor_mm']:.1f} mm. One continuous spray-on run. "
            if single and not route["side_partials"][0].get("stationary_start_checked",True):
                strategy+="Some nozzle poses are changed or reachable only later; fresh stationary AT2 and moving AT4 are required. "
            if baseline and baseline.get("fixed_baseline"):
                strategy+=f"Actual max baseline deviation {baseline['max_deviation_mm']:.2f} mm; target-preserving nozzle shift ≤ {baseline['max_tcp_shift_mm']:.2f} mm. "
            self.route_info.setText(self.route_info.text()+"\n"+strategy+f"{len(route['side_partials'])} continuous painting run(s), {route.get('continuous_connection_count',0)} spray-on turn(s) (provisional; AT2/AT4 required). "+
                f"{route.get('dense_waypoint_count',0)} dense guide waypoints; "
                f"{len(route['covered_pose_ids'])}/{route.get('reachable_in_window_count',route['total'])} reachable anchors retained in selected area. "
                f"Available conveyor time {route.get('available_time_s',0):.2f} s. "+
                f"Scheduled paint length {sum(p['length_mm'] for p in route['side_partials']):.1f} mm; "+
                f"paint time {sum(p['painting_time_s'] for p in route['side_partials']):.2f} s; "+
                f"remaining spray-off/idle time {route.get('spray_off_time_s',0.):.3f} s. "+
                f"Area-average required speed {sum(p['length_mm'] for p in route['side_partials'])/route['available_time_s']:.3f} mm/s (before gaps); "+
                (f"One conveyor clock; {route['side_partials'][0].get('deferred_arrival_count',0)} shifted anchor arrivals require fresh IK. " if single
                 else "Each stroke has an independent X slot within checked brackets; spray-off transfers remain unplanned. ")+
                f"Unscheduled guide segments: {route.get('uncovered_guide_edges',0)}.\n"+
                "\n".join(f"Stroke {i+1}: X {p['start_x_m']:.4f}–{p['end_x_m']:.4f} m · "
                    f"{p['length_mm']:.1f} mm · {p['speed_mm_s']:.1f} mm/s · t={p.get('start_time_s',0.):.3f}–{p.get('end_time_s',0.):.3f}s"
                    for i,p in enumerate(route["side_partials"][:12]))+
                ("\nAdditional strokes are shown in the color preview." if len(route["side_partials"])>12 else ""))
        if route.get("cross_face_search") is not None:
            stats=route["cross_face_search"]
            self.route_info.setText(self.route_info.text()+f"\nCross-guide search: {stats['checked_connections']} valid CAD links; {stats['candidate_chains']} candidate vertical chains. "
                "Remaining anchors lack a selected compatible connection/slot in this bounded search.")
        if baseline:
            original_span=baseline.get("original_span_mm")
            comparison=(f"(previous schedule {original_span:.1f} mm). "
                        if original_span is not None else "(new feasible schedule). ")
            self.route_info.setText(self.route_info.text()+"\n"+
                f"{'Fixed' if fixed else 'Virtual'} World X baseline: {baseline['world_x_m']:.6f} m · "
                f"actual compensated X span {baseline['span_mm']:.1f} mm · {'required' if fixed else 'preferred'} ±{baseline.get('target_corridor_mm',baseline['corridor_mm']):.1f} mm · planned envelope ±{baseline['corridor_mm']:.1f} mm. "
                +comparison+
                ("Virtual strip alignment only — not actual robot motion. " if virtual else
                 "Moving TCP preview; CAD is shown at the selected start X for reference. "
                 if compensated else "Product-local guide preview. ")+
                "Coverage is prioritized; AT2/AT4 still validate motion."+
                (" Search budget reached; best available schedule retained." if baseline.get("search_limited") else ""))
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
        from core.atx_side_surface import unscheduled_anchors
        missed=unscheduled_anchors(route)
        if missed:
            self.route_plot.add_points(preview_world_points([p["nozzle_mm"] for p in missed],matrix),
                color="#ff8c42",point_size=10,render_points_as_spheres=True,render=False)
            self.route_info.setText(self.route_info.text()+f"\n{len(missed)} reachable unscheduled original anchors retained in orange (not motion).")
        pts=preview_world_points([p["nozzle_mm"] for p in route["poses"]],matrix) if route["poses"] else np.empty((0,3))
        if route.get("side_partials"):
            colors=["#39b981","#ffca58","#63a9ff","#e994dc","#ff896b","#7dd3fc"]
            from core.atx_side_surface import compensated_guide_points,virtual_aligned_points,side_part_points
            by_id={p["pose_id"]:p for p in route["poses"]}
            lines=[]
            for i,part in enumerate(route["side_partials"]):
                color=colors[i%len(colors)]
                local,anchor_indices=side_part_points(part,route["_standard_strokes"],by_id)
                line=(compensated_guide_points(local,self.product,part["start_x_m"],
                       baseline["conveyor_mm_s"]/1000.,part["speed_mm_s"]) if compensated
                      else preview_world_points(local,matrix))
                if virtual:
                    line=virtual_aligned_points(preview_world_points(local,matrix),baseline["world_x_m"])
                self.route_plot.add_points(line[anchor_indices],color=color,point_size=8,render_points_as_spheres=True,render=False)
                # Draw the actual dense guide in the chosen frame. No fake
                # spray-on links or unvalidated transfers between strokes.
                if len(line)>1:
                    self.route_plot.add_points(line,color=color,point_size=4,render_points_as_spheres=True,render=False)
                    self.route_plot.add_mesh(pv.lines_from_points(line),color=color,line_width=3,render=False)
                    lines.append(line)
            if compensated and lines:
                cloud=np.vstack(lines)
                x=baseline["world_x_m"]*1000.
                y=float(np.median(cloud[:,1]))
                z0,z1=float(cloud[:,2].min()),float(cloud[:,2].max())
                self.route_plot.add_mesh(pv.lines_from_points(np.array([[x,y,z0],[x,y,z1]])),
                    color="#e5e7eb",line_width=2,render=False)
        elif len(pts):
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
        if self._window_dirty:
            QMessageBox.warning(self,"ATX export","Confirm the edited X area before exporting.")
            return
        path,_=QFileDialog.getSaveFileName(self,"Export independent pose catalogue (full scan + selected X areas)",catalogue_filename(self.result,self._selected_windows),"JSON (*.json)")
        if not path: return
        try:
            if not path.lower().endswith(".json"):path+=".json"
            payload={k:v for k,v in self.result.items() if k not in ("_standard_geometry","_side_schedule")}
            payload["selected_x_windows"]={str(g):list(band) for g,band in self._selected_windows.items()}
            with open(path,"w",encoding="utf-8") as f: json.dump(payload,f,allow_nan=False,indent=2)
        except Exception as exc: QMessageBox.warning(self,"ATX export",str(exc))

    def export_csv(self):
        if self._window_dirty:
            QMessageBox.warning(self,"ATX export","Confirm the edited X area before exporting.")
            return
        path,_=QFileDialog.getSaveFileName(self,"Export independently passed poses (selected X areas)",
            catalogue_filename(self.result,self._selected_windows,csv=True),"CSV (*.csv)")
        if not path: return
        try:
            if not path.lower().endswith(".csv"):path+=".csv"
            with open(path,"w",encoding="utf-8",newline="") as f:
                writer=csv.writer(f)
                writer.writerow(["catalogue_kind","pose_id","surface_id","group_id","world_x_m",
                    "tcp_product_x_mm","tcp_product_y_mm","tcp_product_z_mm",
                    "tcp_robot_x_m","tcp_robot_y_m","tcp_robot_z_m","qx","qy","qz","qw",
                    *self.result["joint_names"]])
                for station,p,row in selected_pose_rows(self.result,self._selected_windows):
                    writer.writerow(["ATX_HOLE_IK_PROVISIONAL_NOT_EXECUTABLE" if self.provisional else "ATX_INDEPENDENT_POSE_NOT_EXECUTABLE",p["pose_id"],p["surface_id"],p["group_id"],
                            station["x_m"],*p["nozzle_mm"],*row["tcp_robot_m"],*row["quaternion_robot_xyzw"],*row["joints_rad"]])
        except Exception as exc: QMessageBox.warning(self,"ATX export",str(exc))

