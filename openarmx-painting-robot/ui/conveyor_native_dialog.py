"""Read-only scheduled geometry heatmap and time-stamped waypoint preview."""
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,
    QTableWidget,QTableWidgetItem,QDialogButtonBox,QHeaderView,QAbstractItemView,
    QPushButton,QFileDialog,QMessageBox)
from core.standard_waypoints import preview_world_points
from core.standard_x_coverage import coverage_text
from ui.standard_waypoints_dialog import _apply_camera


class ConveyorNativeReport(QDialog):
    def show_zone(self):
        report=self.result["painting_zone"]
        dlg=QDialog(self); dlg.setWindowTitle("Sampled World X zone ranking (not certified coverage)")
        dlg.resize(640,450); layout=QVBoxLayout(dlg)
        table=QTableWidget(len(report["x_m"]),4)
        table.setHorizontalHeaderLabels(["World X (m)","Nominal prior (%)","Ranking score (%)","Exact IK probes"])
        checks={p["x_m"]:p for p in report["spot_checks"]}
        for i,(x,h,s) in enumerate(zip(report["x_m"],report["heuristic"],report["score"])):
            c=checks.get(x)
            for j,value in enumerate([f"{x:.4f}",f"{h*100:.1f}",f"{s*100:.1f}",
                    f"{c['passed']}/{c['checked']}" if c is not None else "Not tested"]):
                table.setItem(i,j,QTableWidgetItem(value))
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(table)
        buttons=QDialogButtonBox(QDialogButtonBox.Close); buttons.rejected.connect(dlg.reject); layout.addWidget(buttons)
        dlg.exec()

    def __init__(self, vertices, faces, product, camera, result, parent=None):
        super().__init__(parent)
        self.result=result
        self.setWindowTitle("Robot 1 — Optimal Painting Zone & Trajectory V2" if result.get("coverage_version")=="ZONE_V2" else "Robot 1 — Dynamic Feasibility-First Painting Planner" if result.get("coverage_version")=="DYNAMIC_V1" else "Robot 1 — Hybrid Conveyor-Aware Waypoint Optimization"
            if result.get("coverage_version")=="HYBRID_V1" else "Robot 1 — Adaptive IK Continuation and Global Coverage Scheduling V6")
        self.resize(1200,800)
        layout=QVBoxLayout(self)
        note=QLabel("TIMED GEOMETRY PROPOSAL ONLY — not an executable painting plan. "
            "Estimated inter-stroke transfer gaps only (no certified approach, exit or motion). Sampled coverage and optional numerical IK are not full AT2/AT3/AT4 validation or coating thickness. "
            "No existing route is modified.")
        note.setWordWrap(True); layout.addWidget(note)
        header=QLabel(f"X {result['workspace_min_x_m']:.3f}–{result['workspace_max_x_m']:.3f} m · "
            f"Window {result['window_end_s']-result['window_start_s']:.2f} s · "
            f"Conveyor {result['speed_mm_s']:g} mm/s · Paint max {result['paint_speed_mm_s']:g} mm/s · "
            f"{result['backend']} ({result['gpu_batches']} GPU batches) · {result['elapsed_s']:.1f} s")
        header.setWordWrap(True); layout.addWidget(header)
        origin=QLabel(f"Offline time zero: X={result['planning_origin_x_m']:.3f} m · "
            f"Current product X={result['current_product_x_m']:.3f} m · "
            f"{result['strokes_before_current_x']} strokes start before the current X. "
            "Earlier placements require a future product/run; the conveyor never reverses.")
        origin.setWordWrap(True); layout.addWidget(origin)
        sampling=result.get("coverage_sampling",{})
        if sampling:
            label=QLabel(f"Coverage grid: {sampling['effective_resolution_mm']:.3f} mm "
                f"(requested {sampling['requested_resolution_mm']:.3f} mm), "
                f"{sampling['sample_count']:,} area samples; pose checks: {result['resolution_mm']:.3f} mm."
                + (" Adapted to sampling budget; coverage is an estimate."
                   if sampling["coarsened"] or sampling["triangle_floor_increased"] else ""))
            label.setWordWrap(True); layout.addWidget(label)
        if result.get("coverage_version") in ("HYBRID_V1","DYNAMIC_V1","ZONE_V2"):
            stats=result.get("hybrid_optimization",{})
            label=QLabel(f"Hybrid: {stats.get('contours',0)} CAD contours, "
                f"{stats.get('sparse_controls',0)} sparse controls, "
                f"{stats.get('optimized_contours',0)} optimized strokes, "
                f"{stats.get('interpolated_waypoints',0)} interpolated knots; "
                f"{stats.get('catalogue_strokes',0)} added to the existing candidate catalogue.")
            label.setWordWrap(True); layout.addWidget(label)
        dynamics=result.get("dynamic_preview")
        if dynamics:
            label=QLabel(f"Dynamic preview: {dynamics.get('sparse_placements_passed',0)}/{dynamics.get('sparse_placements_tested',0)} "
                f"sparse placements passed; {dynamics['scheduled_bounds_passed']} scheduled strokes passed dense IK and "
                f"position/velocity/acceleration spline bounds. Speeds {dynamics['speeds_mm_s']} mm/s. "
                "Live collision, spray geometry between joint knots, jerk, controller and transfer certification still required.")
            label.setWordWrap(True); layout.addWidget(label)
        zone=result.get("painting_zone")
        if zone:
            band=zone["band_x_m"]
            summary=(f"Best sampled zone X={zone['best_x_m']:.3f} m; preferred band {band[0]:.3f}–{band[1]:.3f} m."
                     if band is not None else "No promising nominal zone found; broad search retained.")
            summary+=f" {len(zone['x_m'])} stations, {zone['representative_count']} area probes, {zone['feedback_seeds']} AT2 seed states. Ranking only."
            chosen=[p for p in result["proposals"] if "zone_quality" in p]
            if chosen:
                speeds=[p["relative_speed_mm_s"] for p in chosen]
                margin=min(p["zone_quality"]["joint_margin_fraction"] for p in chosen)
                summary+=f" Selected cruise {min(speeds):.1f}–{max(speeds):.1f} mm/s; minimum sampled joint margin {margin*100:.2f}%."
            label=QLabel(summary); label.setWordWrap(True); layout.addWidget(label)
            zone_button=QPushButton("Show World X zone ranking")
            zone_button.clicked.connect(self.show_zone); layout.addWidget(zone_button)
        workspace_info=result.get("inverse_workspace",{})
        map_label=QLabel(f"Inverse workspace: {workspace_info.get('samples',0):,} samples; "
            f"{workspace_info.get('source','unavailable')}; "
            f"{workspace_info.get('gpu_batches',0)} GPU build batches. "
            "Sampled seed index only, not a learned model or feasibility certificate.")
        map_label.setWordWrap(True); layout.addWidget(map_label)
        reach=QLabel(result["reach_reason"]); reach.setWordWrap(True); layout.addWidget(reach)
        row=QHBoxLayout()
        self.groups=QComboBox(); self.groups.addItem("All selected groups",None)
        for g in result["groups"]: self.groups.addItem(f"Group {g['group_id']}",g["group_id"])
        row.addWidget(self.groups)
        self.heatmap=QComboBox()
        self.heatmap.addItem("Scheduled sampled coverage","face_fraction")
        self.heatmap.addItem("Geometry candidate union","geometry_face_fraction")
        if result["schedule_kind"]=="IK_SCREENED":
            self.heatmap.addItem("Workspace IK union","workspace_ik_face_fraction")
        row.addWidget(self.heatmap)
        row.addWidget(QLabel("Green: covered / yellow: partial / red: uncovered / grey: other"))
        layout.addLayout(row)
        self.plot=QtInteractor(self); layout.addWidget(self.plot.interactor,1)
        self.reference=preview_world_points(vertices,product)
        self.reference_x_m=float(product[0,3])
        self.mesh=pv.PolyData(self.reference.copy(),np.column_stack((np.full(len(faces),3),faces)).ravel())
        self.mesh.cell_data["coverage_rgb"]=np.zeros((len(faces),3),np.uint8)
        self.plot.add_mesh(self.mesh,scalars="coverage_rgb",rgb=True,preference="cell",show_scalar_bar=False,lighting=False)
        self.plot.add_axes(); _apply_camera(self.plot,camera); self.path_actor=None
        self.status=QLabel("Select a stroke to see its timed World TCP path."); layout.addWidget(self.status)
        self.summary=QLabel(); self.summary.setWordWrap(True); layout.addWidget(self.summary)
        self.table=QTableWidget(0,11)
        self.table.setHorizontalHeaderLabels(["Stroke","Group","Surface IDs","Strategy","Start X (m)","End X (m)","Start (s)","End (s)",
            "Reserved gap (s)","Relative speed (mm/s)","Numerical IK"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.currentCellChanged.connect(self.show_path)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setMinimumHeight(185); layout.addWidget(self.table)
        buttons=QDialogButtonBox(QDialogButtonBox.Close); buttons.rejected.connect(self.reject)
        export=QPushButton("Export timed preview CSV (not executable)")
        export.clicked.connect(self.export); buttons.addButton(export,QDialogButtonBox.ActionRole)
        export.setEnabled(bool(result["proposals"]))
        diagnostics=QPushButton("Export failed IK trials CSV")
        diagnostics.clicked.connect(self.export_diagnostics)
        diagnostics.setEnabled(bool(result.get("ik_diagnostics")))
        buttons.addButton(diagnostics,QDialogButtonBox.ActionRole)
        workspace=QPushButton("Export IK workspace map CSV")
        workspace.clicked.connect(self.export_workspace)
        workspace.setEnabled(bool(result.get("workspace_records")))
        buttons.addButton(workspace,QDialogButtonBox.ActionRole)
        coverage=QPushButton("Export surface coverage CSV")
        coverage.clicked.connect(self.export_coverage)
        buttons.addButton(coverage,QDialogButtonBox.ActionRole)
        layout.addWidget(buttons)
        self.heatmap.currentIndexChanged.connect(self.refresh)
        self.groups.currentIndexChanged.connect(self.refresh); self.refresh()

    def refresh(self,*_):
        gid=self.groups.currentData()
        data=self.result if gid is None else next(g for g in self.result["groups"] if g["group_id"]==gid)
        mask=np.asarray(data["target_mask"]); frac=np.asarray(data[self.heatmap.currentData()])
        colors=np.tile(np.array([95,105,115],np.uint8),(len(mask),1))
        colors[mask,0]=np.minimum(255,510*(1-frac[mask])).astype(np.uint8)
        colors[mask,1]=np.minimum(220,440*frac[mask]).astype(np.uint8); colors[mask,2]=55
        self.mesh.cell_data["coverage_rgb"][:]=colors
        self.mesh.GetCellData().GetArray("coverage_rgb").Modified(); self.mesh.Modified()
        self.proposals=data["proposals"]; self.show_path(-1)
        total=data["target_area_mm2"]; area=data["covered_area_mm2"]; potential=data["potential_area_mm2"]
        display=coverage_text(100*area/total,data["all_samples_covered"])
        reasons=", ".join(f"{k}: {v}" for k,v in sorted(self.result["rejected"].items()) if v)
        kind=self.result.get("schedule_kind","GEOMETRY_ONLY")
        search=self.result.get("ik_search",{})
        mode=("IK-screened strokes only" if kind=="IK_SCREENED" else "GEOMETRY ONLY — IK not checked")
        timing=f"Global painting {self.result.get('paint_time_s',0):.2f}s; estimated transfer gaps {self.result.get('transfer_gap_s',0):.2f}s."
        group_search=search.get("groups",{}).get(gid,{}) if gid is not None else {}
        trial=(f" Workspace IK: {search['placements_passed']}/{search['placements_tested']} placements passed; "
               f"{search.get('workers',1)} workers; {search.get('optimizer','')}. "
               f"Attempts: {search.get('total_attempts',search['placements_tested'])}; distinct candidates {search.get('distinct_candidates_tested',0)}/{search.get('catalogue_candidates',0)}; "
               f"Map-ranked {search.get('workspace_ranked_candidates',0)} candidates; graph passes {search.get('workspace_graph_passes',0)}; "
               f"resumed {search.get('resumed_attempts',0)} ({search.get('resumed_passed',0)} passed); "
               f"split recovery {self.result.get('ik_split_attempts',0)}; merged attempts {self.result.get('ik_merge_attempts',0)}; "
               f"bidirectional joins {search.get('bidirectional_passes',0)}; GPU direct-checked knots {search.get('gpu_direct_knots',0)}; "
               f"gap placements passed {search.get('slot_placements_passed',0)}. "
               + (f"Selected group: {group_search['passed']}/{group_search['tested']} passed at "
                  f"{group_search['distinct_x']} tested X points. " if group_search else "")
               + (" Time/trial budget reached." if any(search.get(k) for k in
                  ("deadline_reached","trial_budget_reached","placement_budget_reached")) else "")) if search else ""
        repairs=self.result.get("coverage_repair",{})
        repair_text=", ".join(f"{p}: {repairs.get(p+'_admitted',0)} new candidates" for p in ("annular_geometry","annular_ik","annular_schedule","workspace","geometry","ik","schedule"))
        geo_percent=coverage_text(100*potential/total,data["no_candidate_samples"]==0)
        ik_percent=(coverage_text(100*data["workspace_ik_area_mm2"]/total,data["ik_uncovered_samples"]==0)
                    if kind=="IK_SCREENED" else "not checked")
        self.summary.setText(f"V6 repairs ({repair_text}). {mode} · {timing}{trial} Scheduled sampled area: {display} ({area:.1f}/{total:.1f} mm²) · "
            f"Geometry union: {geo_percent} ({potential:.1f} mm²) · Workspace IK union: {ik_percent} · "
            f"Scheduled IK area: {data['ik_area_mm2']:.1f} mm² · "
            f"{len(self.proposals)} strokes · {data['no_candidate_samples']} samples without a candidate, "
            f"{data['uncovered_samples']-data['no_candidate_samples']} not scheduled. "
            "Bounded search, not proof of optimality or infeasibility."
            + (f" Rejections / budgets: {reasons}" if reasons else ""))
        self.table.blockSignals(True); self.table.clearSelection(); self.table.setRowCount(len(self.proposals))
        for i,p in enumerate(self.proposals):
            values=(p["stroke_id"],p["group_id"],";".join(map(str,p["surface_ids"])),p["strategy"],f"{p['start_x_m']:.4f}",f"{p['end_x_m']:.4f}",
                f"{p['start_s']:.3f}",f"{p['end_s']:.3f}",f"{p['reserved_before_s']:.3f}",
                f"{p['relative_speed_mm_s']:.1f}",p["ik_status"])
            for j,v in enumerate(values): self.table.setItem(i,j,QTableWidgetItem(str(v)))
        self.table.blockSignals(False)

    def show_path(self,row,*_):
        if self.path_actor is not None:
            self.plot.remove_actor(self.path_actor,render=False); self.path_actor=None
        points=self.reference.copy()
        if 0<=row<len(self.proposals):
            p=self.proposals[row]
            points[:,0]+=1000*(p["start_x_m"]-self.reference_x_m)
            xyz=np.asarray(p["world_tcp_m"])*1000.
            # A stationary TCP deliberately renders as a single point.
            path=pv.PolyData(xyz[:1]) if np.ptp(xyz,axis=0).max()<1e-7 else pv.lines_from_points(xyz)
            self.path_actor=self.plot.add_mesh(path,color="#f7e26b",line_width=4,point_size=12,
                render_points_as_spheres=True,pickable=False)
            self.status.setText(f"World TCP path, product displayed at stroke start X={p['start_x_m']:.4f} m; "
                f"{len(xyz)} sampled poses. Heatmap is cumulative."
                + (" Earlier than current product X; future run only."
                   if p["start_x_m"]<self.reference_x_m-1e-9 else ""))
        else: self.status.setText("Select a stroke to see its timed World TCP path.")
        # Follow the displayed product so distant offline X placements remain visible.
        delta=float(points[0,0]-self.mesh.points[0,0])
        if abs(delta)>1e-7:
            camera=self.plot.camera
            pos=camera.GetPosition(); focal=camera.GetFocalPoint()
            camera.SetPosition(pos[0]+delta,pos[1],pos[2])
            camera.SetFocalPoint(focal[0]+delta,focal[1],focal[2])
        self.mesh.points=points; self.mesh.Modified(); self.plot.renderer.ResetCameraClippingRange(); self.plot.render()

    def export(self):
        from core.conveyor_native import save_preview_csv
        path,_=QFileDialog.getSaveFileName(self,"Save non-executable timed preview","robot1_conveyor_native_preview.csv","CSV (*.csv)")
        if not path: return
        if not path.lower().endswith(".csv"): path+=".csv"
        try: save_preview_csv(path,self.result)
        except (OSError,ValueError) as exc: QMessageBox.warning(self,"Export preview",str(exc))

    def export_diagnostics(self):
        from core.conveyor_native import save_ik_diagnostics_csv
        path,_=QFileDialog.getSaveFileName(self,"Save unscheduled trial diagnostics",
            "robot1_conveyor_native_failed_ik.csv","CSV (*.csv)")
        if not path: return
        if not path.lower().endswith(".csv"): path+=".csv"
        try: save_ik_diagnostics_csv(path,self.result)
        except (OSError,ValueError) as exc: QMessageBox.warning(self,"Export diagnostics",str(exc))

    def export_workspace(self):
        from core.conveyor_native import save_workspace_csv
        path,_=QFileDialog.getSaveFileName(self,"Save exact tested IK workspace placements",
            "robot1_conveyor_native_workspace.csv","CSV (*.csv)")
        if not path: return
        if not path.lower().endswith(".csv"): path+=".csv"
        try: save_workspace_csv(path,self.result)
        except (OSError,ValueError) as exc: QMessageBox.warning(self,"Export workspace",str(exc))

    def export_coverage(self):
        from core.conveyor_native import save_surface_coverage_csv
        path,_=QFileDialog.getSaveFileName(self,"Save per-surface sampled area",
            "robot1_conveyor_native_surface_coverage.csv","CSV (*.csv)")
        if not path: return
        if not path.lower().endswith(".csv"): path+=".csv"
        try: save_surface_coverage_csv(path,self.result)
        except (OSError,ValueError) as exc: QMessageBox.warning(self,"Export surface coverage",str(exc))

    def done(self,value):
        self.plot.close(); super().done(value)

