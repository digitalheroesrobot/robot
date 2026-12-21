"""Read-only 3D geometric coverage and independent time-window proposals."""
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,
    QTableWidget,QTableWidgetItem,QDialogButtonBox,QHeaderView,QAbstractItemView)
from core.standard_waypoints import preview_world_points
from core.standard_x_coverage import coverage_text
from ui.standard_waypoints_dialog import _apply_camera


class ConveyorAssistedReport(QDialog):
    def __init__(self, vertices, faces, world_product, camera, result, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Robot 1 — conveyor-assisted waypoint proposals")
        self.resize(1100,760)
        self.result=result
        root=QVBoxLayout(self)
        note=QLabel("GEOMETRIC PREVIEW ONLY — independent fixed-TCP spray windows. "
            "Not IK, collision-certified robot motion, coating thickness or a combined schedule. "
            "Overlapping windows may be impossible for one robot. Existing routes are unchanged.")
        note.setWordWrap(True)
        root.addWidget(note)
        root.addWidget(QLabel(f"Conveyor: {result['speed_mm_s']:g} mm/s · configured painting maximum: "
            f"{result['paint_speed_mm_s']:g} mm/s · sampled X step: {result['sweep_step_mm']:.2f} mm · "
            f"{result['backend']} ({result['gpu_batches']} GPU batches) · {result['elapsed_s']:.1f} s"))
        row=QHBoxLayout()
        row.addWidget(QLabel("Surface coverage potential"))
        self.groups=QComboBox()
        self.groups.addItem("All selected groups",None)
        for group in result["groups"]:
            self.groups.addItem(f"Group {group['group_id']}",group["group_id"])
        row.addWidget(self.groups)
        row.addWidget(QLabel("Red = uncovered   •   Yellow = partial   •   Green = covered   •   Grey = other"))
        root.addLayout(row)
        self.plot=QtInteractor(self)
        root.addWidget(self.plot.interactor,1)
        self.reference_points=preview_world_points(vertices, world_product)
        self.mesh=pv.PolyData(self.reference_points.copy(),np.column_stack((np.full(len(faces),3),faces)).ravel())
        self.mesh.cell_data["coverage_rgb"]=np.zeros((len(faces),3),np.uint8)
        self.plot.add_mesh(self.mesh,scalars="coverage_rgb",rgb=True,preference="cell",show_scalar_bar=False,
                           lighting=False)
        self.plot.add_axes()
        _apply_camera(self.plot,camera)
        self.station_actor=None
        self.station_status=QLabel("Select a proposal below to see its fixed TCP at the window midpoint.")
        root.addWidget(self.station_status)
        self.summary=QLabel()
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)
        self.table=QTableWidget(0,8)
        self.table.setHorizontalHeaderLabels(["Group","Pose","Start X (m)","End X (m)","Start (s)","End (s)",
                                              "World TCP (m)","New area (mm²)"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.currentCellChanged.connect(self.show_station)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setMinimumHeight(155)
        root.addWidget(self.table)
        close=QDialogButtonBox(QDialogButtonBox.Close)
        close.rejected.connect(self.reject)
        root.addWidget(close)
        self.groups.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def refresh(self,*_):
        gid=self.groups.currentData()
        selected=[g for g in self.result["groups"] if gid is None or g["group_id"]==gid]
        data=self.result if gid is None else selected[0]
        frac=np.asarray(data["face_fraction"])
        mask=np.asarray(data["target_mask"])
        colors=np.tile(np.array([95,105,115],np.uint8),(len(mask),1))
        # Continuous red-yellow-green, unselected grey.
        colors[mask,0]=np.minimum(255,510*(1-frac[mask])).astype(np.uint8)
        colors[mask,1]=np.minimum(220,440*frac[mask]).astype(np.uint8)
        colors[mask,2]=55
        self.mesh.cell_data["coverage_rgb"][:]=colors
        self.mesh.GetCellData().GetArray("coverage_rgb").Modified()
        self.mesh.Modified()
        self.plot.render()
        area=data["covered_area_mm2"]; total=data["target_area_mm2"]
        proposals=[(g,p) for g in selected for p in g["proposals"]]
        self.proposals=proposals
        self.show_station(-1)
        unsupported=sorted({p for g in selected for p in g["unsupported_patches"]})
        truncated=any(g["anchors_available"]>g["anchor_budget"] or any("budget" in k for k in g["rejected"]) for g in selected)
        self.summary.setText(f"Sampled geometric coverage: {coverage_text(100*area/total,data['all_samples_covered'])} "
            f"({area:.1f}/{total:.1f} mm²) · {len(proposals)} sparse fixed TCP poses "
            f"({2*len(proposals)} start/end time markers)."
            + (f" Bore patches left for standard generation: {unsupported}." if unsupported else "")
            + (" Candidate budget reached; coverage is not an exhaustive optimum." if truncated else ""))
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setRowCount(len(proposals))
        for i,(g,p) in enumerate(proposals):
            values=(g["group_id"],i+1,f"{p['start_x_m']:.4f}",f"{p['end_x_m']:.4f}",
                    f"{p['start_s']:.3f}",f"{p['end_s']:.3f}",
                    ", ".join(f"{x:.4f}" for x in p["tcp_world_m"]),f"{p['newly_covered_mm2']:.1f}")
            for j,value in enumerate(values):
                item=QTableWidgetItem(str(value))
                if j==6:
                    item.setToolTip("World spray direction: "+", ".join(f"{x:.4f}" for x in p["axis_world"]))
                self.table.setItem(i,j,item)
        self.table.blockSignals(False)

    def show_station(self,row,*_):
        if self.station_actor is not None:
            self.plot.remove_actor(self.station_actor,render=False)
            self.station_actor=None
        points=self.reference_points.copy()
        if 0<=row<len(self.proposals):
            _,p=self.proposals[row]
            mid=(p["start_x_m"]+p["end_x_m"])/2.
            points[:,0]+=1000*(mid-self.result["start_x_m"])
            tip=np.asarray(p["tcp_world_m"])*1000.
            arrow=pv.Arrow(start=tip,direction=p["axis_world"],scale=35.)
            self.station_actor=self.plot.add_mesh(arrow,color="#f7e26b",pickable=False)
            self.station_status.setText(f"Fixed world TCP at product X={mid:.4f} m (midpoint). "
                f"Spray window {p['start_s']:.2f}–{p['end_s']:.2f} s. Heatmap is cumulative group potential.")
        else:
            self.station_status.setText("Select a proposal below to see its fixed TCP at the window midpoint.")
        self.mesh.points=points
        self.mesh.Modified()
        self.plot.renderer.ResetCameraClippingRange()
        self.plot.render()

    def done(self,value):
        self.plot.close()
        super().done(value)
