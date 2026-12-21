"""Coverage-vs-X chart and exact sample inspector (Qt only, no new dependency)."""
import numpy as np
from PySide6.QtCore import Qt,QPointF,QRectF,QAbstractTableModel,QModelIndex
from PySide6.QtGui import QColor,QPainter,QPainterPath,QPen
from PySide6.QtWidgets import QWidget,QVBoxLayout,QLabel,QTableView,QHeaderView,QToolTip
from core.standard_x_coverage import coverage_text


class CoverageTableModel(QAbstractTableModel):
    headers=("World X (m)","Surface %","Waypoint %","Retained %","Kinematic %")

    def __init__(self,parent=None):
        super().__init__(parent); self.rows=[]; self.static={}

    def set_rows(self,rows,static=()):
        self.beginResetModel(); self.rows=rows; self.static={t["x"]:t for t in static}; self.endResetModel()

    def rowCount(self,parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self,parent=QModelIndex()):
        return 0 if parent.isValid() else 5

    def headerData(self,section,orientation,role=Qt.ItemDataRole.DisplayRole):
        if role==Qt.ItemDataRole.DisplayRole and orientation==Qt.Orientation.Horizontal:
            return self.headers[section]
        return None

    def data(self,index,role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or role!=Qt.ItemDataRole.DisplayRole: return None
        row=self.rows[index.row()]; col=index.column()
        if col==0: return f"{row[0]:.6f}"
        if col==1: return coverage_text(row[1],row[4])
        if col==4:
            trial=self.static.get(row[0])
            if trial is None: return "Untested"
            if trial["coverage_percent"] is None: return "Process rejected"
            return coverage_text(trial["coverage_percent"],trial["complete"])+("" if trial["finished"] else " (partial)")
        return f"{row[col]:.2f}%"


class CoveragePlot(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent); self.info=None; self.rows=None
        self.setMinimumHeight(190)
        self.setMouseTracking(True)

    def set_info(self,info):
        self.info=info
        self.rows=np.asarray([row[:4] for row in info["coverage_curve"]],float) if info else None
        self.update()

    def plot_rect(self):
        return QRectF(45,16,max(1,self.width()-61),max(1,self.height()-48))

    def xy(self,x,y):
        r=self.plot_rect(); lo=self.info["search_min_x_m"]; hi=self.info["search_max_x_m"]
        return QPointF(r.left()+(x-lo)/(hi-lo)*r.width(),r.bottom()-y/100.*r.height())

    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r=self.plot_rect(); foreground=self.palette().windowText().color()
        p.setPen(foreground)
        if self.rows is None or not len(self.rows):
            p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"No evaluated X positions")
            return
        for y in (0,25,50,75,100):
            pos=self.xy(self.info["search_min_x_m"],y)
            p.setPen(QPen(QColor("#687385"),1,Qt.PenStyle.DotLine))
            p.drawLine(pos,QPointF(r.right(),pos.y()))
            p.setPen(foreground)
            p.drawText(QRectF(0,pos.y()-8,40,16),Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter,f"{y}%")
        lo=self.info["search_min_x_m"]; hi=self.info["search_max_x_m"]
        for x in np.linspace(lo,hi,5):
            pos=self.xy(x,0)
            p.drawText(QRectF(pos.x()-30,r.bottom()+3,60,16),Qt.AlignmentFlag.AlignHCenter,f"{x:.3f}")
        p.drawText(QRectF(r.left(),r.bottom()+16,r.width(),16),Qt.AlignmentFlag.AlignHCenter,"World X (m)")
        p.save(); p.setClipRect(r.adjusted(-1,-1,1,1))
        # Keep all evaluated points; no smoothing or extrapolation.
        for col,color,style in ((2,"#8e9bac",Qt.PenStyle.DashLine),(3,"#e5ac48",Qt.PenStyle.DotLine),
                                (1,"#42c3a0",Qt.PenStyle.SolidLine)):
            path=QPainterPath(self.xy(self.rows[0,0],self.rows[0,col]))
            for x,y in self.rows[1:,[0,col]]: path.lineTo(self.xy(x,y))
            p.setPen(QPen(QColor(color),2,style)); p.drawPath(path)
        x=self.info["reference_x_m"]
        if lo<=x<=hi:
            p.setPen(QPen(QColor("#70a5ff"),1,Qt.PenStyle.DashLine))
            p.drawLine(self.xy(x,0),self.xy(x,100))
        best=self.xy(self.info.get("geometric_world_x_m",self.info["world_x_m"]),self.info["search_best_coverage_percent"])
        p.setPen(QPen(foreground,1)); p.setBrush(QColor("#42c3a0")); p.drawEllipse(best,5,5)
        p.setBrush(QColor("#bd84ff")); p.setPen(QPen(QColor("#bd84ff"),1))
        for trial in self.info.get("static_curve",[]):
            if trial["coverage_percent"] is not None:
                p.drawEllipse(self.xy(trial["x"],trial["coverage_percent"]),4,4)
        p.restore()

    def mouseMoveEvent(self,event):
        if self.rows is None or not len(self.rows): return
        r=self.plot_rect(); pos=event.position()
        if not r.contains(pos): QToolTip.hideText(); return
        x=self.info["search_min_x_m"]+(pos.x()-r.left())/r.width()*(self.info["search_max_x_m"]-self.info["search_min_x_m"])
        idx=int(np.searchsorted(self.rows[:,0],x))
        idx=min(len(self.rows)-1,max(0,idx))
        if idx and abs(self.rows[idx-1,0]-x)<abs(self.rows[idx,0]-x): idx-=1
        row=self.info["coverage_curve"][idx]
        trial=next((t for t in self.info.get("static_curve",[]) if t["x"]==row[0]),None)
        static="Untested" if trial is None else (
            "Process rejected" if trial["coverage_percent"] is None else
            coverage_text(trial["coverage_percent"],trial["complete"]))
        if trial and trial.get("reason"): static+=" · "+trial["reason"]
        QToolTip.showText(event.globalPosition().toPoint(),
            f"X = {row[0]:.6f} m\nSurface: {coverage_text(row[1],row[4])}\n"
            f"Waypoint geometry: {row[2]:.2f}%\nRetained continuous: {row[3]:.2f}%\nKinematic: {static}",self)


class StandardCoverageGraph(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent)
        layout=QVBoxLayout(self); layout.setContentsMargins(5,5,5,5)
        self.summary=QLabel(); self.summary.setWordWrap(True); layout.addWidget(self.summary)
        legend=QLabel("Green: selected surface · Gray dashed: waypoint geometry\nAmber dotted: continuous samples · Blue vertical: configured X · Purple points: checked kinematic coverage")
        legend.setWordWrap(True); layout.addWidget(legend)
        self.plot=CoveragePlot(); layout.addWidget(self.plot,2)
        self.model=CoverageTableModel(self)
        self.table=QTableView(); self.table.setModel(self.model)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setMinimumHeight(90)
        layout.addWidget(self.table,1)

    def set_group(self,gid,info):
        self.plot.set_info(info)
        self.model.set_rows(info["coverage_curve"] if info else [],info.get("static_curve",[]) if info else [])
        if not info:
            self.summary.setText("No generated strokes for this group; no X search was performed.")
            return
        best=coverage_text(info["search_best_coverage_percent"],info["search_best_complete"])
        final=coverage_text(info["coverage_percent"],info["all_surface_samples_covered"])
        ceiling=coverage_text(info["generated_surface_ceiling_percent"],info["generated_surface_ceiling_complete"])
        x=info.get("world_x_m")
        recommendation=(f"Recommended X {x:.4f} m: {final} kinematically feasible surface coverage"
                        if x is not None else "No kinematically feasible World X; no strokes available to append")
        self.summary.setText(f"Group {gid} · {info['tested_positions']}/{info['grid_positions']} positions checked (complete grid)\n"
           f"{info['search_min_x_m']:.4f} to {info['search_max_x_m']:.4f} m · step {info['search_step_mm']:g} mm\n"
           f"Geometric best X {info.get('geometric_world_x_m',info['world_x_m']):.4f} m: {best} predicted\n"
           f"{recommendation}\n"
           f"Kinematic trials: {len(info.get('static_curve',[]))}/{info['grid_positions']} (remaining X untested) · "
           + ("kinematic recommendation available" if info.get("static_recommended_world_x_m") is not None else "no kinematic recommendation")
           + f"\nGenerated-stroke coverage ceiling: {ceiling}"
           + ("\nKINEMATIC ANALYSIS BLOCKED: "+info["static_error"] if info.get("static_error") else ""))
