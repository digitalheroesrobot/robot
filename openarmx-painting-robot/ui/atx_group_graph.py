"""Read-only group-by-group X availability plot for the ATX catalogue."""
import numpy as np
from PySide6.QtCore import Qt,QPointF,QRectF,Signal
from PySide6.QtGui import QBrush,QColor,QPainter,QPen
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,
    QToolTip,QTableWidget,QTableWidgetItem,QHeaderView,QAbstractItemView,QPushButton)
from core.atx_group_availability import group_availability


class GroupPlot(QWidget):
    station_selected=Signal(int)

    def __init__(self,parent=None):
        super().__init__(parent)
        self.rows=[]; self.grid=np.array([]); self.selected=0; self.provisional=False
        self.selected_window=None
        self.setMinimumHeight(240)
        self.setMouseTracking(True)

    def set_rows(self,rows):
        self.rows=rows
        self.grid=np.asarray([r["x_m"] for r in rows])
        self.update()

    def set_station(self,index):
        self.selected=index
        self.update()

    def set_window(self,start,end):
        self.selected_window=None if start is None or end is None else (start,end)
        self.update()

    def plot_rect(self):
        return QRectF(57,20,max(1,self.width()-80),max(1,self.height()-63))

    def xy(self,x,percent):
        rect=self.plot_rect()
        span=self.grid[-1]-self.grid[0]
        ratio=(x-self.grid[0])/span if span else .5
        return QPointF(rect.left()+ratio*rect.width(),rect.bottom()-percent/100*rect.height())

    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        fg=self.palette().windowText().color()
        p.setPen(fg)
        if not len(self.grid):
            p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"No sparse poses in this group")
            return
        rect=self.plot_rect()
        for y in (0,25,50,75,100):
            pt=self.xy(self.grid[0],y)
            p.setPen(QPen(QColor("#64748b"),1,Qt.PenStyle.DotLine))
            p.drawLine(QPointF(rect.left(),pt.y()),QPointF(rect.right(),pt.y()))
            p.setPen(fg)
            p.drawText(QRectF(0,pt.y()-9,50,18),Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter,f"{y}%")
        for x in np.linspace(self.grid[0],self.grid[-1],5) if len(self.grid)>1 else self.grid:
            pt=self.xy(x,0)
            p.drawText(QRectF(pt.x()-35,rect.bottom()+5,70,18),Qt.AlignmentFlag.AlignHCenter,f"{x:.3f}")
        p.drawText(QRectF(rect.left(),rect.bottom()+23,rect.width(),18),
                   Qt.AlignmentFlag.AlignHCenter,"Product World X (m)")
        p.save(); p.setClipRect(rect.adjusted(-5,-5,5,5))
        if self.selected_window:
            a,b=self.selected_window
            left=self.xy(a,0).x();right=self.xy(b,0).x()
            p.fillRect(QRectF(left,rect.top(),max(2.,right-left),rect.height()),QColor(112,165,255,48))
            p.setPen(QPen(QColor("#70a5ff"),1.5))
            p.drawLine(self.xy(a,0),self.xy(a,100))
            p.drawLine(self.xy(b,0),self.xy(b,100))
        previous=None
        for row in self.rows:
            pt=self.xy(row["x_m"],row["percent"])
            if row["state"]=="untested":
                # Unknown sample: no line or fabricated zero.
                previous=None
                continue
            complete=row["state"]=="complete"
            color=QColor(("#70a5ff" if self.provisional else "#35b798") if complete else "#efad45")
            if complete and previous is not None:
                p.setPen(QPen(color,1.4)); p.drawLine(previous,pt)
            previous=pt if complete else None
            p.setPen(QPen(color,1.5))
            p.setBrush(QBrush(color) if complete else QBrush(Qt.BrushStyle.NoBrush))
            p.drawEllipse(pt,2.6 if complete else 3.5,2.6 if complete else 3.5)
        if 0<=self.selected<len(self.grid):
            x=self.grid[self.selected]
            p.setPen(QPen(QColor("#70a5ff"),1.5,Qt.PenStyle.DashLine))
            p.drawLine(self.xy(x,0),self.xy(x,100))
        p.restore()

    def nearest(self,pos):
        rect=self.plot_rect()
        if not len(self.grid) or not rect.contains(pos): return None
        target=self.grid[0]+(pos.x()-rect.left())/rect.width()*(self.grid[-1]-self.grid[0])
        i=min(len(self.grid)-1,int(np.searchsorted(self.grid,target)))
        if i and abs(self.grid[i-1]-target)<abs(self.grid[i]-target): i-=1
        return i

    def mouseMoveEvent(self,event):
        i=self.nearest(event.position())
        if i is None:
            QToolTip.hideText(); return
        r=self.rows[i]
        QToolTip.showText(event.globalPosition().toPoint(),
            f"X = {r['x_m']:.6f} m\n{r['passed']}/{r['total']} {'IK-provisional' if self.provisional else 'confirmed'} ({r['percent']:.1f}%)\n"
            f"{r['unresolved']} unresolved · {r['outside_bound']} outside reach bound\n"
            f"{r['unknown']} not checked · {r['state']}",self)

    def mousePressEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton:
            i=self.nearest(event.position())
            if i is not None: self.station_selected.emit(i)


def _ranges_text(ranges):
    if not ranges: return "None found"
    return ", ".join(f"{a:.4f}" if a==b else f"{a:.4f}–{b:.4f}" for a,b in ranges)+" m"


class ATXGroupGraph(QWidget):
    station_selected=Signal(int)
    show_3d=Signal()

    def __init__(self,result,parent=None,*,availability=None):
        super().__init__(parent)
        self.provisional=result.get("status")=="ATX_HOLE_IK_PROVISIONAL"
        self.label="IK-provisional" if self.provisional else "confirmed"
        self.data=group_availability(result) if availability is None else availability
        layout=QVBoxLayout(self)
        self.overview=QTableWidget(len(self.data),4)
        self.overview.setHorizontalHeaderLabels(["Group","Best "+self.label,"Best sampled X (m)","All poses IK-provisional at X (m)" if self.provisional else "All generated poses passed at X (m)"])
        self.overview.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.overview.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.overview.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.overview.verticalHeader().hide()
        self.overview.setMaximumHeight(min(180,52+30*len(self.data)))
        self.groups=QComboBox()
        for row,(gid,info) in enumerate(self.data.items()):
            self.groups.addItem(f"Group {gid} · {info['total']} poses",gid)
            xs=info["best_x_m"]
            representative=(", ".join(f"{x:.4f}" for x in xs[:3])+ (f" (+{len(xs)-3} more)" if len(xs)>3 else "")) if xs else "None"
            values=(str(gid),f"{info['best_pass_count']}/{info['total']}",representative,
                    _ranges_text(info["fully_available_x_m"]))
            for col,value in enumerate(values):
                item=QTableWidgetItem(value)
                item.setToolTip(value)
                self.overview.setItem(row,col,item)
        layout.addWidget(self.overview)
        layout.addWidget(self.groups)
        self.summary=QLabel(); self.summary.setWordWrap(True); layout.addWidget(self.summary)
        legend=QLabel("Confirmed sparse poses / all generated poses in this group. "
            "Green: all candidate poses checked (outside-bound poses counted separately). "
            "Amber ring: partial result, confirmed lower bound. Blank: untested. "
            "Lines connect adjacent tested samples only; no continuous motion is certified.")
        if self.provisional:
            legend.setText("PROVISIONAL IK-only availability — collision checks deferred to AT2. "
                "Blue: all candidate poses accounted for. Amber: partial scan. Blank: untested. "
                "No continuous motion or collision safety certified.")
        legend.setWordWrap(True); layout.addWidget(legend)
        self.plot=GroupPlot(); self.plot.provisional=self.provisional; layout.addWidget(self.plot,1)
        self.detail=QLabel(); self.detail.setWordWrap(True)
        controls=QHBoxLayout(); controls.addWidget(self.detail,1)
        button=QPushButton("Show selected X in 3D"); button.clicked.connect(lambda _checked=False:self.show_3d.emit())
        controls.addWidget(button); layout.addLayout(controls)
        self.groups.currentIndexChanged.connect(self.refresh)
        self.overview.cellClicked.connect(lambda row,col:self.groups.setCurrentIndex(row))
        self.plot.station_selected.connect(self.station_selected.emit)
        self.refresh()

    def refresh(self,*_):
        info=self.data.get(self.groups.currentData())
        if not info: return
        self.plot.set_rows(info["rows"])
        missing=info.get("surfaces_without_sparse_controls",[])
        warning=("\nSelected surfaces without sparse controls (uncovered): "
                 +", ".join(map(str,missing))) if missing else ""
        if not info["total"]:
            self.summary.setText(f"Group {self.groups.currentData()}: no geometry-checked sparse poses generated."+warning)
            self.detail.setText("No independently available pose can be reported for this group.")
            return
        self.summary.setText(f"Group {self.groups.currentData()}: best {self.label} {info['best_pass_count']}/{info['total']} · "
            f"{info['complete_positions']}/{len(info['rows'])} X samples fully accounted for.\n"
            f"All generated poses {self.label} at sampled X: {_ranges_text(info['fully_available_x_m'])}"+warning)
        self.set_station(self.plot.selected)

    def set_station(self,index):
        self.plot.set_station(index)
        info=self.data.get(self.groups.currentData())
        if info and 0<=index<len(info["rows"]):
            r=info["rows"][index]
            self.detail.setText(f"Selected X {r['x_m']:.6f} m: {r['passed']}/{r['total']} {self.label}, "
                f"{r['unresolved']} unresolved, {r['outside_bound']} outside bound, {r['unknown']} untested.")

