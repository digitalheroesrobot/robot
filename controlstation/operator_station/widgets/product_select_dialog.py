"""Product selection dialog and STL preview widgets."""

from PySide6.QtCore import Qt, QEvent

from ..config import ACTIVE_ROBOTS
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton,
    QVBoxLayout, QWidget, QScrollArea,
)


class STLPreview(QWidget):
    """Interactive shaded STL preview with rotation, zoom, and visible mesh edges."""
    def __init__(self, path=None, parent=None, interactive=True):
        super().__init__(parent)
        self.path = None
        self.interactive = interactive
        self.triangles = []
        self.yaw = -0.65
        self.pitch = 0.48
        self.zoom = 0.78
        self._drag_pos = None
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setMinimumSize(160, 140)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet("background-color:#07121A; border:1px solid #24404C;")
        self.set_path(path)

    def set_path(self, path):
        from pathlib import Path
        import struct, re
        self.path = str(path) if path else None
        self.triangles = []
        if self.path:
            data = Path(self.path).read_bytes()
            raw = []
            if len(data) >= 84:
                count = struct.unpack_from("<I", data, 80)[0]
                if 84 + count * 50 == len(data):
                    off = 84
                    for _ in range(count):
                        v = struct.unpack_from("<12fH", data, off)
                        raw.append((v[3:6], v[6:9], v[9:12]))
                        off += 50
            if not raw:
                vertices = [tuple(map(float, x)) for x in re.findall(
                    rb"vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", data)]
                raw = [vertices[i:i+3] for i in range(0, len(vertices)-2, 3)]
            points = [p for tri in raw for p in tri]
            if not points:
                raise ValueError(f"No triangles found in STL: {self.path}")
            center = [0.5 * (min(p[i] for p in points) + max(p[i] for p in points)) for i in range(3)]
            span = max(max(p[i] for p in points) - min(p[i] for p in points) for i in range(3)) or 1.0
            self.triangles = [tuple(tuple((p[i] - center[i]) / span for i in range(3)) for p in tri) for tri in raw]
        self.update()

    def mousePressEvent(self, event):
        if self.interactive and event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.interactive and self._drag_pos is not None:
            pos = event.position().toPoint()
            delta = pos - self._drag_pos
            self._drag_pos = pos
            self.yaw += delta.x() * 0.012
            self.pitch = max(-1.45, min(1.45, self.pitch + delta.y() * 0.012))
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.interactive and event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        if not self.interactive:
            event.ignore()
            return
        factor = 1.12 if event.angleDelta().y() > 0 else 1 / 1.12
        self.zoom = max(0.25, min(3.5, self.zoom * factor))
        self.update()
        event.accept()

    def paintEvent(self, event):
        import math
        from PySide6.QtGui import QPainter, QPolygonF, QColor, QPen, QBrush
        from PySide6.QtCore import QPointF
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#07121A"))
        if not self.triangles:
            painter.setPen(QColor("#AFC2CD"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "NO PRODUCT")
            painter.end()
            return

        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        projected = []
        for tri in self.triangles:
            pts = []
            for x, y, z in tri:
                xr = x * cy - y * sy
                yr = x * sy + y * cy
                yp = yr * cp - z * sp
                zp = yr * sp + z * cp
                pts.append((xr, -yp, zp))
            a, b, c = pts
            ux, uy, uz = b[0]-a[0], b[1]-a[1], b[2]-a[2]
            vx, vy, vz = c[0]-a[0], c[1]-a[1], c[2]-a[2]
            nx, ny, nz = uy*vz-uz*vy, uz*vx-ux*vz, ux*vy-uy*vx
            length = math.sqrt(nx*nx+ny*ny+nz*nz) or 1.0
            nx, ny, nz = nx/length, ny/length, nz/length
            light = max(0.0, nx*0.35 + ny*(-0.45) + nz*0.82)
            intensity = 0.38 + 0.62 * light
            depth = sum(p[2] for p in pts) / 3
            projected.append((depth, pts, intensity))
        all_pts = [p for _, tri, _ in projected for p in tri]
        xmin, xmax = min(p[0] for p in all_pts), max(p[0] for p in all_pts)
        ymin, ymax = min(p[1] for p in all_pts), max(p[1] for p in all_pts)
        base = min((self.width()-44)/max(xmax-xmin,1e-6), (self.height()-44)/max(ymax-ymin,1e-6))
        scale = base * self.zoom
        cx, cy2 = (xmin+xmax)/2, (ymin+ymax)/2
        for depth, tri, intensity in sorted(projected, key=lambda item:item[0]):
            poly = QPolygonF([QPointF((x-cx)*scale+self.width()/2, (y-cy2)*scale+self.height()/2) for x,y,_ in tri])
            shade = int(142 + 42 * intensity)
            painter.setBrush(QBrush(QColor(shade, shade, shade + 2)))
            painter.setPen(QPen(QColor("#64717A"), 0.55))
            painter.drawPolygon(poly)
        painter.setPen(QPen(QColor("#294B59"), 0.7))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(self.rect().adjusted(0,0,-1,-1))
        if self.interactive:
            painter.setPen(QColor("#8199A5"))
            painter.drawText(10, self.height()-10, "Drag: rotate    Wheel: zoom")
        painter.end()


class ObjectSelectDialog(QDialog):
    def __init__(self, products_dir, parent=None):
        super().__init__(parent)
        from pathlib import Path
        self.products_dir=Path(products_dir)
        self.selected_product=None
        self.selected_preview_pixmap=None
        self.view_mode="column"
        self.buttons={}
        self.cards={}
        self.setWindowTitle("PRODUCT SELECT")
        self.setMinimumSize(900,600)
        self.resize(1080,700)
        self.setStyleSheet("""
            QDialog {background:#07121A;}
            QLabel {color:#D8E2EA;}
            QPushButton {color:#55E6D2;background:#0B1C26;border:1px solid #286071;
                border-radius:4px;padding:9px 18px;font-weight:700;}
            QPushButton:checked {background:#15505A;border:3px solid #55E6D2;color:#FFFFFF;}
            QPushButton#GridProductButton {padding:4px 6px; min-height:25px; max-height:29px;}
            QPushButton#GridProductButton[selected="true"] {background:#15505A;border:3px solid #55E6D2;color:#FFFFFF;}
            QFrame#ProductCard[selected="true"] {background-color:#12313A;border:3px solid #55E6D2;border-radius:2px;}
        """)
        root=QVBoxLayout(self)
        header=QHBoxLayout()
        header.addStretch()
        title=QLabel("SELECT PRODUCT")
        title.setStyleSheet("font-size:23px;font-weight:800;")
        header.addWidget(title)
        header.addStretch()
        self.column_btn=QPushButton("☷")
        self.column_btn.setCheckable(True); self.column_btn.setChecked(True)
        self.column_btn.setToolTip("Column view")
        self.grid_btn=QPushButton("▦")
        self.grid_btn.setCheckable(True); self.grid_btn.setToolTip("Grid view")
        self.column_btn.clicked.connect(lambda:self._show_mode("column"))
        self.grid_btn.clicked.connect(lambda:self._show_mode("grid"))
        header.addWidget(self.column_btn); header.addWidget(self.grid_btn)
        root.addLayout(header)
        self.content=QWidget()
        self.content_layout=QHBoxLayout(self.content)
        self.content_layout.setContentsMargins(0,0,0,0)
        root.addWidget(self.content,1)
        footer=QHBoxLayout(); footer.addStretch()
        cancel=QPushButton("CANCEL"); cancel.clicked.connect(self.reject)
        select=QPushButton("SELECT"); select.clicked.connect(self._accept_selection)
        footer.addWidget(cancel); footer.addWidget(select); root.addLayout(footer)
        self._scan()
        self._show_mode("column")

    def _scan(self):
        self.products={}
        mesh_dir=self.products_dir/"meshes"
        if mesh_dir.is_dir():
            for mesh in sorted(mesh_dir.glob("*")):
                lower_name = mesh.stem.lower()
                if (mesh.is_file() and mesh.suffix.lower()==".stl"
                        and not mesh.stem.startswith("_")
                        and not lower_name.endswith("_collision")
                        and "collision" not in lower_name):
                    name=mesh.stem; td=self.products_dir/"trajectories"
                    self.products[name]={
                        "mesh":mesh,
                        **{f"csv{i}":td/f"{name}_robot_{i}.csv" for i in (1,2,3)},
                        **{f"json{i}":td/f"{name}_robot_{i}.csv.joints.json" for i in (1,2,3)}
                    }

    def _clear(self):
        while self.content_layout.count():
            item=self.content_layout.takeAt(0)
            if item.widget(): item.widget().deleteLater()

    def _show_mode(self,mode):
        from PySide6.QtWidgets import QScrollArea
        self.view_mode=mode
        self.column_btn.setChecked(mode=="column"); self.grid_btn.setChecked(mode=="grid")
        self._clear(); self.buttons={}; self.cards={}
        if mode=="column":
            from PySide6.QtWidgets import QScrollArea
            listing_scroll=QScrollArea()
            listing_scroll.setFixedWidth(180)
            listing_scroll.setWidgetResizable(True)
            listing_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            listing_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            listing_scroll.setStyleSheet(listing_scroll.styleSheet() + " QScrollBar:vertical{background:#0B1C26;width:10px;margin:0;} QScrollBar::handle:vertical{background:#397080;min-height:24px;border-radius:4px;}")
            listing_scroll.setFrameShape(QFrame.Shape.NoFrame)
            listing_scroll.setStyleSheet("QScrollArea{background:#07121A;border:0;} QScrollArea>QWidget>QWidget{background:#07121A;}")
            listing=QFrame()
            listing.setFrameShape(QFrame.Shape.NoFrame)
            listing.setStyleSheet("QFrame{background:#07121A;border-right:2px solid #286071;}")
            col=QVBoxLayout(listing); col.setContentsMargins(0,0,0,0)
            for name in self.products:
                b=QPushButton(name); b.setCheckable(True); b.setAutoExclusive(True); b.setMinimumHeight(48)
                b.setStyleSheet("text-align:left;padding-left:12px;")
                b.clicked.connect(lambda checked=False,n=name:self._choose(n))
                col.addWidget(b); self.buttons[name]=b
            col.addStretch()
            listing_scroll.setWidget(listing)
            self.content_layout.addWidget(listing_scroll)
            self.preview=STLPreview()
            self.content_layout.addWidget(self.preview,1)
            if not self.products: self.preview.update()
            elif self.selected_product: self._choose(self.selected_product)
        else:
            scroll=QScrollArea(); scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            scroll.setStyleSheet("QScrollArea{border:0;background:#07121A;} QScrollArea>QWidget>QWidget{background:#07121A;} QScrollBar:vertical{background:#0B1C26;width:11px;margin:0;} QScrollBar::handle:vertical{background:#397080;min-height:28px;border-radius:4px;}")
            scroll.viewport().setStyleSheet("background:#07121A;")
            area=QFrame(); area.setObjectName("ProductGridArea")
            area.setStyleSheet("QFrame#ProductGridArea{background:#07121A;border:2px solid #35515D;}")
            body=QWidget(); body.setStyleSheet("background:#07121A;")
            grid=QGridLayout(body); grid.setSpacing(8)
            grid.setContentsMargins(8,8,8,8)
            grid.setAlignment(Qt.AlignmentFlag.AlignTop)
            self.cards={}
            for index,(name,paths) in enumerate(self.products.items()):
                card=QFrame()
                card.setFixedHeight(172)
                card.setCursor(Qt.CursorShape.PointingHandCursor)
                card.setObjectName("ProductCard")
                card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
                card.setStyleSheet("QFrame#ProductCard{background-color:#0B1C26;border:1px solid #35515D;border-radius:6px;}")
                layout=QVBoxLayout(card)
                layout.setContentsMargins(5,5,5,5)
                layout.setSpacing(4)
                preview=STLPreview(str(paths["mesh"]), interactive=False)
                preview.installEventFilter(self)
                preview.setMinimumHeight(0)
                preview.setMaximumHeight(132)
                layout.addWidget(preview,1)
                b=QPushButton(name); b.setObjectName("GridProductButton")
                b.setCheckable(False)
                b.clicked.connect(lambda checked=False,n=name:self._choose(n))
                layout.addWidget(b); self.buttons[name]=b
                self.cards[name]=card
                card.installEventFilter(self)
                grid.addWidget(card,index//3,index%3)
                if self.selected_product == name:
                    b.setProperty("selected", True)
                    card.setProperty("selected", True)
                    b.style().unpolish(b); b.style().polish(b)
                    card.style().unpolish(card); card.style().polish(card)
            rows=max(1,(len(self.products)+2)//3)
            body.setMinimumHeight(rows*180+16)
            for column in range(3):
                grid.setColumnStretch(column,1)
            area_layout=QVBoxLayout(area)
            area_layout.setContentsMargins(5,5,5,5)
            area_layout.addWidget(body)
            scroll.setWidget(area); self.content_layout.addWidget(scroll)
            if self.selected_product in self.products:
                self._choose(self.selected_product)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.MouseButtonPress and self.view_mode == "grid":
            for name, card in self.cards.items():
                preview = card.findChild(STLPreview)
                if watched is card or watched is preview:
                    self._choose(name)
                    return False
        return super().eventFilter(watched, event)

    def _choose(self,name):
        self.selected_product=name
        for key,b in self.buttons.items():
            if self.view_mode == "column" and b.isCheckable():
                b.setChecked(key == name)
            b.setProperty("selected", key == name)
            b.style().unpolish(b)
            b.style().polish(b)
            b.update()
        for key,card in self.cards.items():
            card.setProperty("selected", key == name)
            card.style().unpolish(card)
            card.style().polish(card)
            card.update()
        if self.view_mode=="column":
            self.preview.set_path(str(self.products[name]["mesh"]))

    def _accept_selection(self):
        from PySide6.QtWidgets import QMessageBox
        if not self.selected_product:
            QMessageBox.warning(self,"PRODUCT SELECT","Select a product first.")
            return
        paths=self.products[self.selected_product]
        required_files = [f"{kind}{robot}" for robot in ACTIVE_ROBOTS for kind in ("csv", "json")]
        missing=[str(paths[k]) for k in required_files if not paths[k].is_file()]
        if missing:
            QMessageBox.critical(self,"PRODUCT FILE ERROR","Selected product is incomplete. Missing files:\n\n"+"\n".join(missing))
            return
        # Capture the visible preview before the dialog closes; do not parse the STL again.
        preview = None
        if self.view_mode == "column":
            preview = getattr(self, "preview", None)
        elif self.selected_product in self.cards:
            preview = self.cards[self.selected_product].findChild(STLPreview)
        if preview is not None:
            self.selected_preview_pixmap = preview.grab()
        self.accept()

    def selected_product_data(self):
        if not self.selected_product: return None
        p=self.products[self.selected_product]
        return {"name":self.selected_product,"mesh":str(p["mesh"]),
            "trajectories":{i:str(p[f"csv{i}"]) for i in (1,2,3)},
            "joint_trajectories":{i:str(p[f"json{i}"]) for i in (1,2,3)}}


