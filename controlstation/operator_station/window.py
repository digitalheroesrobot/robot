#!/usr/bin/env python3
"""Standalone operator HMI shell for the OpenArmX painting cell."""

import sys
from datetime import datetime

from PySide6.QtCore import Qt, QEvent, QTimer, QSize, QByteArray, Signal
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QListWidget, QLineEdit, QMainWindow, QPushButton, QToolButton, QVBoxLayout, QWidget, QSizePolicy, QScrollArea,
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
        missing=[str(paths[k]) for k in ("csv1","csv2","csv3","json1","json2","json3") if not paths[k].is_file()]
        if missing:
            QMessageBox.critical(self,"PRODUCT FILE ERROR","Selected product is incomplete. Missing files:\n\n"+"\n".join(missing))
            return
        self.accept()

    def selected_product_data(self):
        if not self.selected_product: return None
        p=self.products[self.selected_product]
        return {"name":self.selected_product,"mesh":str(p["mesh"]),
            "trajectories":{i:str(p[f"csv{i}"]) for i in (1,2,3)},
            "joint_trajectories":{i:str(p[f"json{i}"]) for i in (1,2,3)}}


class ViewPane(QFrame):
    def __init__(self, title, placeholder, parent=None):
        super().__init__(parent)
        self.setObjectName("ViewPane")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        bar = QHBoxLayout()
        bar.setContentsMargins(12, 5, 8, 5)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("ViewTitle")
        bar.addWidget(self.title_label)
        bar.addStretch()
        self.expand_button = QPushButton("EXPAND")
        self.expand_button.setObjectName("ExpandButton")
        self.expand_button.setFixedSize(118, 40)
        bar.addWidget(self.expand_button)
        layout.addLayout(bar)
        self.view = QLabel(placeholder)
        self.view.setObjectName("ViewPlaceholder")
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view.setWordWrap(True)
        self.view.setMargin(22)
        self.view.setMinimumWidth(0)
        layout.addWidget(self.view, 1)
        self.retry_button = QPushButton("RETRY")
        self.retry_button.setObjectName("ExpandButton")
        self.retry_button.setFixedSize(150, 48)
        self.retry_button.hide()
        layout.addWidget(self.retry_button, 0, Qt.AlignmentFlag.AlignCenter)


class OperatorHMI(QMainWindow):
    page_selected = Signal(str)
    retry_environment = Signal()
    MENU = (("REAL", "📷"), ("SIMULATION", "🎮"), ("ANALYSIS", "📊"),
            ("ADMIN", "🛠️"), ("GUIDE", "📘"))

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Painting Robot Control System")
        self.setMinimumSize(1280, 720)
        self.selected_product = ""
        self.active_page = "REAL"
        self.expanded_view = None
        self._build_ui()
        self._clock = QTimer(self)
        self._clock.timeout.connect(self._update_clock)
        self._clock.start(500)
        self._update_clock()

    def _build_ui(self):
        root_widget = QWidget()
        root_widget.setObjectName("Root")
        self.setCentralWidget(root_widget)
        root = QVBoxLayout(root_widget)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QHBoxLayout()
        header.setContentsMargins(20, 9, 20, 9)
        brand = QLabel("PAINTING ROBOT CONTROL SYSTEM")
        brand.setObjectName("Brand")
        brand.setMinimumHeight(58)
        header.addWidget(brand)
        header.addStretch()
        self.clock_label = QLabel("--:--:--")
        self.clock_label.setObjectName("Clock")
        self.clock_label.setMinimumHeight(58)
        header.addWidget(self.clock_label)
        language = QLabel("EN (US)")
        language.setObjectName("Language")
        language.setMinimumHeight(54)
        header.addWidget(language)
        self.object_button = QPushButton("PRODUCT SELECT")
        self.object_button.setObjectName("ObjectSelect")
        self.object_button.setMinimumHeight(52)
        self.object_button.clicked.connect(self._select_object)
        header.addWidget(self.object_button)
        root.addLayout(header)
        root.addWidget(self._line())

        body = QHBoxLayout()
        body.setSpacing(0)
        self.menu_widget = QWidget()
        self.menu_widget.setObjectName("Menu")
        self.menu_widget.setFixedWidth(144)
        menu_layout = QVBoxLayout(self.menu_widget)
        menu_layout.setContentsMargins(6, 8, 6, 0)
        menu_layout.setSpacing(0)
        self.menu_buttons = {}
        for name, glyph in self.MENU:
            button = QToolButton()
            button.setObjectName("MenuButton")
            button.setText(name)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            button.setIconSize(QSize(70, 70))
            button.setIcon(self._draw_menu_icon(name))
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            button.setMinimumWidth(128)
            button.setAutoRaise(True)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setCheckable(True)
            button.setMinimumHeight(112)
            button.clicked.connect(lambda checked=False, page=name: self._select_page(page))
            menu_layout.addWidget(button)
            self.menu_buttons[name] = button
        menu_layout.addStretch()
        body.addWidget(self.menu_widget)
        body.addWidget(self._vline())

        self.page_host = QWidget()
        self.page_host.setObjectName("PageHost")
        self.page_layout = QVBoxLayout(self.page_host)
        self.page_layout.setContentsMargins(0, 0, 0, 0)
        self.page_layout.setSpacing(0)
        body.addWidget(self.page_host, 1)
        root.addLayout(body, 1)

        self._build_real_page()
        self._select_page("REAL")

    def _draw_menu_icon(self, name):
        # Render consistent, scalable HUD icons from SVG line artwork.
        icons = {
            "REAL": '<rect x="13" y="21" width="70" height="52" rx="10"/><path d="M28 21l6-9h22l6 9"/><circle cx="48" cy="47" r="17"/><circle cx="48" cy="47" r="7"/><path d="M70 31h3"/>',
            "SIMULATION": '<path d="M48 9 83 28 48 47 13 28 48 9Z"/><path d="M13 28v39l35 20 35-20V28M48 47v40"/><path d="m39 35 20 12-20 12V35Z" fill="#55E6D2" stroke="none"/><path d="m24 34 15 9M72 34 57 43" opacity=".65"/>',
            "ANALYSIS": '<rect x="15" y="13" width="66" height="70" rx="8"/><path d="M25 70V55h12v15M45 70V39h12v31M65 70V25h7v45"/><path d="m24 46 17-12 13 5 18-18M65 21h7v7" stroke="#D8F8F4"/>',
            "ADMIN": '<path d="M48 9 76 20v22c0 19-12 31-28 40C32 73 20 61 20 42V20L48 9Z"/><path d="m35 47 9 9 19-21"/><path d="M48 9v12" opacity=".65"/>',
            "GUIDE": '<path d="M48 23c-10-9-22-10-34-7v55c13-3 25-2 34 7 9-9 21-10 34-7V16c-12-3-24-2-34 7Z"/><path d="M48 23v55M24 32c7-1 13 0 18 4M24 45c7-1 13 0 18 4M72 32c-7-1-13 0-18 4M72 45c-7-1-13 0-18 4"/>',
        }
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="96" height="96" viewBox="0 0 96 96">'
               '<g fill="none" stroke="#55E6D2" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round">'
               + icons.get(name, icons["GUIDE"]) + '</g></svg>')
        pixmap = QPixmap(96, 96)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
        renderer.render(painter)
        painter.end()
        return QIcon(pixmap)
    def _build_real_page(self):
        self.work_area = QWidget()
        work = QHBoxLayout(self.work_area)
        work.setContentsMargins(0, 0, 0, 0)
        work.setSpacing(0)
        self.work_layout = work

        self.camera_pane = ViewPane("REAL CAMERA", "LIVE CAMERA FEED")
        self.trajectory_pane = ViewPane("REAL PAINTING TRAJECTORY", "SELECT REAL OR SIMULATION TO START THE ROBOT ENVIRONMENT.")
        self.trajectory_pane.retry_button.clicked.connect(self.retry_environment.emit)
        self.camera_pane.expand_button.clicked.connect(lambda: self._toggle_expand("camera"))
        self.trajectory_pane.expand_button.clicked.connect(lambda: self._toggle_expand("trajectory"))
        work.addWidget(self.camera_pane, 1)
        self.work_divider = self._vline()
        work.addWidget(self.work_divider)
        work.addWidget(self.trajectory_pane, 1)

        self.center_column = QWidget()
        center_layout = QVBoxLayout(self.center_column)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        center_layout.addWidget(self.work_area, 1)
        center_layout.addWidget(self._line())
        controls = QHBoxLayout()
        controls.setContentsMargins(22, 10, 22, 10)
        controls.setSpacing(20)
        controls.addStretch()
        self.control_buttons = []
        for label, name in (("START", "StartButton"), ("STOP", "StopButton"), ("RESET", "ResetButton")):
            button = QPushButton(label)
            button.setObjectName(name)
            button.setMinimumSize(230, 68)
            button.setEnabled(False)
            button.setToolTip("Control function will be connected in a later stage.")
            controls.addWidget(button)
            self.control_buttons.append(button)
        controls.addStretch()
        center_layout.addLayout(controls)

        self.right_rail = QWidget()
        self.right_rail.setObjectName("RightRail")
        self.right_rail.setFixedWidth(360)
        rail = QVBoxLayout(self.right_rail)
        rail.setContentsMargins(0, 0, 0, 0)
        rail.setSpacing(0)

        self.megapose_frame = QFrame()
        self.megapose_frame.setObjectName("RightSection")
        mp = QVBoxLayout(self.megapose_frame)
        mp.setContentsMargins(0, 0, 0, 0)
        mp.setSpacing(0)
        self.megapose_view = QLabel("MEGAPOSE SCREEN\nCAMERA VIEW")
        self.megapose_view.setObjectName("MegaPoseView")
        self.megapose_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.megapose_view.setFixedHeight(270)
        mp.addWidget(self.megapose_view, 0)
        rail.addWidget(self.megapose_frame, 0)

        self.robot_frame = QFrame()
        self.robot_frame.setObjectName("RightSection")
        robot_layout = QVBoxLayout(self.robot_frame)
        robot_layout.setContentsMargins(8, 8, 8, 8)
        robot_layout.setSpacing(6)
        self.robot_frame.setMinimumHeight(160)
        robot_title = QLabel("ROBOT STATUS")
        robot_title.setObjectName("SectionHeader")
        robot_layout.addWidget(robot_title)
        lamp_row = QHBoxLayout()
        lamp_row.setContentsMargins(0, 4, 0, 0)
        lamp_row.setSpacing(10)
        self.robot_lamps = []
        self.robot_states = []
        for number in (1, 2, 3):
            unit = QVBoxLayout()
            unit.setSpacing(5)
            lamp = QLabel()
            lamp.setObjectName("LampUnknown")
            lamp.setFixedSize(48, 48)
            lamp.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label = QLabel(f"ROBOT {number}")
            label.setObjectName("RobotLabel")
            state = QLabel("OFFLINE")
            state.setObjectName("RobotState")
            state.setAlignment(Qt.AlignmentFlag.AlignCenter)
            unit.addWidget(lamp, alignment=Qt.AlignmentFlag.AlignHCenter)
            unit.addWidget(label, alignment=Qt.AlignmentFlag.AlignHCenter)
            unit.addWidget(state, alignment=Qt.AlignmentFlag.AlignHCenter)
            lamp_row.addLayout(unit, 1)
            self.robot_lamps.append(lamp)
            self.robot_states.append(state)
        robot_layout.addLayout(lamp_row)
        rail.addWidget(self.robot_frame, 0)

        self.data_frame = QFrame()
        self.data_frame.setObjectName("RightSection")
        data_layout = QVBoxLayout(self.data_frame)
        data_layout.setContentsMargins(8, 8, 8, 8)
        data_title = QLabel("PRODUCTION DATA")
        data_title.setObjectName("SectionHeader")
        data_layout.addWidget(data_title)
        self.data_scroll = QScrollArea()
        self.data_scroll.setObjectName("ProductionScroll")
        self.data_scroll.setWidgetResizable(True)
        self.data_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.data_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.data_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.data_scroll.setStyleSheet(
            "QScrollArea { background:#07121A; border:0; }"
            "QScrollArea > QWidget > QWidget { background:#07121A; }"
            "QScrollBar:vertical { background:#0B1820; width:7px; margin:2px 0; border:0; }"
            "QScrollBar::handle:vertical { background:#315C68; min-height:30px; border-radius:3px; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }"
            "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background:#0B1820; }"
        )
        self.data_scroll.viewport().setStyleSheet("background:#07121A;")
        data_content = QWidget()
        data_content.setObjectName("ProductionContent")
        data_content.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        data_content.setStyleSheet("background:#07121A;")
        data_rows = QVBoxLayout(data_content)
        data_rows.setContentsMargins(0, 5, 2, 5)
        data_rows.setSpacing(11)
        self.metric_labels = {}
        metrics = (
            ("TIME", "time", "--:--:--"),
            ("PAINT", "paint_speed", "--- mm/s"),
            ("OBJECT", "object_speed", "--- mm/s"),
            ("COUNT", "count", "---"),
        )
        for caption, key, value in metrics:
            tile = QFrame()
            tile.setObjectName("MetricTile")
            tile.setMinimumHeight(82)
            tile.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            tile_layout = QHBoxLayout(tile)
            tile_layout.setContentsMargins(16, 10, 16, 10)
            tile_layout.setSpacing(8)
            name = QLabel(caption)
            name.setObjectName("MetricName")
            if key in ("paint_speed", "object_speed"):
                val = QLabel(
                    '<span style="font-size:27px; font-weight:900;">---</span> '
                    '<span style="font-size:16px; font-weight:700;">mm/s</span>'
                )
                val.setTextFormat(Qt.TextFormat.RichText)
            else:
                val = QLabel(value)
            val.setObjectName("MetricValue")
            val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            tile_layout.addWidget(name, 1)
            tile_layout.addWidget(val, 1)
            data_rows.addWidget(tile)
            self.metric_labels[key] = val
        data_rows.addStretch(1)
        self.data_scroll.setWidget(data_content)
        data_layout.addWidget(self.data_scroll, 1)
        rail.addWidget(self.data_frame, 1)

        self.workspace_row = QWidget()
        workspace_layout = QHBoxLayout(self.workspace_row)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.setSpacing(0)
        workspace_layout.addWidget(self.center_column, 1)
        workspace_layout.addWidget(self._vline())
        workspace_layout.addWidget(self.right_rail)
        self.page_layout.addWidget(self.workspace_row, 1)

        self.bottom_line = self._line()
        self.page_layout.addWidget(self.bottom_line)

    def _line(self):
        line = QFrame()
        line.setObjectName("Boundary")
        line.setFixedHeight(2)
        return line

    def _vline(self):
        line = QFrame()
        line.setObjectName("Boundary")
        line.setFixedWidth(2)
        return line

    def _toggle_expand(self, view_name):
        if self.expanded_view == view_name:
            self.expanded_view = None
        else:
            self.expanded_view = view_name

        if self.expanded_view == "camera":
            self.trajectory_pane.hide()
            self.work_divider.hide()
            self.camera_pane.show()
            self.work_layout.setStretch(0, 1)
            self.camera_pane.expand_button.setText("RESTORE BOTH")
            self.trajectory_pane.expand_button.setText("EXPAND")
        elif self.expanded_view == "trajectory":
            self.camera_pane.hide()
            self.work_divider.hide()
            self.trajectory_pane.show()
            self.work_layout.setStretch(2, 1)
            self.trajectory_pane.expand_button.setText("RESTORE BOTH")
            self.camera_pane.expand_button.setText("EXPAND")
        else:
            self.camera_pane.show()
            self.trajectory_pane.show()
            self.work_divider.show()
            self.work_layout.setStretch(0, 1)
            self.work_layout.setStretch(2, 1)
            self.camera_pane.expand_button.setText("EXPAND")
            self.trajectory_pane.expand_button.setText("EXPAND")

    def _select_object(self):
        from pathlib import Path
        products_dir = Path(__file__).resolve().parent / "products"
        dialog = ObjectSelectDialog(products_dir, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.selected_product = dialog.selected_product_data()
            self.object_button.setText(self.selected_product["name"])

    def set_environment_widget(self, widget):
        self._environment_widget = widget
        self.trajectory_pane.layout().addWidget(widget, 1)
        widget.hide()

    def set_environment_state(self, state, message, retry=False, show_rviz=False):
        self.trajectory_pane.view.setText(message)
        self.trajectory_pane.retry_button.setVisible(bool(retry) and not show_rviz)
        widget = getattr(self, "_environment_widget", None)
        if widget is not None:
            widget.setVisible(bool(show_rviz))
        self.trajectory_pane.view.setVisible(not show_rviz)

    def _select_page(self, page):
        self.active_page = page
        self.page_selected.emit(page)
        for name, button in self.menu_buttons.items():
            button.setChecked(name == page)
        if page in ("REAL", "SIMULATION"):
            if hasattr(self, "other_page"):
                self.other_page.hide()
            self.trajectory_pane.title_label.setText(
                f"{page} PAINTING TRAJECTORY"
            )
            self.workspace_row.show()
            self.bottom_line.show()
            for button in self.control_buttons:
                button.show()
            return
        self.workspace_row.hide()
        self.bottom_line.hide()
        for button in self.control_buttons:
            button.hide()
        if not hasattr(self, "other_page"):
            self.other_page = QLabel()
            self.other_page.setObjectName("OtherPage")
            self.other_page.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.page_layout.insertWidget(0, self.other_page, 1)
        self.other_page.setText(f"{page}\n\nWORKSPACE TO BE DESIGNED")
        self.other_page.show()

    def _update_clock(self):
        self.clock_label.setText(datetime.now().strftime("%H:%M:%S"))
