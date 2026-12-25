"""Product administration tab. Kept separate so future Admin tabs remain modular."""

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QSizePolicy
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QScrollArea, QFrame,
    QLabel, QPushButton, QMessageBox,
)

from ..services.product_catalog import ProductCatalog
from .admin_add_product_dialog import AdminAddProductDialog
from .product_select_dialog import STLPreview


class ProductCard(QFrame):
    clicked = Signal()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class AdminTabProduct(QWidget):
    def __init__(self, products_dir, megapose_widget=None, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet("background:#0B1118;")
        self.catalog = ProductCatalog(products_dir)
        self.megapose_widget = megapose_widget
        self.selected_names = set()
        self.cards = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 18)
        root.setSpacing(12)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.addStretch(1)
        self.add_button = QPushButton("ADD")
        self.delete_button = QPushButton("DELETE")
        self.add_button.setMinimumSize(112, 42)
        self.delete_button.setMinimumSize(112, 42)
        self.add_button.clicked.connect(self._add_product)
        self.delete_button.clicked.connect(self._delete_products)
        actions.addWidget(self.add_button)
        actions.addWidget(self.delete_button)
        root.addLayout(actions)

        products_frame = QFrame()
        products_frame.setObjectName("AdminProductsFrame")
        products_layout = QVBoxLayout(products_frame)
        products_layout.setContentsMargins(8, 8, 8, 8)
        products_layout.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea{background:#0B1118;border:0;} QScrollArea>QWidget>QWidget{background:#0B1118;}")
        scroll.viewport().setStyleSheet("background:#0B1118;")
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.content = QWidget()
        self.content.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.content.setStyleSheet("background:#0B1118;")
        self.content.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        self.grid = QGridLayout(self.content)
        self.grid.setContentsMargins(4, 4, 4, 4)
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(14)
        self.grid.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        scroll.setWidget(self.content)
        products_layout.addWidget(scroll, 1)
        root.addWidget(products_frame, 1)
        self._refresh()

    def _refresh(self):
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.cards.clear()
        self.selected_names.clear()
        products = self.catalog.products()
        columns = 6
        for index, product in enumerate(products):
            name = product.get("name", "")
            card = ProductCard()
            card.setObjectName("AdminProductCard")
            card.setFixedWidth(212)
            card.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            card.setProperty("selected", False)
            card.setCursor(Qt.CursorShape.PointingHandCursor)
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(10, 10, 10, 10)
            preview = STLPreview(interactive=False)
            preview.setFixedSize(188, 154)
            mesh_path = Path(self.catalog.products_dir) / product.get("stl_file", "")
            try:
                if mesh_path.is_file():
                    preview.set_path(str(mesh_path))
                else:
                    preview.set_path(None)
            except Exception:
                preview.set_path(None)
            card_layout.addWidget(preview, 1)
            name_label = QLabel(name)
            name_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            name_label.setFixedSize(188, 44)
            name_label.setObjectName("AdminProductName")
            card_layout.addWidget(name_label)
            card.clicked.connect(
                lambda product_name=name, product_card=card:
                    self._toggle_product(
                        product_name, product_card,
                        product_name not in self.selected_names,
                    )
            )
            self.cards[name] = (card, name_label)
            self.grid.addWidget(card, index // columns, index % columns, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.delete_button.setEnabled(False)

    def _toggle_product(self, name, card, checked):
        if checked:
            self.selected_names.add(name)
        else:
            self.selected_names.discard(name)
        card.setProperty("selected", checked)
        card.style().unpolish(card)
        card.style().polish(card)
        self.delete_button.setEnabled(bool(self.selected_names))

    def _add_product(self):
        dialog = AdminAddProductDialog(
            self.megapose_widget, self,
            existing_product_names=[item.get("name", "") for item in self.catalog.products()],
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        values = dialog.values()
        try:
            if not values["stl_source"]:
                raise ValueError("Select an STL file.")
            if not values["name"]:
                raise ValueError("Enter a product name.")
            self.catalog.add(
                values["name"], values["stl_source"],
                path_value=values["path"], pose=values["pose"],
            )
        except Exception as exc:
            QMessageBox.warning(self, "ADD PRODUCT", str(exc))
            return
        self._refresh()

    def _delete_products(self):
        names = sorted(self.selected_names)
        if not names:
            return
        answer = QMessageBox.warning(
            self, "DELETE PRODUCTS",
            "Delete the selected product(s) and their registered STL files?\n\n"
            + "\n".join(names),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.catalog.delete(names)
        except Exception as exc:
            QMessageBox.critical(self, "DELETE PRODUCTS", str(exc))
            return
        self._refresh()
