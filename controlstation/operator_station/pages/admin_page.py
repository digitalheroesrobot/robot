"""Admin workspace with independently maintained tabs."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget, QVBoxLayout, QTabWidget

from ..widgets.admin_tab_product import AdminTabProduct


class AdminPage(QWidget):
    def __init__(self, products_dir, megapose_widget=None, parent=None):
        super().__init__(parent)
        self.setObjectName("AdminPage")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAutoFillBackground(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("AdminTabs")
        self.tabs.setDocumentMode(True)
        self.tabs.setAutoFillBackground(True)
        self.product_tab = AdminTabProduct(products_dir, megapose_widget, self.tabs)
        self.tabs.addTab(self.product_tab, "Product")
        layout.addWidget(self.tabs)
