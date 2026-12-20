"""Qt-only layout regression; no VTK/OpenGL window required."""
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openarmx-painting-robot"))


class StandardSelectionLayoutTests(unittest.TestCase):
    def test_checklist_has_space_with_large_parent_styles(self):
        # On a headless CI host, allow the real Qt layout engine to run without
        # creating an X11/OpenGL window.
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        try:
            from PySide6.QtCore import Qt
            from PySide6.QtWidgets import QApplication,QDialog,QWidget,QListWidgetItem,QPushButton
        except ImportError:
            self.skipTest("PySide6 not installed")
        from ui.standard_selection_layout import build_surface_selection_layout
        app=QApplication.instance() or QApplication([])
        old_style=app.styleSheet()
        dialog=QDialog()
        try:
            app.setStyleSheet("QWidget { font-size: 26px; } QPushButton { min-height: 48px; padding: 12px; } QListWidget::item { min-height: 44px; }")
            layout=build_surface_selection_layout(dialog,QWidget(),
                {"contour":"Contour","circular":"Circular","auto":"Automatic"})
            self.assertEqual(layout.default_method.currentData(),"auto")
            self.assertIsNone(layout.patch_method.currentData())
            layout.patch_method.setCurrentIndex(layout.patch_method.findData("circular"))
            self.assertEqual(layout.patch_method.currentData(),"circular")
            self.assertEqual(layout.default_method.currentData(),"auto")
            for i in range(131):
                item=QListWidgetItem(f"Surface {i} · Circular · In view")
                item.setFlags(item.flags()|Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Unchecked)
                layout.surface_list.addItem(item)
            layout.view_summary.setText("31 of 131 approved surfaces in view · 18 selected outside view")
            layout.summary.setText("18 surfaces selected")
            layout.world_label.setText("World X = 0.590 m · ROBOT1")
            for name in ("Match main viewer","View from selected robot"):
                layout.view_row.addWidget(QPushButton(name))
            for width,height in ((800,600),(1050,650),(1280,800)):
                with self.subTest(size=(width,height)):
                    dialog.resize(width,height)
                    dialog.show()
                    app.processEvents()
                    view=layout.surface_list
                    self.assertGreaterEqual(view.viewport().height()//view.sizeHintForRow(0),6)
                    self.assertFalse(view.horizontalScrollBar().isVisible())
                    self.assertTrue(view.verticalScrollBar().isVisible())
                    self.assertTrue(layout.default_method.isVisible())
                    self.assertTrue(layout.patch_method.isVisible())
                    self.assertTrue(layout.buttons.isVisible())
            layout.surface_list.scrollToBottom()
            app.processEvents()
            self.assertEqual(layout.surface_list.verticalScrollBar().value(),
                             layout.surface_list.verticalScrollBar().maximum())
        finally:
            dialog.close()
            app.setStyleSheet(old_style)


if __name__=="__main__":
    unittest.main()
