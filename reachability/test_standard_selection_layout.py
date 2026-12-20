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


    def test_mouse_click_and_drag_discrimination(self):
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        try:
            from PySide6.QtCore import QEvent,QPointF,Qt
            from PySide6.QtGui import QMouseEvent
            from PySide6.QtWidgets import QApplication,QWidget
        except ImportError:
            self.skipTest("PySide6 not installed")
        from ui.standard_surface_picker import SurfaceClickObserver,framebuffer_position
        app=QApplication.instance() or QApplication([])
        widget=QWidget(); widget.resize(200,100); widget.show()
        app.processEvents()
        hits=[]
        observer=SurfaceClickObserver(widget,hits.append)
        def send(kind,x,y,button,buttons):
            pos=QPointF(x,y)
            event=QMouseEvent(kind,pos,pos,pos,button,buttons,Qt.NoModifier)
            QApplication.sendEvent(widget,event)
        def press(x,y,button=Qt.LeftButton):
            send(QEvent.MouseButtonPress,x,y,button,button)
        def move(x,y):
            send(QEvent.MouseMove,x,y,Qt.NoButton,Qt.LeftButton)
        def release(x,y,button=Qt.LeftButton):
            send(QEvent.MouseButtonRelease,x,y,button,Qt.NoButton)
            app.processEvents()
        try:
            press(30,20); release(31,20)
            self.assertEqual(hits,[(31.,20.)])
            press(30,20); move(90,60); move(30,20); release(30,20)
            self.assertEqual(len(hits),1,"returning to the origin after a drag is not a click")
            press(30,20); release(40,20)
            press(30,20,Qt.RightButton); release(30,20,Qt.RightButton)
            release(30,20)
            self.assertEqual(len(hits),1)
            send(QEvent.MouseButtonDblClick,30,20,Qt.LeftButton,Qt.LeftButton)
            release(30,20)
            self.assertEqual(len(hits),2,"rapid second click must also be recognized")
            self.assertEqual(framebuffer_position((31,20),(200,100),(400,200)),(62,159))
            self.assertEqual(framebuffer_position((0,0),(200,100),(400,200)),(0,199))
            self.assertEqual(framebuffer_position((199.9,99.9),(200,100),(400,200)),(399,0))
            self.assertIsNone(framebuffer_position((200,0),(200,100),(400,200)))
            press(30,20)
            send(QEvent.MouseButtonRelease,30,20,Qt.LeftButton,Qt.NoButton)
            observer.close(); app.processEvents()
            self.assertEqual(len(hits),2,"closing cancels deferred picking")
        finally:
            observer.close(); widget.close()

    def test_picked_row_is_revealed_selected_and_scrolled(self):
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        try:
            from PySide6.QtCore import Qt
            from PySide6.QtWidgets import QApplication,QListWidget,QListWidgetItem
        except ImportError:
            self.skipTest("PySide6 not installed")
        from ui.standard_selection_layout import focus_surface_row
        app=QApplication.instance() or QApplication([])
        view=QListWidget(); view.resize(280,200)
        for i in range(131):
            item=QListWidgetItem(f"Surface {i:03d}")
            item.setCheckState(Qt.Unchecked); view.addItem(item)
        view.show(); app.processEvents()
        try:
            target=view.item(120)
            target.setHidden(True)
            focus_surface_row(view,target)
            app.processEvents()
            self.assertIs(view.currentItem(),target)
            self.assertTrue(target.isSelected())
            self.assertFalse(target.isHidden())
            self.assertEqual(target.checkState(),Qt.Unchecked)
            self.assertTrue(view.viewport().rect().intersects(view.visualItemRect(target)))
            target.setCheckState(Qt.Checked)
            view.sortItems(Qt.DescendingOrder)
            focus_surface_row(view,target)
            app.processEvents()
            self.assertEqual(target.checkState(),Qt.Checked)
            self.assertEqual(view.selectedItems(),[target])
            self.assertTrue(view.viewport().rect().intersects(view.visualItemRect(target)))
        finally:
            view.close()


    def test_viewer_first_click_highlights_second_checks(self):
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        try:
            from PySide6.QtCore import Qt
            from PySide6.QtWidgets import QApplication,QListWidget,QListWidgetItem
        except ImportError:
            self.skipTest("PySide6 not installed")
        from ui.standard_selection_layout import apply_surface_click
        app=QApplication.instance() or QApplication([])
        view=QListWidget()
        items=[QListWidgetItem(f"Surface {i}") for i in range(3)]
        for item in items:
            item.setCheckState(Qt.Unchecked); view.addItem(item)
        a,b,c=items
        try:
            # The list may already have a current item before the first pick.
            view.setCurrentItem(a)
            last=apply_surface_click(view,a,[a,b],None)
            self.assertIs(view.currentItem(),a)
            self.assertTrue(a.isSelected())
            self.assertEqual([i.checkState() for i in items],[Qt.Unchecked]*3)
            last=apply_surface_click(view,a,[a,b],last)
            self.assertEqual([i.checkState() for i in items],[Qt.Checked,Qt.Checked,Qt.Unchecked])
            last=apply_surface_click(view,a,[a,b],last)
            self.assertEqual([i.checkState() for i in items],[Qt.Unchecked]*3)
            last=apply_surface_click(view,c,[c],last)
            self.assertIs(view.currentItem(),c)
            self.assertEqual(c.checkState(),Qt.Unchecked)
            last=apply_surface_click(view,c,[c],last)
            self.assertEqual(c.checkState(),Qt.Checked)
            last=apply_surface_click(view,a,[a],last)
            self.assertEqual(a.checkState(),Qt.Unchecked)
            last=apply_surface_click(view,c,[c],last)
            self.assertEqual(c.checkState(),Qt.Checked,"highlighting never clears an existing check")
            view.setCurrentItem(b)
            last=apply_surface_click(view,c,[c],last)
            self.assertEqual(c.checkState(),Qt.Checked,"a different current row resets the two-click action")
        finally:
            view.close()


if __name__=="__main__":
    unittest.main()
