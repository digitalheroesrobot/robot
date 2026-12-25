"""Long result reports remain scrollable and have accessible close/undo choices."""
import os
import sys
from pathlib import Path
import unittest
import ast

ROOT=Path(__file__).resolve().parents[1]/"openarmx-painting-robot"
sys.path.insert(0,str(ROOT))


class ResultsDialogTests(unittest.TestCase):
    def test_fixed_x_result_uses_dedicated_dialog(self):
        tree=ast.parse((ROOT/"app/main_window.py").read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)
               and isinstance(n.func,ast.Name) and n.func.id=="FixedXResultsDialog"]
        self.assertEqual(len(calls),1)

    def test_large_report_does_not_enlarge_dialog(self):
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        try:
            from PySide6.QtWidgets import QApplication, QPlainTextEdit, QPushButton
            from ui.fixed_x_results_dialog import FixedXResultsDialog
        except ImportError:
            self.skipTest("PySide6 unavailable")
        app=QApplication.instance() or QApplication([])
        dialog=FixedXResultsDialog(["Summary"]*6,["Long result "*50]*1000)
        dialog.show()
        app.processEvents()
        report=dialog.findChild(QPlainTextEdit,"fixedXResultsReport")
        self.assertTrue(report.isReadOnly())
        self.assertGreater(report.verticalScrollBar().maximum(),0)
        self.assertLessEqual(dialog.height(),dialog.screen().availableGeometry().height())
        close=next(b for b in dialog.findChildren(QPushButton) if b.text()=="Close")
        self.assertTrue(close.isVisible())
        close.click()
        self.assertEqual(dialog.result(),1)
        dialog.show()
        restore=next(b for b in dialog.findChildren(QPushButton) if b.text()=="Restore original route")
        restore.click()
        self.assertEqual(dialog.result(),FixedXResultsDialog.RESTORE)
