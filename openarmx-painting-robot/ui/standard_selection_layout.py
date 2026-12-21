"""Compact split-pane layout for the standard surface picker (Qt only)."""
from types import SimpleNamespace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QDialogButtonBox, QHBoxLayout, QLabel, QListWidget, QSpinBox,
    QPushButton, QCheckBox, QComboBox, QSizePolicy, QSplitter, QVBoxLayout, QWidget,
)


def focus_surface_row(surface_list, item):
    """Reveal and select the exact picked row without changing its checkbox."""
    blocked=surface_list.blockSignals(True)
    try:
        item.setHidden(False)
        surface_list.clearSelection()
        surface_list.setCurrentItem(item)
        item.setSelected(True)
        surface_list.scrollToItem(item,QAbstractItemView.PositionAtCenter)
    finally:
        surface_list.blockSignals(blocked)


def apply_surface_click(surface_list, item, group_items, previous_item):
    """First viewer click identifies a surface; repeated clicks toggle its check."""
    repeated=(previous_item is item and surface_list.currentItem() is item)
    blocked=surface_list.blockSignals(True)
    try:
        if repeated:
            state=Qt.Unchecked if item.checkState()==Qt.Checked else Qt.Checked
            for member in group_items:
                member.setCheckState(state)
        focus_surface_row(surface_list,item)
    finally:
        surface_list.blockSignals(blocked)
    return item


class SurfaceGroupSpinBox(QSpinBox):
    """Return commits a typed value without activating the dialog's default button."""
    def keyPressEvent(self,event):
        if event.key() in (Qt.Key_Return,Qt.Key_Enter):
            self.interpretText()
            event.accept()
            return
        super().keyPressEvent(event)


def build_surface_selection_layout(dialog, plot, methods):
    """Keep the checklist tall regardless of the number of settings controls."""
    dialog.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
    dialog.setSizeGripEnabled(True)
    # Use a compact, local type scale rather than inheriting the main
    # industrial touch-screen application's oversized button/label styles.
    dialog.setStyleSheet("""
        QLabel, QCheckBox, QPushButton, QComboBox, QListWidget { font-size: 13px; }
        QPushButton, QComboBox { padding: 4px 7px; min-height: 24px; }
        QCheckBox { spacing: 5px; padding: 2px; }
        QListWidget::item { padding: 3px 5px; min-height: 22px; }
        QListWidget::item:selected { background-color: #35596b; border-left: 3px solid #ffbf55; }
        QWidget#SurfaceGroupPanel { background-color: #243746; border: 1px solid #ffbf55; border-radius: 5px; }
        QLabel#SurfaceGroupTitle { color: #ffcf70; font-weight: 800; font-size: 14px; }
        QLabel#SurfaceGroupHint { color: #d5dfe8; font-size: 12px; }
        QSpinBox#SurfaceGroupId { background: #16232e; color: #ffdf9b; border: 2px solid #ffbf55; border-radius: 4px; padding: 4px; font-size: 17px; font-weight: 700; }
        QSpinBox#SurfaceGroupId:focus { border: 2px solid #00e5ff; }
        QSpinBox#SurfaceGroupId:disabled { color: #9aa9b7; border: 1px solid #687a89; background: #26313b; }
    """)
    screen=dialog.screen() or QApplication.primaryScreen()
    size=screen.availableGeometry().size() if screen is not None else None
    width=min(1320,max(640,size.width()-40)) if size is not None else 1200
    height=min(900,max(420,size.height()-60)) if size is not None else 760
    dialog.resize(width,height)
    root=QVBoxLayout(dialog)
    root.setContentsMargins(10,10,10,10); root.setSpacing(6)
    note=QLabel("Click a surface to highlight its name. Click it again to check or uncheck it. Drag to orbit.")
    note.setWordWrap(True)
    root.addWidget(note)
    splitter=QSplitter(Qt.Horizontal); splitter.setChildrenCollapsible(False); splitter.setHandleWidth(8)
    root.addWidget(splitter,1)

    left=QWidget(); left.setMinimumWidth(280)
    sidebar=QVBoxLayout(left); sidebar.setContentsMargins(0,0,0,0); sidebar.setSpacing(5)
    view_summary=QLabel("Detecting surfaces in view…"); view_summary.setWordWrap(True)
    sidebar.addWidget(view_summary)
    show_all=QCheckBox("Show surfaces outside view")
    show_all.setToolTip("Show all approved surfaces, including those hidden from the current camera.")
    sidebar.addWidget(show_all)
    group_panel=QWidget()
    group_panel.setObjectName("SurfaceGroupPanel")
    group_layout=QVBoxLayout(group_panel); group_layout.setContentsMargins(8,6,8,6); group_layout.setSpacing(4)
    group_row=QHBoxLayout()
    group_title=QLabel("GROUP ID"); group_title.setObjectName("SurfaceGroupTitle")
    group_row.addWidget(group_title,1)
    group_id=SurfaceGroupSpinBox(); group_id.setObjectName("SurfaceGroupId")
    group_id.setRange(0,2147483647); group_id.setSpecialValueText("—")
    group_id.setValue(0); group_id.setEnabled(False); group_id.setMinimumWidth(90)
    group_id.setKeyboardTracking(False)
    group_id.setToolTip("Newly checked surfaces receive the next unused Group ID. Set the same ID to merge surfaces. Enter saves without closing.")
    group_row.addWidget(group_id,1)
    group_layout.addLayout(group_row)
    group_hint=QLabel("Highlight a checked surface to edit its Group ID.")
    group_hint.setObjectName("SurfaceGroupHint"); group_hint.setWordWrap(True)
    group_layout.addWidget(group_hint)
    sidebar.addWidget(group_panel)
    surface_list=QListWidget()
    surface_list.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding)
    surface_list.setMinimumHeight(180)
    surface_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    surface_list.setTextElideMode(Qt.ElideRight)
    surface_list.setUniformItemSizes(True)
    sidebar.addWidget(surface_list,1)
    summary=QLabel(); sidebar.addWidget(summary)
    actions=QHBoxLayout(); actions.setSpacing(4)
    visible_button=QPushButton("Select visible")
    select_all=QPushButton("Select all")
    select_all.setToolTip("Select every approved surface, including hidden surfaces.")
    clear=QPushButton("Clear")
    for button in (visible_button,select_all,clear):
        actions.addWidget(button)
    sidebar.addLayout(actions)
    splitter.addWidget(left)

    right=QWidget(); right.setMinimumWidth(340)
    settings=QVBoxLayout(right); settings.setContentsMargins(0,0,0,0); settings.setSpacing(5)
    plot.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding)
    settings.addWidget(plot,1)
    view_row=QHBoxLayout(); view_row.setSpacing(5)
    settings.addLayout(view_row)
    world_label=QLabel(); settings.addWidget(world_label)
    method_row=QHBoxLayout()
    default_method=QComboBox(); patch_method=QComboBox()
    patch_method.addItem("Use default",None)
    for method,title in methods.items():
        default_method.addItem(title,method)
        patch_method.addItem(title,method)
    # Automatic is the UI default; an explicit per-surface override still wins.
    default_method.setCurrentIndex(default_method.findData("auto"))
    highlighted_label=QLabel("Highlighted surface method")
    for label,combo in ((QLabel("Default spray method"),default_method),(highlighted_label,patch_method)):
        column=QVBoxLayout(); column.setSpacing(2)
        column.addWidget(label); column.addWidget(combo)
        method_row.addLayout(column,1)
    settings.addLayout(method_row)
    connected=QCheckBox("Include connected approved patches")
    settings.addWidget(connected)
    splitter.addWidget(right)
    splitter.setStretchFactor(0,1); splitter.setStretchFactor(1,2)
    splitter.setSizes([max(320,int(width*.32)),max(340,int(width*.68))])

    buttons=QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel)
    buttons.button(QDialogButtonBox.Ok).setText("Generate and screen")
    for button in buttons.buttons():
        button.setAutoDefault(False)
        button.setDefault(False)
    root.addWidget(buttons)
    return SimpleNamespace(splitter=splitter,view_summary=view_summary,show_all=show_all,
        surface_list=surface_list,summary=summary,visible_button=visible_button,
        select_all=select_all,clear=clear,default_method=default_method,patch_method=patch_method,
        highlighted_label=highlighted_label,connected=connected,view_row=view_row,world_label=world_label,buttons=buttons,group_id=group_id,group_hint=group_hint)
