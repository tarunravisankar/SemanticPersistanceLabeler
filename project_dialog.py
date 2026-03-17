"""
ProjectDialog: dialog for opening / configuring an annotation session.
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QListWidget, QListWidgetItem, QFileDialog, QGroupBox, QDialogButtonBox,
    QCheckBox, QSizePolicy, QComboBox
)
from PySide6.QtCore import Qt

from annotator.core.dataset import DatasetLoader


class ProjectDialog(QDialog):
    """
    Dialog that lets the user pick:
    - Root directory
    - Location tag
    - Which sequences to include
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Open Annotation Project")
        self.setMinimumWidth(520)
        self.setModal(True)

        self.root_dir: Optional[Path] = None
        self.location_tag: Optional[str] = None
        self.sequence_ids: Optional[list[str]] = None  # None = all

        self._loader: Optional[DatasetLoader] = None

        layout = QVBoxLayout(self)

        # Root directory
        dir_group = QGroupBox("Dataset Root Directory")
        dir_layout = QHBoxLayout(dir_group)
        self._dir_edit = QLineEdit()
        self._dir_edit.setPlaceholderText("/path/to/project/root")
        self._dir_edit.textChanged.connect(self._on_dir_changed)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._on_browse)
        dir_layout.addWidget(self._dir_edit)
        dir_layout.addWidget(browse_btn)
        layout.addWidget(dir_group)

        # Location tag
        loc_group = QGroupBox("Location Tag")
        loc_layout = QHBoxLayout(loc_group)
        self._loc_combo = QComboBox()
        self._loc_combo.setEditable(True)
        self._loc_combo.currentTextChanged.connect(self._on_location_changed)
        loc_layout.addWidget(self._loc_combo)
        layout.addWidget(loc_group)

        # Sequences
        seq_group = QGroupBox("Sequences (select to include, or leave all checked)")
        seq_layout = QVBoxLayout(seq_group)
        self._seq_list = QListWidget()
        self._seq_list.setSelectionMode(QListWidget.MultiSelection)
        self._seq_list.setMaximumHeight(180)
        seq_layout.addWidget(self._seq_list)

        sel_row = QHBoxLayout()
        btn_all = QPushButton("Select All")
        btn_all.clicked.connect(self._seq_list.selectAll)
        btn_none = QPushButton("Select None")
        btn_none.clicked.connect(self._seq_list.clearSelection)
        sel_row.addWidget(btn_all)
        sel_row.addWidget(btn_none)
        sel_row.addStretch()
        seq_layout.addLayout(sel_row)
        layout.addWidget(seq_group)

        # Status
        self._status = QLabel("")
        self._status.setStyleSheet("color: #ff8888; font-size: 10px;")
        layout.addWidget(self._status)

        # Buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Open Project")
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._apply_style()

    def _apply_style(self):
        self.setStyleSheet("""
            QDialog { background: #0f0f18; color: #d0d0e0; }
            QGroupBox {
                border: 1px solid #2a2a40; border-radius: 4px;
                margin-top: 8px; padding: 8px;
                color: #8888cc; font-size: 10px; font-weight: bold;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; }
            QLineEdit, QComboBox {
                background: #13131f; border: 1px solid #2a2a40;
                border-radius: 3px; padding: 4px; color: #d0d0e0;
            }
            QListWidget {
                background: #13131a; border: 1px solid #2a2a3a; color: #c0c0d8;
            }
            QListWidget::item:selected { background: #1e2d4a; }
            QPushButton {
                background: #1a1a2a; border: 1px solid #333355;
                border-radius: 3px; padding: 4px 10px; color: #c0c0d8;
            }
            QPushButton:hover { background: #252538; }
        """)

    def _on_browse(self):
        path = QFileDialog.getExistingDirectory(self, "Select Dataset Root")
        if path:
            self._dir_edit.setText(path)

    def _on_dir_changed(self, text: str):
        p = Path(text)
        self._loc_combo.clear()
        self._seq_list.clear()
        if p.exists():
            self._loader = DatasetLoader(p)
            tags = self._loader.list_location_tags()
            self._loc_combo.addItems(tags)
            if tags:
                self._on_location_changed(tags[0])

    def _on_location_changed(self, tag: str):
        self._seq_list.clear()
        if not self._loader or not tag:
            return
        seqs = self._loader.list_sequences(tag)
        for s in seqs:
            item = QListWidgetItem(s)
            item.setSelected(True)
            self._seq_list.addItem(item)

    def _on_accept(self):
        text = self._dir_edit.text().strip()
        if not text:
            self._status.setText("Please select a root directory.")
            return
        p = Path(text)
        if not p.exists():
            self._status.setText("Root directory does not exist.")
            return
        tag = self._loc_combo.currentText().strip()
        if not tag:
            self._status.setText("Please enter or select a location tag.")
            return

        selected = [
            self._seq_list.item(i).text()
            for i in range(self._seq_list.count())
            if self._seq_list.item(i).isSelected()
        ]
        self.root_dir = p
        self.location_tag = tag
        self.sequence_ids = selected if selected else None
        self.accept()
