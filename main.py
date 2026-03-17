#!/usr/bin/env python3
"""
Static Object Annotator — entry point.

Usage:
    python main.py

Requirements:
    pip install PySide6 numpy pycocotools
    # For SAM3 auto-segmentation (optional but recommended):
    # git clone https://github.com/facebookresearch/sam3 && cd sam3 && pip install -e .
    # pip install torch==2.7.0 torchvision --index-url https://download.pytorch.org/whl/cu126
    # hf auth login  (then request access at https://huggingface.co/facebook/sam3)
"""

import sys
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from annotator.ui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Static Object Annotator")
    app.setStyle("Fusion")   # Cross-platform consistent base

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
