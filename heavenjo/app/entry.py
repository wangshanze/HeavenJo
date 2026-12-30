"""Desktop application entry point for HeavenJo (launch via `heavenjo` or `python -m heavenjo.app.entry`)."""

from __future__ import annotations

import argparse
import sys

from PySide6.QtWidgets import QApplication

from .main_window import HeavenJoMainWindow


def main() -> None:
    parser = argparse.ArgumentParser(description="HeavenJo Desktop Studio")
    parser.add_argument("--airframe", default="x500", choices=["x500", "iris"])
    parser.add_argument("--scene", default="slalom_tilted_gap")
    parser.add_argument("--lang", default="dual", choices=["dual", "zh", "en"])
    args, qt_args = parser.parse_known_args()

    app = QApplication([sys.argv[0]] + qt_args)
    app.setApplicationName("HeavenJo")
    win = HeavenJoMainWindow(airframe=args.airframe, scene=args.scene, lang=args.lang)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
