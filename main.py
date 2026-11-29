"""Entry point for SilentSpeak desktop application."""

import logging
import sys
import traceback
from PyQt6.QtWidgets import QApplication

from silentspeak.config import load_config
from silentspeak.ui import SilentSpeakWindow

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def _excepthook(exc_type, exc_value, exc_tb) -> None:
    traceback.print_exception(exc_type, exc_value, exc_tb, file=sys.stderr)


def main() -> int:
    sys.excepthook = _excepthook
    cfg = load_config()
    cfg.ensure_dirs()
    app = QApplication(sys.argv)
    window = SilentSpeakWindow(cfg)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
