"""Offline salted-hash Admin PIN authentication and change-PIN dialog."""

import hashlib
import hmac
import json
import os
from pathlib import Path
from typing import Optional, Tuple
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


def get_admin_auth_path() -> Path:
    """Return local salted Admin PIN hash file path inside %APPDATA%/SilentSpeak."""
    base = Path(os.environ.get("APPDATA", str(Path.home())))
    return base / "SilentSpeak" / "admin_auth.json"


def _pbkdf2_hash(pin: str, salt_hex: str) -> str:
    salt = bytes.fromhex(salt_hex)
    dk = hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), salt, 120_000)
    return dk.hex()


def ensure_admin_auth_initialized(
    initial_pin: str,
    auth_path: Optional[Path] = None,
) -> Path:
    """Create salted hash record from config seed on first run without storing plaintext."""
    path = auth_path or get_admin_auth_path()
    if path.exists():
        return path
    salt_hex = os.urandom(16).hex()
    payload = {
        "salt": salt_hex,
        "pin_hash": _pbkdf2_hash(initial_pin, salt_hex),
        "must_change_default": True,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def verify_admin_pin(
    entered_pin: str,
    initial_pin: str,
    auth_path: Optional[Path] = None,
) -> Tuple[bool, bool]:
    """Verify entered PIN against stored salted hash. Returns (is_valid, must_change_default)."""
    path = ensure_admin_auth_initialized(initial_pin, auth_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        salt_hex = str(data.get("salt", ""))
        expected_hash = str(data.get("pin_hash", ""))
        must_change = bool(data.get("must_change_default", False))
        if not salt_hex or not expected_hash:
            return False, False
        candidate_hash = _pbkdf2_hash(entered_pin, salt_hex)
        return hmac.compare_digest(candidate_hash, expected_hash), must_change
    except Exception:
        return False, False


def update_admin_pin(new_pin: str, auth_path: Optional[Path] = None) -> Path:
    """Hash and store a new Admin PIN with a fresh random salt."""
    path = auth_path or get_admin_auth_path()
    salt_hex = os.urandom(16).hex()
    payload = {
        "salt": salt_hex,
        "pin_hash": _pbkdf2_hash(new_pin, salt_hex),
        "must_change_default": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


class ChangePinDialog(QDialog):
    """Modal dialog for changing the Admin PIN (used on first unlock or from Admin)."""

    def __init__(
        self,
        first_run: bool = False,
        require_current: bool = False,
        initial_pin: str = "",
        auth_path: Optional[Path] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._require_current = require_current
        self._initial_pin = initial_pin
        self._auth_path = auth_path
        self.setWindowTitle("Change Admin PIN")
        self.setModal(True)
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        title = QLabel(
            "Set a New Admin PIN" if first_run else "Change Admin PIN"
        )
        title.setObjectName("SectionTitle")
        layout.addWidget(title)

        msg = (
            "For security, please replace the default PIN with your own private PIN "
            "(at least 4 characters)."
            if first_run
            else "Enter a new Admin PIN (at least 4 characters). It is stored as a salted hash."
        )
        sub = QLabel(msg)
        sub.setObjectName("SecondaryText")
        sub.setWordWrap(True)
        layout.addWidget(sub)

        self.current_edit: Optional[QLineEdit] = None
        if require_current:
            cur_lbl = QLabel("Current PIN")
            cur_lbl.setObjectName("SecondaryText")
            self.current_edit = QLineEdit()
            self.current_edit.setEchoMode(QLineEdit.EchoMode.Password)
            self.current_edit.setPlaceholderText("Enter current PIN")
            layout.addWidget(cur_lbl)
            layout.addWidget(self.current_edit)

        new_lbl = QLabel("New PIN")
        new_lbl.setObjectName("SecondaryText")
        self.new_edit = QLineEdit()
        self.new_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.new_edit.setPlaceholderText("Minimum 4 characters")
        layout.addWidget(new_lbl)
        layout.addWidget(self.new_edit)

        conf_lbl = QLabel("Confirm New PIN")
        conf_lbl.setObjectName("SecondaryText")
        self.confirm_edit = QLineEdit()
        self.confirm_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.confirm_edit.setPlaceholderText("Re-enter new PIN")
        layout.addWidget(conf_lbl)
        layout.addWidget(self.confirm_edit)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        later_btn = QPushButton("Later" if first_run else "Cancel")
        later_btn.setMinimumHeight(44)
        later_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        later_btn.clicked.connect(self.reject)

        save_btn = QPushButton("Save New PIN")
        save_btn.setObjectName("PrimaryBtn")
        save_btn.setMinimumHeight(44)
        save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        save_btn.clicked.connect(self._on_save)

        btn_row.addStretch(1)
        btn_row.addWidget(later_btn)
        btn_row.addWidget(save_btn)
        layout.addLayout(btn_row)

    def _on_save(self) -> None:
        if self._require_current and self.current_edit is not None:
            ok, _ = verify_admin_pin(
                self.current_edit.text(),
                self._initial_pin,
                self._auth_path,
            )
            if not ok:
                QMessageBox.warning(self, "Incorrect PIN", "Current PIN is incorrect.")
                return

        new_pin = self.new_edit.text().strip()
        confirm_pin = self.confirm_edit.text().strip()
        if len(new_pin) < 4:
            QMessageBox.warning(
                self,
                "PIN Too Short",
                "Please enter at least 4 characters for the Admin PIN.",
            )
            return
        if new_pin != confirm_pin:
            QMessageBox.warning(
                self,
                "PIN Mismatch",
                "New PIN and confirmation do not match.",
            )
            return

        update_admin_pin(new_pin, self._auth_path)
        self.accept()
