"""Comprehensive UI & connection tests covering Live, Sign Directory, Settings, and Admin pages."""

import json
import os
import shutil
import time
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QMessageBox

import silentspeak.ui_settings as ui_settings_mod
from silentspeak.admin_auth import verify_admin_pin
from silentspeak.config import load_config
from silentspeak.features import RAW_FEATURE_DIM, SEQ_LEN
from silentspeak.settings_page import SettingsDialog
from silentspeak.sign_directory import SignDetailDialog
from silentspeak.ui import SilentSpeakWindow


@pytest.fixture(scope="module")
def qapp():
