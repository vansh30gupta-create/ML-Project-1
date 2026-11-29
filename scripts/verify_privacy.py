"""Privacy & offline verification script (Objective O4).

Verifies:
  1. Zero network calls in silentspeak/ runtime modules.
  2. Zero video/image saving calls (cv2.VideoWriter / cv2.imwrite) in runtime modules.
  3. Default config keeps SQLite logging disabled.
"""

import ast
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silentspeak.config import load_config  # noqa: E402

FORBIDDEN_IMPORTS = {"requests", "urllib", "http", "httpx", "aiohttp", "socket"}
FORBIDDEN_CV_ATTRS = {"VideoWriter", "imwrite"}


def verify_privacy() -> bool:
    pkg_dir = PROJECT_ROOT / "silentspeak"
    issues = []

    for py_file in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in FORBIDDEN_IMPORTS:
                        issues.append(f"{py_file.name}: forbidden network import '{alias.name}'")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in FORBIDDEN_IMPORTS:
                    issues.append(f"{py_file.name}: forbidden network import '{node.module}'")
            elif isinstance(node, ast.Attribute):
                if node.attr in FORBIDDEN_CV_ATTRS:
                    issues.append(f"{py_file.name}: forbidden video/image write '{node.attr}'")

    cfg = load_config()
    if cfg.app.enable_logging:
        issues.append("config.yaml: app.enable_logging should be false by default")

    if issues:
        for item in issues:
            print(f"[FAIL] {item}")
        return False

    print(
        "[PASS] Privacy & offline check passed: "
        "0 network imports, 0 video/image storage calls, logging off by default."
    )
    return True


if __name__ == "__main__":
    sys.exit(0 if verify_privacy() else 1)
