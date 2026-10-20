"""Build a local directory distribution without changing the desktop environment."""

import subprocess
import sys
from pathlib import Path


def main():
    if sys.platform != "win32":
        raise SystemExit("Windows 包请在 Windows 上构建。")
    root = Path(__file__).resolve().parents[1]
    model = root / "handbridge" / "assets" / "hand_landmarker.task"
    if not model.exists():
        subprocess.run([sys.executable, str(root / "scripts" / "fetch_model.py")], check=True)
    subprocess.run(
        [sys.executable, "-m", "PyInstaller", "--noconfirm", str(root / "HandBridge.spec")],
        check=True, cwd=root,
    )
    print(root / "dist" / "HandBridge" / "HandBridge.exe")


if __name__ == "__main__":
    main()
