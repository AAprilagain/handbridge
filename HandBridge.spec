# Build with: uv run python scripts/build_windows.py
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

root = Path(SPECPATH)
analysis = Analysis(
    [str(root / "main.py")], pathex=[str(root)],
    binaries=collect_dynamic_libs("mediapipe"),
    datas=collect_data_files("mediapipe") + [
        (str(root / "handbridge" / "style.qss"), "handbridge"),
        (str(root / "handbridge" / "assets"), "handbridge/assets"),
    ],
    hiddenimports=["mediapipe.tasks.python.vision.hand_landmarker"],
    excludes=["tkinter", "IPython", "notebook", "pytest", "PySide6.QtQml",
              "PySide6.QtQuick", "PySide6.QtWebEngineCore", "jax", "jaxlib"],
    noarchive=False,
)
pyz = PYZ(analysis.pure)
# Qt uses the Windows ICU API; a Conda ICU with the same DLL name may be
# discovered on PATH but exports incompatible, version-suffixed symbols.
analysis.binaries = [item for item in analysis.binaries if item[0].lower() != "icuuc.dll"]
exe = EXE(pyz, analysis.scripts, [], exclude_binaries=True, name="HandBridge",
          debug=False, strip=False, upx=False, console=False)
collection = COLLECT(exe, analysis.binaries, analysis.datas,
                     strip=False, upx=False, name="HandBridge")
