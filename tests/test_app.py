"""Verify Qt destruction order in an isolated application process."""

import os
import subprocess
import sys

import pytest


def test_entry_point_destroys_window_before_python_shutdown(tmp_path):
    code = """
from shiboken6 import isValid
from handbridge import ui
from handbridge.app import main

created = []
OriginalWindow = ui.MainWindow
class ProbeWindow(OriginalWindow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        created.append(self)

ui.MainWindow = ProbeWindow
assert main(['--smoke', '--exit-after', '.8']) == 0
assert len(created) == 1
assert not isValid(created[0]), 'Qt window must be destroyed before Python exits'
"""
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", HANDBRIDGE_ARTIFACTS=str(tmp_path))
    subprocess.run([sys.executable, "-c", code], env=env, check=True,
                   capture_output=True, text=True, timeout=15)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows console handler")
@pytest.mark.parametrize("encoding, expected", [
    ("cp1252", "HandBridge started"),
    ("utf-8", "HandBridge 已启动"),
])
def test_console_close_during_replay_disarms_and_exits_without_saving_draft(tmp_path, encoding, expected):
    code = """
import threading
from handbridge import console, ui
from handbridge.app import main

states = []
class DirtyWindow(ui.MainWindow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.draft.profiles["default"]["click"] = "right_click"
        self._mark_dirty()
        assert self._dirty

class Probe(console.ConsoleSession):
    def __init__(self, runtime):
        super().__init__(runtime)
        runtime.status_changed.connect(self.changed)

    def changed(self, state):
        states.append(state)
        if state == "preview":
            threading.Thread(target=self._handle, args=(2,), daemon=True).start()

ui.MainWindow = DirtyWindow
console.ConsoleSession = Probe
assert main(['--smoke', '--console-launch', '--demo']) == 0
assert states[-2:] == ['stopping', 'stopped'], states
"""
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", HANDBRIDGE_ARTIFACTS=str(tmp_path))
    env["PYTHONIOENCODING"] = encoding
    result = subprocess.run([sys.executable, "-c", code], env=env, check=True,
                            capture_output=True, timeout=15)
    assert expected.encode(encoding) in result.stdout
    assert not (tmp_path / "smoke-settings.json").exists()
