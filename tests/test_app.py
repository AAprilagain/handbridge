"""Verify Qt destruction order in an isolated application process."""

import os
import subprocess
import sys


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
