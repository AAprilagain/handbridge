"""Optional audio confirmation for gesture events.

Clicking with a hand needs an acknowledgement that does not require looking at
the screen: without one, users repeat a pinch "just in case" and turn a single
click into a stray double click. A short tone is the cheapest reliable answer.

Playback never blocks the recognition or UI thread, and a burst of events plays
at most one tone at a time so a stream of clicks cannot pile up beeps.
"""

from __future__ import annotations

import sys
import threading

# name -> ((frequency Hz, duration ms), ...)
TONES = {
    "click": ((1180, 26),),
    "double_click": ((1180, 22), (1520, 22)),
    "error": ((330, 90),),
}


class AudioFeedback:
    def __init__(self, enabled: bool = True, runner=None):
        self.enabled = bool(enabled)
        self._runner = runner
        self._lock = threading.Lock()
        self._busy = False

    def play(self, name: str) -> bool:
        """Start a tone; returns False when muted, unknown, or already playing."""
        if not self.enabled:
            return False
        tones = TONES.get(name)
        if not tones:
            return False
        if self._runner is None and sys.platform != "win32":
            return False
        with self._lock:
            if self._busy:
                return False
            self._busy = True
        threading.Thread(target=self._play, args=(tones,), daemon=True).start()
        return True

    def _play(self, tones) -> None:
        try:
            for frequency, duration in tones:
                self._tone(frequency, duration)
        except Exception:
            # Audio is a nicety: never let a missing sound device break input.
            pass
        finally:
            with self._lock:
                self._busy = False

    def _tone(self, frequency: int, duration: int) -> None:
        if self._runner is not None:
            self._runner(frequency, duration)
            return
        import winsound

        winsound.Beep(frequency, duration)
