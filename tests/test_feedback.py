"""Audio feedback must stay optional, non-blocking and non-repeating."""

import threading

from handbridge.feedback import AudioFeedback


def test_disabled_feedback_is_silent():
    calls = []
    assert not AudioFeedback(enabled=False, runner=calls.append).play("click")
    assert calls == []


def test_unknown_event_has_no_tone():
    assert not AudioFeedback(runner=lambda *_: None).play("move")


def test_tone_is_played_off_the_calling_thread():
    played = threading.Event()
    threads = []

    def runner(frequency, duration):
        threads.append(threading.current_thread().name)
        played.set()

    assert AudioFeedback(runner=runner).play("click")
    assert played.wait(2)
    assert threads and threads[0] != threading.current_thread().name


def test_burst_of_clicks_plays_at_most_one_tone():
    gate = threading.Event()
    calls = []
    feedback = AudioFeedback()

    def runner(frequency, duration):
        calls.append(frequency)
        gate.wait(2)

    feedback._runner = runner
    assert feedback.play("click")
    assert not feedback.play("click")
    gate.set()
    assert calls
