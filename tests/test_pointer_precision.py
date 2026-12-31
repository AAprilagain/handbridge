"""Offline regressions for pointing, contact, and release at camera rates."""

from dataclasses import replace
from math import dist

import pytest
from test_recognition import bending_hand, extended_again, hand, names

from handbridge.pinch import palm_center
from handbridge.recognition import GestureConfig, GestureRecognizer
from handbridge.recovery import PointerRebase


def play(samples, **options):
    rec = GestureRecognizer(GestureConfig(**options))
    return [rec.process(sample) for sample in samples]


def buttons(results):
    return [name for result in results for name in names(result) if name != "move"]


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("direction", [-1, 1])
def test_sweep_can_cross_open_threshold_then_click_without_steering_during_contact(fps, direction):
    gaps = [.70, .63, .54, .48, .395, .365, .42, .65]
    samples = [hand(i / fps, x=.5 + direction * .02 * i, pinch=gap)
               for i, gap in enumerate(gaps)]
    samples += [bending_hand(i / fps, gap, bend=bend, x=.5 + direction * .14)
                for i, (gap, bend) in enumerate(
                    [(.18, .018), (.15, .028), (.14, .024), (.8, 0.), (.8, 0.)], len(gaps))]
    results = play(samples, smoothing=1.)
    for i, result in enumerate(results[:len(gaps)]):
        assert names(result) == ["move"]
        assert result.cursor[0] == pytest.approx((samples[i].landmarks[8].x - .2) / .6)
    assert buttons(results) == ["click"]
    assert all(r.cursor == results[len(gaps) - 1].cursor for r in results[len(gaps):])


def spike(t):
    sample = hand(t, pinch=.8)
    points = list(sample.landmarks)
    points[8] = replace(points[8], y=points[8].y - .035)
    return replace(sample, landmarks=tuple(points))


def test_reject_one_unsupported_index_jump_only():
    samples = [hand(0, pinch=.8), hand(.032, pinch=.8), spike(.064)]
    returned = play([*samples, hand(.096, pinch=.8)])
    assert all(r.cursor == returned[0].cursor for r in returned)
    sustained = play([*samples, spike(.096)])
    assert sustained[-1].cursor[1] < sustained[0].cursor[1] - .02
    assert play(samples, smoothing=1.)[-1].cursor[1] < returned[0].cursor[1] - .04
    moving = play([*samples[:2], hand(.064, pinch=.8, y=.665)])
    assert moving[-1].cursor[1] < moving[0].cursor[1] - .02


def test_intermediate_approach_bridges_one_slow_frame_only_with_stationary_palm():
    prefix = [hand(0, pinch=.4), hand(.065, pinch=.37)]
    results = play([*prefix, bending_hand(.13, .12, .032), bending_hand(.19, .12, .032),
                    hand(.26, pinch=.6), hand(.32, pinch=.6)])
    assert buttons(results) == ["click"]
    assert results[-1].cursor == results[0].cursor
    moved = play([*prefix, hand(.13, pinch=.12, x=.55)])
    assert moved[-1].cursor[0] > results[0].cursor[0] + .07
    blank = play([prefix[0], bending_hand(.13, .12, .032)])
    assert blank[-1].cursor != results[0].cursor


def test_borderline_release_needs_real_opening_then_a_third_nearly_open_reading():
    def release(gaps):
        return play([hand(0, pinch=.7)] + [hand(i * .04, pinch=g)
                    for i, g in enumerate([.14, .13, .11, *gaps], 1)])

    results = release([.386, .367, .377])
    assert not buttons(results[:-1])
    assert buttons(results) == ["click"]
    assert not buttons(release([.378, .376, .377]))
    assert not buttons(release([.386, .368, .369, .34]))
    assert not buttons(release([.386, .27, .377, .377]))


def test_sparse_marginal_openings_do_not_count_a_hidden_reclosure():
    prefix = [hand(0, pinch=.7), hand(.04, pinch=.2), hand(.08, pinch=.21),
              hand(.12, pinch=.2), hand(.16, pinch=.33), hand(.20, pinch=.383),
              hand(.30, pinch=.385)]
    # Two marginal readings at 10 Hz. The next reading is either back
    # below threshold or a sustained opening, without a new tap.
    assert not buttons(play(prefix))
    assert not buttons(play([*prefix, hand(.36, pinch=.379), hand(.42, pinch=.35)]))
    assert buttons(play([*prefix, hand(.40, pinch=.384)])) == ["click"]
    # A strong release or a normal camera cadence needs no extra frame.
    assert buttons(play([*prefix[:-1], hand(.30, pinch=.58)])) == ["click"]
    assert buttons(play([*prefix[:-1], hand(.265, pinch=.385)])) == ["click"]
    assert buttons(play(prefix, adaptive_pointer=False)) == ["click"]


def test_partial_opening_has_only_two_confirmation_samples():
    samples = [hand(0, pinch=.7), hand(.04, pinch=.2), hand(.08, pinch=.21),
               hand(.12, pinch=.2), hand(.16, pinch=.33), hand(.20, pinch=.385),
               hand(.26, pinch=.379), hand(.35, pinch=.371), hand(.36, pinch=.378)]
    assert not buttons(play(samples))
    # A third reading still close to open can confirm the tap even with
    # an irregular camera interval. A fourth weak reading cannot rescue it.
    assert buttons(play([*samples[:-2], hand(.35, pinch=.376)])) == ["click"]
    assert not buttons(play([*samples[:-2], hand(.30, pinch=.369), hand(.33, pinch=.378)]))


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("start, expected", [(.70, ["click"]), (.90, []), (1.1, [])])
def test_slow_opening_is_timed_from_separation_not_last_open_frame(fps, start, expected):
    samples = [hand(-.05, pinch=.7)]
    for i in range(2 * fps):
        t = i / fps
        samples.append(hand(t, pinch=.12 + .4 * max(0., min(1., (t - start) / .5))))
    assert buttons(play(samples)) == expected


def test_early_partial_release_cannot_rescue_a_later_long_hold():
    gaps = [.13] * 16 + [.18, .24, .32, .34, .31] + [.14] * 14 + [.23, .32, .43, .55]
    samples = [hand(-.04, pinch=.8)] + [hand(i / 30, pinch=gap) for i, gap in enumerate(gaps)]
    assert not buttons(play(samples))


def relaxed_grip():
    return [hand(-.04, pinch=.8)] + [
        hand(i * .04, pinch=.12 if i < 5 else .33) for i in range(19)]


def test_abandoned_half_open_hold_allows_only_a_new_confirmed_press():
    prefix = relaxed_grip()
    results = play(prefix)
    assert not buttons(results)
    assert results[-1].gesture == "move"
    assert results[-1].cursor == results[0].cursor
    assert not buttons(play([*prefix, hand(.76, pinch=.75), hand(.84, pinch=.75)]))
    # A single stray contact lasts longer than the normal minimum tap at 15 Hz.
    assert not buttons(play([*prefix, hand(.78, pinch=.12), hand(.85, pinch=.7),
                             hand(.92, pinch=.7)]))
    results = play([*prefix, hand(.76, pinch=.12), hand(.8, pinch=.14),
                    hand(.84, pinch=.12), hand(.88, pinch=.75), hand(.92, pinch=.75)])
    assert results[len(prefix)].pinch_phase == "candidate"
    assert buttons(results) == ["click"]
    assert results[-1].cursor == results[0].cursor


def test_half_open_recovery_uses_shared_motion_and_limits_catch_up():
    prefix = relaxed_grip()[:6]
    moving = play([*prefix, *(hand(i * .04, pinch=.33, x=.59) for i in range(5, 18))], smoothing=1.)
    assert not buttons(moving)
    assert .03 < dist(moving[0].cursor, moving[-1].cursor) <= .060001
    assert max(dist(a.cursor, b.cursor) for a, b in zip(moving, moving[1:])) <= .020001
    finger = play([*prefix, *(extended_again(i * .04, .03, gap=.33)
                             for i in range(5, 18))], smoothing=1.)
    assert all(r.cursor == finger[0].cursor for r in finger)
    assert not buttons(finger)


@pytest.mark.parametrize("hold,expired", [(.55, False), (1.05, True)])
def test_recovery_after_a_long_grip_preserves_a_still_valid_slow_click(hold, expired):
    prefix = [hand(-.05, pinch=.8)]
    prefix.extend(hand(i / 20, pinch=.14) for i in range(round(hold * 20)))
    # About 15 Hz. The pointing pose lasts 220 ms, shorter than the
    # maximum permitted weak opening but long enough to resume an expired grip.
    prefix.extend(hand(hold + t, pinch=.33, x=.57) for t in (0., .07, .14, .22))
    samples = [*prefix, hand(hold + .24, pinch=.51, x=.57), hand(hold + .31, pinch=.62, x=.57)]
    results = play(samples, smoothing=1.)
    last = results[len(prefix) - 1]
    if expired:
        assert last.gesture == "move"
        assert .02 < dist(last.cursor, results[0].cursor) <= .025001
        assert not buttons(results)
    else:
        assert last.cursor == results[0].cursor
        assert last.gesture == "pinch"
        assert buttons(results) == ["click"]


def test_half_open_pointing_cannot_disarm_an_active_drag():
    samples = [hand(-.04, pinch=.8)]
    for i in range(40):
        x = .5 + min(.10, max(0., (i - 14) * .012))
        gap = .12 if i < 22 else .33 if i < 37 else .65
        samples.append(hand(i * .04, pinch=gap, x=x))
    result = play(samples)
    assert [name for name in buttons(result) if name != "drag"] == ["drag_start", "drag_end"]
    assert all(r.gesture == "drag" for r in result[23:38])


def test_lost_hand_during_recovery_cannot_rearm_contact():
    prefix = relaxed_grip()
    loss = replace(hand(.75), landmarks=())
    results = play([*prefix, loss, hand(.80, pinch=.12), hand(.85, pinch=.12),
                    hand(.90, pinch=.8), hand(.95, pinch=.8)])
    assert not buttons(results)


def test_opening_from_brief_fist_does_not_click_but_can_rearm_a_fresh_tap():
    prefix = [hand(0, pinch=.7), hand(.03, pinch=.1), hand(.06, pinch=.12),
              hand(.09, "fist", pinch=.1), hand(.12, pinch=.41), hand(.15, pinch=.356)]
    assert not buttons(play([*prefix, hand(.18, pinch=.8), hand(.21, pinch=.8)]))
    assert not buttons(play([*prefix, hand(.18, pinch=.12), hand(.25, pinch=.8),
                             hand(.32, pinch=.8)]))
    results = play([*prefix, hand(.18, pinch=.13), hand(.21, pinch=.14),
                    hand(.24, pinch=.16), hand(.27, pinch=.6), hand(.30, pinch=.61)])
    assert buttons(results) == ["click"]
    assert results[0].cursor == results[-1].cursor


def test_barely_open_click_reduces_small_extension_but_does_not_creep_or_block_edges():
    def stroke(gap):
        samples = [hand(0, pinch=.8), hand(.04, pinch=.1), hand(.08, pinch=.12)]
        for i in range(3, 44):
            dx = min(.018, max(0., (i - 14) * .006)) + max(0, i - 32) * .05
            samples.append(extended_again(i * .04, -.05, gap=gap, x=.5 + dx))
        result = play(samples, smoothing=1.)
        assert buttons(result) == ["click"]
        assert result[14].cursor == result[0].cursor
        # A stationary hand must stay put throughout the hold. Tiny rounding
        # differences in the generated landmark coordinates are harmless.
        assert all(dist(r.cursor, result[17].cursor) < 1e-12 for r in result[18:33])
        assert result[-1].cursor[0] == 1.
        return result[17].cursor[0] - result[14].cursor[0]

    assert 0. < stroke(.42) < stroke(.8) * .5


def test_late_turn_excludes_the_earlier_finger_extension():
    anchor = (.45, .42)
    rebase = PointerRebase(anchor, (0., 0., 1., 1.))
    for i in range(6):
        p = extended_again(i * .04, i * .01).landmarks
        assert rebase.update(p, (p[8].x, p[8].y), i * .04, .04, .16, .78) == anchor
    p = extended_again(.24, .05, x=.52).landmarks
    moved = rebase.update(p, (p[8].x, p[8].y), .24, .04, .16, .78)
    assert .01 < moved[0] - anchor[0] < .03


def test_fresh_turn_after_incoming_motion_keeps_both_steps():
    previous = palm_center(hand(-.04, x=.475).landmarks)
    anchor = (.45, .388)
    rebase = PointerRebase(anchor, (0., 0., 1., 1.), previous)
    # Finish the rightward stroke that started while the hand was closed.
    for i in range(4):
        p = extended_again(i * .04, 0., x=.50 + .01 * i).landmarks
        assert rebase.update(p, (p[8].x, p[8].y), i * .04, .04, .16, .78) == anchor
    # A new upward stroke takes only 80 ms from the last reference frame,
    # even though the first pointer appeared 200 ms ago.
    for i in (1, 2):
        t = .12 + .04 * i
        p = extended_again(t, 0., dy=-.01 * i, x=.53, y=.70 - .01 * i).landmarks
        moved = rebase.update(p, (p[8].x, p[8].y), t, .04, .16, .78)
    assert moved[1] == pytest.approx(anchor[1] - .04)
