"""Recognize timed, ordered pairs of anatomical hand poses for one profile."""

from dataclasses import replace

from .combinations import (
    CORE_ACTIONS,
    EGG_LABELS,
    EGG_PAIRS,
    MAX_GAP,
    STATIC,
    CombinationRecognizer,
    detect_effect,
)
from .models import GestureEvent, RecognitionResult
from .profiles import POSE_LABELS
from .seals import SEAL_LABELS, SealChain


def step_pose(step):
    return step["left"], step["right"]


def step_text(step):
    left, right = step_pose(step)
    return f"左{POSE_LABELS[left]} + 右{POSE_LABELS[right]}"


class CustomCombos:
    """Track ordered steps. The session owns hand validity and release detection."""

    def __init__(self, rules):
        self.rules = [r for r in rules if r["enabled"]]
        self.last_fired = {}
        self.reset()

    def reset(self):
        self.pose = None
        self.since = 0.
        # Each shared prefix can lead to several distinct next steps.
        self.pending = {}

    @staticmethod
    def _feedback(rule, index, progress):
        steps = rule["steps"]
        hint = f'{rule["name"]} · 第 {index + 1}/{len(steps)} 步\n{step_text(steps[index])}'
        return RecognitionResult([], "custom_pending", progress[rule["name"]],
                                 combo_hint=hint, custom_progress=progress)

    def process(self, now, pose):
        if not self.rules:
            return None
        if pose != self.pose:
            self.pose, self.since = pose, now
        elapsed = now - self.since

        # The deadline is for *starting* the next pose. Its own hold duration
        # can be longer than the transition time. Ignore brief in-between poses.
        candidates = []
        waiting = []
        expired = False
        for name, (rule, index, deadline) in list(self.pending.items()):
            steps = rule["steps"]
            matches = pose == step_pose(steps[index])
            if index == 0 and not matches:
                del self.pending[name]
                continue
            before, after = step_pose(steps[index - 1]), step_pose(steps[index])
            # The two hands rarely finish changing at the same time. A mix
            # of the old and new steps belongs to this rule until its deadline.
            switching = all(p in (a, b) for p, a, b in zip(pose, before, after))
            if (self.since if matches else now) > deadline + 1e-9:
                del self.pending[name]
                expired |= switching
            elif matches:
                candidates.append((rule, index))
            elif switching or elapsed < .18 or "neutral" in pose:
                waiting.append((rule, index))
            else:
                del self.pending[name]
        progress = {r["name"]: i / len(r["steps"]) for r, i in waiting}
        if not candidates and waiting:
            return self._feedback(*waiting[0], progress)
        if not self.pending:
            if expired:
                return RecognitionResult([], "custom_timeout", combo_hint="切换超时 · 请换手型后重试")
            candidates = [(r, 0) for r in self.rules if step_pose(r["steps"][0]) == pose]
        if not candidates:
            return None

        feedback = None
        for rule, index in candidates:
            name, steps = rule["name"], rule["steps"]
            hold = steps[index]["hold"]
            if elapsed + 1e-9 < hold:
                if index == 0:
                    self.pending[name] = rule, 0, float("inf")
                progress[name] = (index + elapsed / hold) / len(steps)
                feedback = feedback or (rule, index)
            elif index + 1 < len(steps):
                self.pending[name] = rule, index + 1, now + rule["timeout"]
                progress[name] = (index + 1) / len(steps)
                feedback = feedback or (rule, index + 1)
            else:
                self.pending.clear()
                if now - self.last_fired.get(name, float("-inf")) + 1e-9 < rule["cooldown"]:
                    return RecognitionResult([], "custom_cooldown", combo_hint=f"{name} · 触发间隔内")
                self.last_fired[name] = now
                event = GestureEvent("custom_combo", now, {"name": name})
                return RecognitionResult([event], "custom_combo", 1., combo_hint=name)
        return self._feedback(*feedback, progress)


RELEASE_HOLD = .08
EGG_WINDOW = 2.5


class ComboCoordinator:
    """Arbitrate primary input, built-in gestures and profile-specific shortcuts."""

    def __init__(self, config, profiles):
        self.config = config
        self.builtin = CombinationRecognizer(config.combo_hold, config.combo_distance)
        self.chain = SealChain()
        self.egg_prefix = None
        self.rules = {key: CustomCombos(p["custom_combos"]) for key, p in profiles.items()
                      if p.get("custom_combos")}
        self.profile = self.last_time = self.pose = None
        self.held = self.release_at = self.claimed_at = None

    def _pose(self, result, previous):
        ratio = result.pinch_ratio
        if result.posture in {"pointer", "neutral"} and ratio is not None:
            if ratio < self.config.pinch_close:
                return "pinch"
            if ratio <= self.config.pinch_open:
                # A partially released pinch must not arm a pointer shortcut.
                return "pinch" if previous == "pinch" else "neutral"
        return result.posture

    def _reset_progress(self):
        self.builtin.reset()
        if self.profile in self.rules:
            self.rules[self.profile].reset()

    def _resolve_egg(self, combo):
        """Change the visual only. Keep the original pose key for the release latch."""
        if combo.gesture in {"combo_palms", "combo_fists"} or combo.gesture.startswith("custom_"):
            self.egg_prefix = None
        if not combo.events:
            return combo
        event = combo.events[0]
        previous, when = self.egg_prefix or (None, 0.)
        self.egg_prefix = None
        if event.name in EGG_LABELS or event.name == "combo_heart":
            self.egg_prefix = event.name, event.timestamp
        visual = EGG_PAIRS.get((previous, event.name))
        if visual and 0 <= event.timestamp-when <= EGG_WINDOW:
            return replace(combo, gesture=visual, events=[replace(event, name=visual)])
        return combo

    def process(self, hands, results, profile, primary, interacting):
        now = hands.primary.timestamp
        if self.last_time is not None and now < self.last_time:
            self.egg_prefix = None
            self.chain.reset()
            for matcher in self.rules.values():
                matcher.last_fired.clear()
            self.builtin.last_fire = float("-inf")
            self.held = self.claimed_at = self.release_at = self.pose = None
            self._reset_progress()
        if self.last_time is not None and now - self.last_time > MAX_GAP:
            self.egg_prefix = None
            self._reset_progress()
            self.pose = None
        self.last_time = now
        if self.profile != profile:
            self.egg_prefix = None
            self.chain.reset()
            self._reset_progress()
            self.profile = profile
            # A shortcut can switch the foreground app. Its physical release
            # must survive that switch, but the old app's hint must not.
            if self.held:
                self.held = self.held[0], RecognitionResult([], "combo_release")

        pair = results.keys() == {"Left", "Right"} and all(r.posture != "none" for r in results.values())
        if not pair:
            self.egg_prefix = None
        effect, center = (detect_effect(hands, surprises=self.config.show_seal_effects)
                          if pair else ("", None))
        # Two fingers may already have armed scrolling while the hands were
        # approaching. A clear seal or double V requires a fresh full hold.
        if ((effect in SEAL_LABELS or effect == "egg_victory") and primary.gesture == "scroll"
                and all(e.name == "scroll" for e in primary.events)):
            self._reset_progress()
            self.claimed_at = now
            return RecognitionResult([], "combo_changing")

        # A confirmed single-hand interaction owns the mouse until release.
        # A fresh pinch in a matching pair can still start a custom gesture.
        if (interacting or primary.gesture in {"drag", "rest", "scroll"}
                or any(e.name in CORE_ACTIONS for e in primary.events)):
            self._reset_progress()
            self.chain.reset()
            self.egg_prefix = None
            self.pose = self.held = self.release_at = self.claimed_at = None
            return None

        previous_pose = self.pose
        if pair:
            old = self.pose or (None, None)
            self.pose = (self._pose(results["Left"], old[0]), self._pose(results["Right"], old[1]))
        else:
            self.pose = None
            if previous_pose is not None:
                self._reset_progress()

        if self.held:
            pose, feedback = self.held
            released = self.release_at is not None and now - self.release_at >= RELEASE_HOLD - 1e-9
            # A short run of mislabelled poses ending on the original pair
            # is not evidence of release, especially at low frame rates.
            matches = effect == pose if isinstance(pose, str) else self.pose == pose
            if matches and (previous_pose is not None or not released):
                self.release_at = None
                self.claimed_at = now
                return feedback
            if not released:
                if self.release_at is None:
                    self.release_at = now
                return RecognitionResult([], "combo_changing")
            self.held = self.release_at = None

        combo = None
        if self.pose:
            matcher = self.rules.get(profile)
            if matcher:
                combo = matcher.process(now, self.pose)
            if combo is not None:
                self.builtin.reset()
            else:
                combo = self.builtin.process(hands, results, effect, center)
        if combo is not None:
            self.claimed_at = now
            combo = self._resolve_egg(combo)
            for event in combo.events:
                if event.name in SEAL_LABELS:
                    event.data["technique"] = self.chain.advance(event.name, now)
                else:
                    self.chain.reset()
            if (combo.gesture in {"custom_combo", "custom_timeout", "custom_cooldown"}
                    or (combo.effect or combo.gesture in STATIC.values()) and combo.events):
                self.held = (combo.effect or self.pose), replace(combo, events=[])
                self._reset_progress()
            return combo
        # Cancel partial sequences immediately on loss. Keep one noisy frame
        # from starting a click, swipe or movement while both hands settle.
        if self.claimed_at is not None and now - self.claimed_at < RELEASE_HOLD - 1e-9:
            return RecognitionResult([], "combo_changing")
        return None
