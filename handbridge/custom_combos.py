"""Recognize timed, ordered pairs of anatomical hand poses for one profile."""

from .combinations import MAX_GAP
from .models import GestureEvent, RecognitionResult
from .profiles import POSE_LABELS


def step_pose(step):
    return step["left"], step["right"]


def step_text(step):
    left, right = step_pose(step)
    return f"左{POSE_LABELS[left]} + 右{POSE_LABELS[right]}"


class CustomCombos:
    def __init__(self, rules, pinch_close):
        self.rules = [r for r in rules if r["enabled"]]
        self.pinch_close = pinch_close
        self.last_fired = {}
        self.reset()

    def reset(self):
        self.last_time = self.pose = self.latch = None
        self.since = 0.
        # Each shared prefix can lead to several distinct next steps.
        self.pending = {}

    def _pose(self, result):
        if (result.posture in {"pointer", "neutral"} and result.pinch_ratio is not None
                and result.pinch_ratio < self.pinch_close):
            return "pinch"
        return result.posture

    @staticmethod
    def _feedback(rule, index, fraction=0.):
        steps = rule["steps"]
        hint = f'{rule["name"]} · 第 {index + 1}/{len(steps)} 步\n{step_text(steps[index])}'
        return RecognitionResult([], "custom_pending", (index + fraction) / len(steps),
                                 combo_hint=hint)

    def process(self, now, results):
        if not self.rules:
            return None
        # Never take over a live drag or swallow a release/click.
        if results.keys() != {"Left", "Right"} or any(
            r.posture == "none" or r.gesture in {"drag", "rest"}
            or any(e.name in {"drag", "drag_start", "drag_end", "click", "double_click"}
                   for e in r.events) for r in results.values()
        ):
            self.reset()
            return None
        if self.last_time is not None:
            if now < self.last_time:
                self.last_fired.clear()
                self.reset()
            elif now - self.last_time > MAX_GAP:
                self.reset()
        self.last_time = now
        pose = self._pose(results["Left"]), self._pose(results["Right"])
        if pose != self.pose:
            self.pose, self.since = pose, now
        elapsed = now - self.since
        if self.latch:
            held, feedback = self.latch
            if held == pose:
                return feedback
            if elapsed >= .08:
                self.latch = None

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
            previous = pose == step_pose(steps[index - 1])
            if (self.since if matches else now) > deadline + 1e-9:
                del self.pending[name]
                expired |= previous
            elif matches:
                candidates.append((rule, index))
            elif previous or elapsed < .18 or "neutral" in pose:
                waiting.append((rule, index))
            else:
                del self.pending[name]
        if not candidates and waiting:
            return self._feedback(*waiting[0])
        if not self.pending:
            if expired:
                feedback = RecognitionResult([], "custom_timeout", combo_hint="切换超时 · 请换手型后重试")
                self.latch = pose, feedback
                return feedback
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
                feedback = feedback or self._feedback(rule, index, elapsed / hold)
            elif index + 1 < len(steps):
                self.pending[name] = rule, index + 1, now + rule["timeout"]
                feedback = feedback or self._feedback(rule, index + 1)
            else:
                self.pending.clear()
                if now - self.last_fired.get(name, float("-inf")) + 1e-9 < rule["cooldown"]:
                    feedback = RecognitionResult([], "custom_cooldown", combo_hint=f"{name} · 触发间隔内")
                    self.latch = pose, feedback
                    return feedback
                self.last_fired[name] = now
                self.latch = pose, RecognitionResult([], "custom_combo", 1., combo_hint=name)
                event = GestureEvent("custom_combo", now, {"name": name})
                return RecognitionResult([event], "custom_combo", 1., combo_hint=name)
        return feedback
