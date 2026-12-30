"""Seal names and ordered techniques. Independent of video, Qt and desktop input."""

SEAL_LABELS = {
    "combo_horse": "午印", "combo_tiger": "寅印", "combo_cross": "十字印",
    "combo_rat": "子印", "combo_ox": "丑印", "combo_hare": "卯印",
    "combo_dragon": "辰印", "combo_snake": "巳印", "combo_ram": "未印",
    "combo_monkey": "申印", "combo_bird": "酉印", "combo_dog": "戌印", "combo_boar": "亥印",
}

# A single finishing pose can also trigger a surprise outside a sequence.
QUICK = {
    "combo_horse": "火遁 · 豪火灭却", "combo_tiger": "火遁 · 豪火球之术",
    "combo_cross": "影分身之术", "combo_rat": "影子模仿术",
    "combo_monkey": "千鸟", "combo_ram": "通灵之术",
}
TECHNIQUES = {
    "千鸟": ("combo_ox", "combo_hare", "combo_monkey"),
    "火遁 · 豪火球之术": ("combo_snake", "combo_ram", "combo_monkey", "combo_boar", "combo_horse", "combo_tiger"),
    "火遁 · 龙火之术": ("combo_snake", "combo_dragon", "combo_hare", "combo_tiger"),
    "通灵之术": ("combo_boar", "combo_dog", "combo_bird", "combo_monkey", "combo_ram"),
}


class SealChain:
    """Match contiguous, confirmed seals only. No extra input events are emitted."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prefix = ()
        self.last = None

    def advance(self, name, now):
        if self.last is not None and not 0 <= now-self.last <= 3.0:
            self.reset()
        self.last = now
        path = self.prefix + (name,)
        while path:
            for title, steps in TECHNIQUES.items():
                if steps == path:
                    self.reset()
                    return title
                if steps[:len(path)] == path:
                    self.prefix = path
                    return "charge"
            path = path[1:]
        self.reset()
        return QUICK.get(name, "charge")
