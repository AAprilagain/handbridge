"""Profile-local ordered hand poses. Only the parent workbench commits drafts."""

from copy import deepcopy

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .custom_combos import step_text
from .profiles import MAX_RULES, MAX_STEPS, POSE_LABELS, validate_custom_combos


def _label(text, style="muted"):
    label = QLabel(text)
    label.setObjectName(style)
    label.setWordWrap(style in {"ruleError", "notice"})
    return label


def _seconds(value, low, high):
    spin = QDoubleSpinBox()
    spin.setRange(low, high)
    spin.setSingleStep(.05)
    spin.setSuffix(" 秒")
    spin.setValue(value)
    return spin


def _table(titles, stretch):
    table = QTableWidget(0, len(titles))
    table.verticalHeader().hide()
    table.setHorizontalHeaderLabels(titles)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    table.setAlternatingRowColors(True)
    table.setShowGrid(False)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
    for index in stretch:
        header.setSectionResizeMode(index, QHeaderView.ResizeMode.Stretch)
    return table


def _actions(parent):
    host = QWidget(parent)
    layout = QHBoxLayout(host)
    layout.setContentsMargins(5, 2, 5, 2)
    layout.setSpacing(4)
    return host, layout


class ShortcutInput(QLineEdit):
    """Allow both text input and recording a single key chord, including Tab."""

    recording = False
    recording_changed = Signal(bool)

    def record(self):
        self.recording = True
        self.recording_changed.emit(True)
        self.setFocus()
        self.selectAll()

    def focusOutEvent(self, event):
        self.recording = False
        self.recording_changed.emit(False)
        super().focusOutEvent(event)

    def event(self, event):
        if self.recording and event.type() == QEvent.Type.ShortcutOverride:
            event.accept()
            return True
        if self.recording and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key in (Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Alt, Qt.Key.Key_Meta):
                return True
            text = QKeySequence(event.keyCombination()).toString(QKeySequence.SequenceFormat.PortableText)
            aliases = {"meta": "win", "pgup": "pageup", "pgdown": "pagedown", "del": "delete",
                       "ins": "insert", "print": "printscreen", "backtab": "tab"}
            self.setText("+".join(aliases.get(k, k) for k in text.lower().split("+")))
            self.recording = False
            self.recording_changed.emit(False)
            self.deselect()
            return True
        return super().event(event)


class ComboEditor(QDialog):
    def __init__(self, rules, index=None, parent=None):
        super().__init__(parent)
        self.index = index
        self.rules = deepcopy(rules)
        rule = rules[index] if index is not None else {}
        self.setWindowTitle("编辑自定义组合" if rule else "新建自定义组合")
        self.resize(780, 574)
        self.setMinimumSize(730, 506)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(10)
        fields = QGridLayout()
        fields.setHorizontalSpacing(14)
        fields.addWidget(_label("组合名称"), 0, 0)
        self.enabled = QCheckBox("启用此组合")
        self.enabled.setChecked(rule.get("enabled", True))
        fields.addWidget(self.enabled, 0, 1, Qt.AlignmentFlag.AlignRight)
        self.name = QLineEdit(rule.get("name", ""))
        self.name.setMaxLength(32)
        self.name.setPlaceholderText("例如  保存文档")
        fields.addWidget(self.name, 1, 0, 1, 2)
        fields.addWidget(_label("触发快捷键"), 0, 2)
        self.hotkey = ShortcutInput(rule.get("hotkey", ""))
        self.hotkey.setPlaceholderText("输入 ctrl+s 或点击录制后按键")
        self.record = QPushButton("录制")
        self.record.clicked.connect(self.hotkey.record)
        self.hotkey.recording_changed.connect(lambda active: self.record.setText("请按键…" if active else "录制"))
        fields.addWidget(self.hotkey, 1, 2)
        fields.addWidget(self.record, 1, 3)
        fields.setColumnStretch(0, 2)
        fields.setColumnStretch(2, 3)
        layout.addLayout(fields)
        head = QHBoxLayout()
        head.addWidget(_label("动作顺序", "sectionTitle"))
        head.addWidget(_label("每一步同时摆出左右手手型，按表格顺序完成。"))
        head.addStretch()
        self.add_step = QPushButton("＋ 添加一步")
        self.add_step.clicked.connect(self._append)
        head.addWidget(self.add_step)
        layout.addLayout(head)
        self.table = _table(("步骤", "左手", "右手", "保持时长", "调整顺序"), (1, 2))
        self.table.setColumnWidth(0, 60)
        self.table.setColumnWidth(3, 116)
        self.table.setColumnWidth(4, 160)
        layout.addWidget(self.table, 1)
        timing = QHBoxLayout()
        self.timeout = _seconds(rule.get("timeout", 1.5), .1, 10)
        self.cooldown = _seconds(rule.get("cooldown", .5), 0, 10)
        for title, spin in (("步骤切换时限", self.timeout), ("重复触发间隔", self.cooldown)):
            timing.addWidget(_label(title))
            timing.addWidget(spin)
            timing.addStretch()
        layout.addLayout(timing)
        layout.addWidget(_label("上一步确认后，请在时限内摆好下一步。最后一步保持完成时触发一次，换手型后才能再次触发。"))
        self.error = _label("", "ruleError")
        self.error.hide()
        layout.addWidget(self.error)
        footer = QHBoxLayout()
        footer.addWidget(_label("返回列表后点击「保存并应用」生效。"))
        footer.addStretch()
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        footer.addWidget(cancel)
        self.done_button = QPushButton("完成编辑")
        self.done_button.setObjectName("primary")
        self.done_button.clicked.connect(self.accept)
        footer.addWidget(self.done_button)
        layout.addLayout(footer)
        self._render(rule.get("steps", [{"left": "fist", "right": "pointer", "hold": .25}]))
        self.name.setFocus()

    def _steps(self):
        return [{"left": self.table.cellWidget(i, 1).currentData(),
                 "right": self.table.cellWidget(i, 2).currentData(),
                 "hold": self.table.cellWidget(i, 3).value()} for i in range(self.table.rowCount())]

    def _append(self):
        steps = self._steps()
        last = steps[-1]
        steps.append({"left": "open" if last["left"] != "open" else "fist",
                      "right": last["right"], "hold": last["hold"]})
        self._render(steps)
        self.table.scrollToBottom()

    def _change(self, row, offset):
        steps = self._steps()
        step = steps.pop(row)
        if offset:
            steps.insert(row + offset, step)
        self._render(steps)
        self.table.scrollToItem(self.table.item(min(len(steps) - 1, row + offset), 0))

    def _render(self, steps):
        self.table.setRowCount(0)
        self.table.setRowCount(len(steps))
        self.timeout.setEnabled(len(steps) > 1)
        self.add_step.setEnabled(len(steps) < MAX_STEPS)
        for i, step in enumerate(steps):
            self.table.setRowHeight(i, 48)
            self.table.setItem(i, 0, QTableWidgetItem(f"{i + 1:02}"))
            for col, side in ((1, "left"), (2, "right")):
                combo = QComboBox()
                for key, text in POSE_LABELS.items():
                    combo.addItem(text, key)
                combo.setCurrentIndex(combo.findData(step[side]))
                self.table.setCellWidget(i, col, combo)
            self.table.setCellWidget(i, 3, _seconds(step["hold"], .05, 5))
            host, controls = _actions(self.table)
            for title, offset, allowed in (("↑", -1, i > 0), ("↓", 1, i < len(steps) - 1),
                                           ("删除", 0, len(steps) > 1)):
                btn = QPushButton(title)
                btn.setObjectName("stepButton")
                btn.setToolTip({-1: "上移", 1: "下移", 0: "删除这一步"}[offset])
                btn.setEnabled(allowed)
                btn.clicked.connect(lambda _, r=i, d=offset: self._change(r, d))
                controls.addWidget(btn)
            self.table.setCellWidget(i, 4, host)
        for btn in self.findChildren(QPushButton):
            btn.setAutoDefault(False)

    def accept(self):
        rule = {"name": self.name.text(), "steps": self._steps(), "hotkey": self.hotkey.text(),
                "timeout": self.timeout.value(), "cooldown": self.cooldown.value(),
                "enabled": self.enabled.isChecked()}
        rules = list(self.rules)
        if self.index is None:
            rules.append(rule)
        else:
            rules[self.index] = rule
        try:
            self.rules = validate_custom_combos(rules)
        except ValueError as exc:
            self.error.setText(str(exc))
            self.error.show()
            return
        super().accept()


class CustomComboPage(QWidget):
    changed = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rules = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.empty = _label("还没有自定义组合\n\n例如，先左手握拳、右手伸食指，再双手张掌，触发 Ctrl + S。", "notice")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.empty, 1)
        self.table = _table(("组合名称", "动作顺序", "快捷键", "操作"), (1,))
        self.table.setColumnWidth(0, 145)
        self.table.setColumnWidth(2, 144)
        self.table.setColumnWidth(3, 150)
        self.table.cellDoubleClicked.connect(lambda row, col: self.edit(row))
        layout.addWidget(self.table, 1)

    def load(self, rules):
        self.rules = deepcopy(rules)
        self.empty.setVisible(not rules)
        self.table.setVisible(bool(rules))
        self.table.setRowCount(0)
        self.table.setRowCount(len(rules))
        for row, rule in enumerate(rules):
            self.table.setRowHeight(row, 70)
            name = rule["name"] + ("" if rule["enabled"] else "  ·  已停用")
            steps = [f'{step_text(s)}  {s["hold"]:g} 秒' for s in rule["steps"]]
            text = " → ".join(steps)
            detail = f'{len(steps)} 步   ·   间隔 {rule["cooldown"]:g} 秒'
            if len(steps) > 1:
                detail += f'   ·   切换时限 {rule["timeout"]:g} 秒'
            for col, value in enumerate((name, text + "\n" + detail, rule["hotkey"].upper())):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                self.table.setItem(row, col, item)
            host, controls = _actions(self.table)
            for title, action in (("编辑", self.edit), ("删除", self._remove)):
                btn = QPushButton(title)
                btn.clicked.connect(lambda _, i=row, fn=action: fn(i))
                controls.addWidget(btn)
            self.table.setCellWidget(row, 3, host)

    def edit(self, index=None):
        if index is None and len(self.rules) >= MAX_RULES:
            QMessageBox.information(self, "自定义组合", f"当前方案已达到 {MAX_RULES} 条上限。")
            return
        editor = ComboEditor(self.rules, index, self)
        if editor.exec() == QDialog.DialogCode.Accepted:
            self.changed.emit(editor.rules)
        editor.deleteLater()

    def _remove(self, index):
        answer = QMessageBox.question(self, "删除组合", f'删除「{self.rules[index]["name"]}」？保存后生效。')
        if answer == QMessageBox.StandardButton.Yes:
            self.changed.emit(self.rules[:index] + self.rules[index + 1:])
