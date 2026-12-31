"""An explicitly preview-only, three-step setup wizard."""

from copy import deepcopy

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QProgressBar,
    QVBoxLayout,
    QWizard,
    QWizardPage,
)


class RegionPage(QWizardPage):
    def __init__(self, validator):
        super().__init__()
        self.validator = validator

    def isComplete(self):
        return self.validator()


class CalibrationWizard(QWizard):
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = deepcopy(settings)
        self.setWindowTitle("首次校准 · HandBridge")
        self.setMinimumSize(640, 510)
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)
        self.setButtonText(QWizard.WizardButton.NextButton, "下一步")
        self.setButtonText(QWizard.WizardButton.BackButton, "上一步")
        self.setButtonText(QWizard.WizardButton.FinishButton, "保存校准")
        self.setButtonText(QWizard.WizardButton.CancelButton, "稍后校准")

        page = QWizardPage()
        page.setTitle("01  选择摄像头与镜像")
        page.setSubTitle("校准时仅预览，所有桌面输入均已关闭。摄像头设置将在保存后应用。")
        layout = QVBoxLayout(page)
        self.preview = QLabel("正在等待摄像头画面…")
        self.preview.setObjectName("video")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(230)
        layout.addWidget(self.preview)
        form = QFormLayout()
        self.camera = QComboBox()
        for index in range(6):
            self.camera.addItem(f"摄像头 {index + 1}", index)
        self.camera.setCurrentIndex(max(0, self.camera.findData(settings.camera_index)))
        self.mirror = QCheckBox("像照镜子一样显示画面")
        self.mirror.setChecked(settings.mirror)
        form.addRow("视频来源", self.camera)
        form.addRow("镜像预览", self.mirror)
        layout.addLayout(form)
        self.addPage(page)

        page = RegionPage(self._rect_valid)
        page.setTitle("02  设置舒适的手部活动区域")
        page.setSubTitle("绿框对应屏幕，虚线外框留出余量。食指到绿框底边时就能碰到任务栏，手腕留在画面里。")
        form = QFormLayout(page)
        self.rect_fields = []
        for label, value in zip(("左边界", "上边界", "右边界", "下边界"), settings.movement_rect):
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 1.0)
            spin.setDecimals(2)
            spin.setSingleStep(0.02)
            spin.setValue(value)
            form.addRow(label, spin)
            self.rect_fields.append(spin)
        self.rect_warning = QLabel("建议：横向 20%–80%，纵向 8%–80%。边界数值为画面比例。")
        self.rect_warning.setWordWrap(True)
        self.rect_warning.setObjectName("muted")
        form.addRow(self.rect_warning)
        for spin in self.rect_fields:
            spin.valueChanged.connect(self._validate_rect)
        self.rect_page = page
        self.addPage(page)

        page = QWizardPage()
        page.setTitle("03  试试移动与捏合")
        page.setSubTitle("伸食指定位，短捏后松开可单击。捏住等拖拽就绪再移手，拖动中可以握拳，伸直食指放下。伸出食指与中指可滚动。")
        layout = QVBoxLayout(page)
        self.gesture_label = QLabel("等待识别手部…")
        self.gesture_label.setObjectName("gesture")
        layout.addWidget(self.gesture_label)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        layout.addWidget(self.progress)
        self.test_feedback = QLabel("可在完成后进入练习场测试点击、拖拽与滚动。")
        self.test_feedback.setWordWrap(True)
        layout.addWidget(self.test_feedback)
        form = QFormLayout()
        self.smoothing = QDoubleSpinBox()
        self.smoothing.setRange(0.05, 1)
        self.smoothing.setSingleStep(0.05)
        self.smoothing.setValue(settings.smoothing)
        form.addRow("移动响应速度", self.smoothing)
        layout.addLayout(form)
        layout.addStretch()
        self.addPage(page)

    def _rect_valid(self):
        left, top, right, bottom = (field.value() for field in self.rect_fields)
        return right - left >= 0.1 and bottom - top >= 0.1

    def _validate_rect(self):
        self.rect_warning.setText(
            "区域有效；请保持手部能自然覆盖整个范围。" if self._rect_valid()
            else "右边界须大于左边界，下边界须大于上边界；宽和高至少为 10%。"
        )
        self.rect_page.completeChanged.emit()

    def update_frame(self, pixmap):
        self.preview.setPixmap(pixmap.scaled(
            self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))

    def update_result(self, result, label):
        self.gesture_label.setText(label)
        self.progress.setValue(int(result.progress * 100))
        if any(event.name in {"click", "double_click"} for event in result.events):
            self.test_feedback.setText("捏合测试成功！可以保存后进入练习场继续体验。")

    def accept(self):
        if not self._rect_valid():
            return
        self.settings.camera_index = self.camera.currentData()
        self.settings.mirror = self.mirror.isChecked()
        self.settings.movement_rect = tuple(field.value() for field in self.rect_fields)
        self.settings.smoothing = self.smoothing.value()
        self.settings.calibrated = True
        super().accept()
