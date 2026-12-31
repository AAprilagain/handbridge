"""Qt entry point and reproducible camera-free smoke mode."""

import argparse
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path


def main(argv=None):
    # Needed before argument parsing when PyInstaller starts the camera child.
    import multiprocessing

    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description="HandBridge 手势控制工作台")
    parser.add_argument("--smoke", action="store_true", help="不启用摄像头或桌面输入的界面检查")
    parser.add_argument("--demo", action="store_true", help="回放内置模拟关键点，禁止桌面输入")
    parser.add_argument("--practice", action="store_true", help="进入练习场并启动摄像头预览")
    parser.add_argument("--replay", type=Path, help="回放本地关键点 JSONL，不发送桌面输入")
    parser.add_argument("--screenshot", type=Path, help="保存主窗口截图")
    parser.add_argument("--exit-after", type=float, help="指定秒数后关闭，用于自动验证")
    parser.add_argument("--no-hotkey", action="store_true", help="不注册 Windows 全局暂停键")
    parser.add_argument("--console-launch", action="store_true", help="关闭启动脚本窗口时一起退出")
    parser.add_argument("--check-model", action="store_true", help="使用空白图像检查本地模型，不访问摄像头")
    parser.add_argument("--check-capture-process", action="store_true", help="检查模拟采集子进程，不访问摄像头")
    args = parser.parse_args(argv)

    from PySide6.QtCore import QCoreApplication, QEvent, QTimer
    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication

    from .hotkey import PauseHotkey
    from .settings import SettingsStore
    from .ui import MainWindow

    if args.smoke:
        root = Path(os.environ.get("HANDBRIDGE_ARTIFACTS", "artifacts"))
        store = SettingsStore(root / "smoke-settings.json")
        log_dir = root / "logs"
    else:
        from platformdirs import user_log_path

        store = SettingsStore()
        log_dir = user_log_path("HandBridge", appauthor=False)
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(log_dir / "handbridge.log", maxBytes=2_000_000,
                                 backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    if args.check_capture_process:
        try:
            from .capture import ProcessCamera, _probe_camera

            camera = ProcessCamera(-1, _target=_probe_camera)
            try:
                if not camera.isOpened() or camera.read() != (True, [[-1]]):
                    raise RuntimeError("模拟采集进程未正确返回数据")
            finally:
                camera.release()
            logging.info("capture_process_smoke=passed")
        except Exception:
            logging.exception("capture_process_smoke=failed")
            return 3
    if args.check_model:
        backend = "tasks"
        try:
            import numpy as np

            from .tracking import HandTracker

            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            for backend in ("tasks", "lite", "fast"):
                tracker = HandTracker(backend)
                try:
                    tracker.process(blank, 1.0)
                finally:
                    tracker.close()
                logging.info("%s_model_smoke=passed threads=%d", backend, tracker.inference_threads)
        except Exception:
            logging.exception("%s_model_smoke=failed", backend)
            return 2
    # Qt's Windows plugin sets per-monitor V2 once. Calling the process DPI
    # APIs before this point locks the context and makes Qt report access denied.
    app = QApplication.instance() or QApplication(sys.argv[:1])
    # Windows' offscreen plugin does not enumerate system fonts. Native desktop
    # launches use normal Qt font discovery; CI/QA reads (never bundles) OS fonts.
    if not QFontDatabase.families() and sys.platform == "win32":
        fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        for filename in ("msyh.ttc", "segoeui.ttf"):
            QFontDatabase.addApplicationFont(str(fonts / filename))
    app.setApplicationName("HandBridge")
    app.setOrganizationName("HandBridge")
    app.setFont(QFont("Microsoft YaHei UI", 10))
    window = MainWindow(settings=store.load(), store=store)
    console = None
    if args.console_launch and sys.platform == "win32":
        from .console import ConsoleSession

        console = ConsoleSession(window.runtime)
        window.entering_desktop.connect(console.minimize)
        try:
            print("HandBridge 已启动。关闭此窗口将退出程序，未保存的编辑会丢失。", flush=True)
        except UnicodeEncodeError:
            # Redirected output on Windows can use a legacy code page.
            print("HandBridge started. Closing this window exits the app and discards unsaved edits.",
                  flush=True)
    hotkey = None
    if not args.no_hotkey and not args.smoke:
        hotkey = PauseHotkey(app, window.pause_control)
        app.aboutToQuit.connect(hotkey.close)
        if not hotkey.registered:
            window.shortcut_label.setText("全局暂停键不可用 · 请使用浮条暂停")
            window.statusBar().showMessage("全局暂停键注册失败，请使用界面或浮条的暂停按钮。")
    else:
        window.shortcut_label.setText("全局暂停键未启用 · 请使用界面暂停")
    if args.practice:
        window.open_practice()
    window.show()
    if getattr(store, "last_error", None):
        window.statusBar().showMessage(f"设置未加载，当前使用默认配置：{store.last_error}")
    replay_path = args.replay
    if args.demo:
        replay_path = Path(__file__).parent / "assets" / "demo.jsonl"
        window.notice.setText("模拟关键点演示 · 不使用摄像头、不执行桌面输入；真实识别效果需实机验证。")
    if replay_path:
        QTimer.singleShot(100, lambda: window.runtime.start_replay(str(replay_path)))
    elif args.practice and not args.smoke:
        QTimer.singleShot(100, window.start_practice_preview)
    if args.screenshot:
        def screenshot():
            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
            window.grab().save(str(args.screenshot))

        QTimer.singleShot(700, screenshot)
    if args.exit_after is not None:
        QTimer.singleShot(max(800, int(args.exit_after * 1000)), window.close)
    try:
        return app.exec()
    finally:
        if hotkey:
            hotkey.close()
        window.runtime.stop()
        window.runtime._poll_timer.stop()
        # Destroy the widget tree while QApplication and the Qt libraries are
        # still alive. Leaving the window/signal cycles to Python finalization
        # can crash a frozen application after an otherwise successful replay.
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        if console:
            console.close()


if __name__ == "__main__":
    raise SystemExit(main())
