# HandBridge 0.2 实施验证记录

日期：2026 年 10 月 20 日。目录：`E:\workplace\handbridge`。

## 已实施

- 使用 `handbridge/` 包组织最终版，保留 `main.py` 作为入口；清理旧版原型，原始源码保留在 Git 历史中。
- 深色 Qt 单窗口工作台、手势映射草稿与方案管理、校准向导、内部练习场。
- 自动应用识别与手动锁定，右击、音量、自定义组合键和全局暂停。
- 独立纯识别核心，基于手掌尺度与关节几何的姿态判断、时间窗口挥手和时域平滑。
- 最新帧采集、独立采集进程、停滞自动暂停、输入记账和可靠释放。
- MediaPipe Tasks 模型适配、带校验和的模型获取、关键点录制与隔离回放。
- uv 锁环境、Windows CI、PyInstaller 目录包、可复现界面演示与性能脚本。

## 验证环境与结果

Windows x64；Python 3.11.17、Qt/PySide6-Essentials 6.12.0、MediaPipe 0.10.21、NumPy 1.26.4、OpenCV 4.11.0.86。

| 检查 | 结果 | 方法 |
| --- | --- | --- |
| 完整回归 | 229 passed | `python -m pytest -q --basetemp artifacts/pytest-verified --junitxml artifacts/test-results.xml` |
| 静态检查 | 通过 | `ruff check handbridge tests scripts main.py` |
| 锁文件 | 通过 | `uv lock --check` |
| Tasks 模型 | 通过 | 空白图像推理成功，不打开摄像头 |
| 采集子进程 | 通过 | 模拟帧传输、正常退出、阻塞打开及阻塞读取终止 |
| 界面 | 通过离屏检查 | 四个页面截图、最小窗口可达性、100% / 150% 离屏渲染 |
| 源码冒烟 | 退出码 0 | 模拟采集进程、模型加载、关键点回放及截图 |
| Windows 构建 | 通过 | PyInstaller 目录包包含 504 个文件，约 407 MB |
| 最终可执行包冒烟 | 退出码 0 | `HandBridge.exe` 内模拟采集进程、Tasks 模型、回放、截图及正常退出均通过 |

本次验证时生成了 JUnit XML、构建日志和可执行包检查截图；这些临时产物在最终清理时移除，可通过命令重新生成。最终包运行日志确认 `capture_process_smoke=passed` 和 `tasks_model_smoke=passed`。GUI 检查使用 Qt offscreen 插件，读取本机系统字体；不将 Windows 字体打包分发。真实显示器 DPI 验收与离屏检查分别记录。

源码冒烟命令：

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
uv run python -m handbridge --smoke --demo --check-model --check-capture-process --exit-after 2 --screenshot artifacts/source-verified.png
```

## 合成轨迹微基准

```powershell
uv run python scripts/benchmark_recognition.py
```

该脚本使用相同时间轨迹以 15 / 30 / 60 FPS 输入，测量当前识别器。下表是实施阶段与原始版本的历史对比；当时旧版在隔离适配器中使用虚拟时钟、屏幕和库替身，不访问真实桌面。清理后脚本不再依赖旧版源码，历史对比 JSON 继续保留。

| 指标 | 旧版 | 新版 |
| --- | --- | --- |
| 四向挥手 | 60 FPS 时每方向出现 2 次，15 / 30 FPS 为 1 次 | 三种帧率均每方向 1 次 |
| 7 类动作 × 3 种帧率 | 部分事件次数受帧率影响 | 离散事件类别、顺序和次数一致 |
| 指针姿态旋转与尺度组合 | 2 / 12 | 12 / 12 |
| 纯识别 P95 | 约 0.006–0.009 ms | 约 0.028–0.033 ms |

新版增加几何与时间统计，纯识别计算成本有所增加；本次改进主要体现在合成测试中的一致性。上述数据排除摄像头、MediaPipe 检测、Qt 渲染与输入执行，不能当作真人准确率、真实视频帧率或端到端延迟。基准完整方法、参数差异和局限保存在 [JSON 报告](benchmarks/recognition.json) 中。

## 展示素材与待实机事项

- `docs/images/`：控制台、映射、练习场、设置与 150% 离屏截图。
- `docs/media/handbridge-demo.mp4`：约 12 秒模拟关键点演示，可见内部点击、拖拽和滚动反馈。
- `scripts/render_demo.py`：重新生成上述素材；模拟输入后端会断言没有桌面操作。

尚未操作真实摄像头或向桌面发送验证输入。真实光照和遮挡下的效果、设备拔插、全局暂停键、应用适配、物理显示器缩放，以及未安装 Python 的干净机器运行，仍按 [实机验收清单](acceptance.md) 检查。Windows CI 工作流已提供，尚未推送触发远程执行。
