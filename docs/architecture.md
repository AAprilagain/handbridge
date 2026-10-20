# HandBridge 架构说明

## 模块与数据流

识别核心不依赖 GUI、摄像头或桌面输入。Qt 负责显示和用户操作；运行时负责线程、设备、识别配置与输入控制门。

```mermaid
flowchart LR
    CAM[隔离的摄像头采集进程] -->|最新帧与采集时间| READER[会话读取线程]
    READER --> WORK[识别工作线程]
    WORK --> TRACK[MediaPipe 适配器]
    TRACK -->|HandSample| REC[纯手势状态机]
    REC -->|GestureEvent| MAP[方案映射]
    MAP --> EXEC[ActionExecutor]
    EXEC -->|控制门允许时| DESKTOP[PyAutoGUIBackend]
    WORK -->|最新画面、状态、指标| UI[Qt 主线程]
    UI --> PRACTICE[本地练习画布]
    FILE[JSONL 关键点回放] --> REC
    REC -->|样本与事件| LOG[本地关键点记录]
```

| 子系统 | 职责 |
| --- | --- |
| `models` / `recognition` | 不可变数据消息、关节几何、捏合状态、拖拽、滚动与时间窗口挥手 |
| `tracking` | 将 OpenCV 帧转为单手关键点样本，封装 Tasks / legacy 差异，绘制骨架 |
| `runtime` | 每次启动的新会话、采集与识别线程、控制门、状态与 Qt 信号、录制和回放 |
| `actions` | 归一化坐标输入接口、真实 / 模拟后端、按键记账与统一释放 |
| `settings` / `profiles` | 设置验证、原子持久化、旧 JSON 迁移、方案词汇和前台应用匹配 |
| `ui` / `calibration` / `practice` | 工作台、编辑草稿、校准向导与纯本地练习交互 |
| `hotkey` | Windows 原生全局暂停注册与清理 |

## 数据契约

共享消息定义于 [models.py](../handbridge/models.py)：

```python
Landmark(x: float, y: float, z: float = 0.0)
HandSample(timestamp: float, landmarks: tuple[Landmark, ...], handedness: str = "Unknown")
GestureEvent(name: str, timestamp: float, data: dict)
RecognitionResult(events: list[GestureEvent], gesture: str, progress: float,
                  posture: str, cursor: tuple[float, float] | None)
```

- 时间戳使用单调时钟秒数。MediaPipe Tasks VIDEO 适配器转换成严格递增的毫秒。
- `HandSample.landmarks` 包含 21 个关键点；空元组表示未跟踪到符合惯用手要求的手。
- 关键点 `x/y` 为图像归一化坐标；手势事件中的 `x/y` 已按活动区域映射到屏幕归一化范围 `0..1`。
- `scroll` 的 `amount` 带方向。输入执行器累积小数部分，输出整数滚轮量。
- `progress` 为 `0..1` 的保持进度；`cursor=None` 表示没有可显示的指针。

稳定手势 ID 为 `move`、`click`、`double_click`、`drag_start`、`drag`、`drag_end`、`scroll`、`swipe_left/right/up/down`、`fist_open` 和 `open_fist`。中文文本仅用于显示，不参与识别或持久化 ID 匹配。

主要调用接口：

```python
recognizer = GestureRecognizer(GestureConfig(...))
result = recognizer.process(sample)

backend = RecordingBackend()  # 只记录 tuple 事件，不访问桌面
executor = ActionExecutor(backend)
executor.execute(event, settings.profiles[profile_name], profile_name)
executor.release_all()

profile_name = ProfileResolver().resolve(settings, window_title)
store = SettingsStore()
settings = store.load()
store.save(settings)
```

`PyAutoGUIBackend` 在首次实际输入时才加载 PyAutoGUI；模块导入和对象构造均不发送输入。输入后端提供 `move`、`click`、`mouse_down`、`mouse_up`、`scroll`、`key_down`、`key_up`。`RecordingBackend.events` 是公开 tuple 列表，便于断言动作与释放顺序。

## 会话、线程与输入保障

启动会新建会话对象和工作线程。原生摄像头调用隔离在 Windows spawn 子进程中，停止时先请求退出，再终止未响应的设备进程，避免驱动阻塞应用关闭。采集只保留最新帧，识别线程在处理变慢时跳过旧画面，避免不断增加延迟。离散输入直接在识别线程串行执行，**不经可丢弃的画面队列**。传给 GUI 的画面可以合并，离散识别反馈单独保留。超过 0.75 秒没有新帧时，先自动暂停控制并释放输入。

运行时的控制门与输入派发共用一把锁。暂停、停止、应用设置或过期帧会关闭输入或使当前识别版本失效；暂停调用返回后，旧版本结果不能再次发送动作。桌面控制只在用户明确开启时生效，练习与回放不会开启此控制门。

执行器维护实际已按下的鼠标和按键状态。`drag_end`、方案名称或映射内容变化会独立释放旧状态；释放不依赖新方案是否还配置了鼠标抬起。快捷键按顺序按下、逆序释放，部分失败时也尝试清理。追踪丢失由识别器产生 `drag_end`；其他退出路径由运行时调用 `release_all()`。

状态区分 `stopped`、`starting`、`preview`、`controlling`、`paused`、`stopping` 和 `error`。启动成功由实际处理到首帧确认；停止通过后台结束会话，Qt 不同步等待识别线程。设备或模型异常通过信号反馈，重试创建独立会话。

处理帧率按识别完成时间估算；处理延迟是从采集到关键点与手势计算完成的本机软件时间，**不等于摄像头曝光到屏幕显示的端到端延迟**。指标保留最近一段样本，便于比较配置和环境。

## 配置与记录

`AppSettings` 使用独立默认方案副本，避免多个实例修改同一全局字典。设置文件带 `schema_version: 1`；加载会验证类型、范围、活动区域、捏合双阈值、方案和动作参数兼容性。保存先验证副本，再写同目录临时文件并原子替换。损坏文件读取时保留，显式保存前另行备份。

默认路径为 `%APPDATA%\HandBridge\settings.json`。缺少设置时，依次检查设置目录、当前工作目录和工程目录中的 `gesture_mappings.json`，迁移旧英文手势名称。迁移结果需要后续保存才会写入新设置；旧文件不修改。旧通用方案的拖拽单击映射会修正为完整按下、移动、释放。

方案按 `手势 ID → 动作 ID` 保存。固定动作包括鼠标、滚轮、方向键、浏览器导航、按键和音量；自定义组合键使用 `hotkey:ctrl+alt+x`。`compatible_actions()` 约束需要坐标或滚动量的动作。自动方案按具体站点 / 演示场景优先于浏览器匹配；手动锁定直接返回所选方案。

JSONL 关键点记录以以下头部开始：

```json
{"type": "handbridge-recording", "version": 1}
```

后续每行包含 `sample` 和 `events`。读取器验证文件大小、版本、时间戳递增、关键点数量、有限坐标和左右手标签。回放仅读取样本并重新识别；已记录的事件供检查，不直接执行。记录不包含原图，文件创建使用排他模式，避免无意覆盖之前的录制。

## 依赖与扩展边界

Python 3.11 环境由 uv 锁文件维护。Qt Widgets 使用 PySide6-Essentials，无需 WebEngine。默认追踪后端是 MediaPipe 0.10.21 Tasks Hand Landmarker 的 VIDEO 模式；`tracker_backend="legacy"` 可用于对照。OpenCV 负责采集，PyAutoGUI 负责主屏输入，Windows 原生 API 提供前台窗口标题与全局快捷键。

新增手势时，在纯识别器中输出事件，注册标签与兼容动作，再加入关键点序列测试。新增输入实现只需适配后端接口。双手组合动作、多屏坐标系、更多系统前台应用探测不在当前接口承诺内；增加这些能力时，应先明确事件参数和坐标系，再扩展输入后端。
