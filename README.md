# 2026 Water Fish Patrol

树莓派亮白灯带巡线、直角弯识别、黑色目标检测与语音播报的整合工程。

工程把视觉判断和机械动作拆成不同时间尺度：相机采集独立成线程，舵机保持
50 Hz 输出，巡线视觉按约 20 fps 运行，漏油识别在独立进程中处理。这条结构
是当前版本最值得保留的部分，也是它能同时兼顾画面识别和连续摆尾的基础。

## 现场演示

[观看水池亮灯带巡线与直角弯通过演示](media/water-fish-patrol-demo.mp4)

## 核心亮点

- **按行提取灯带，不依赖整幅图质心。** 先在画面下部选最可靠的近场亮段，
  再按行区间连续性向上、向下扩展。平行直道、远处大亮块和横幅亮区不会轻易
  把当前灯带中心拉偏。
- **把直道偏差和直角弯分开处理。** 普通偏斜进入小步长视觉修正；接近水平的
  宽横段才进入弯道状态机，避免一条倾斜灯带被误当成转弯。
- **舵机控制是连续波形，不是离散打角。** 输出由
  `1500 + 转弯偏置 + 视觉修正 + 正弦摆尾` 组成，带有中值穿越门控、
  最短/最长转弯时间和方向翻转迟滞。
- **视觉主循环不被慢任务阻塞。** 舵机有固定 50 Hz 线程，相机只保留最新帧，
  黑色目标识别使用容量很小的进程队列，主循环读取快照而不等待完整识别。
- **黑色目标采用多重证据。** 白平衡、灯带中线、局部亮度落差、HSV 暗核、
  `R/G` 冷暖特征、两帧颜色确认和“先在线路上方建立身份，再越线播报”共同
  限制误报。
- **验证范围写得清楚。** 仓库包含合成图像自检、样例标定、现场 JPEG 回放
  结果和单元测试；它们证明算法状态与离线回放一致，不等同于实车准确率。

详细的视觉、运动控制、进程边界和参数分析见
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。

## 系统结构

```mermaid
flowchart LR
    Camera[Camera] --> Grabber[FrameGrabber<br/>latest frame only]
    Grabber --> Track[LightStripTracker]
    Track --> Bend[RowBendDetector]
    Track --> Motion[MotionController<br/>visual decision]
    Bend --> Motion
    Motion --> Servo[50 Hz PWM thread<br/>BCM17]
    Motion --> Serial[Optional serial backend]
    Grabber --> Oil[PatchedOilProxy<br/>separate process]
    Oil --> Detector[Centerline dark-gap detector]
    Detector --> Queue[Evidence queue<br/>2 frames + line crossing]
    Queue --> Voice[USB audio / voice.mp3]
```

主链路是 `PatchedOilProxy`：白平衡后的中线剖面识别。仓库同时保留
`DiscDetector + point_forest.xml` 的随机森林辨色模块和回归测试，作为另一条
识别实现；它不是 2026 现场启动参数实际调用的主路径。

## 快速开始

Python 3.10 以上版本可运行离线自检和测试：

```bash
python -m pip install -r requirements.txt
python light_strip_patrol_30fps.py --self-test
python -m unittest discover -v
python validate_samples.py
```

树莓派上的只识别模式：

```bash
python3 -u light_strip_patrol_30fps.py \
  --camera 0 --exposure 70 --fps-target 20 \
  --headless --stats
```

启用舵机、语音和诊断日志：

```bash
python3 -u light_strip_patrol_30fps.py \
  --camera 0 --exposure 70 --fps-target 20 \
  --drive --servo --drive-buzzer \
  --headless --stats --diag-log runs/run.jsonl
```

舵机信号接 **BCM17，物理第 11 脚**。首次运行先不接机械负载，确认方向、摆幅
和回中动作后再下水。`启动.sh` 默认会直接启用 `--drive --servo`，执行前应
确认舵机供电和机械行程。

串口后端使用：

```bash
python3 light_strip_patrol_30fps.py --drive --serial /dev/ttyUSB0
```

## 仓库内容

| 路径 | 作用 |
|---|---|
| `light_strip_patrol_30fps.py` | 主程序、灯带跟踪、弯道检测、运动状态机、自检 |
| `vision_patched.py` | 当前主链路的中线剖面漏油/黑色目标检测 |
| `wb_util.py` | 每通道 99 分位白平衡 |
| `voice_buzzer.py` | 通过 `paplay` 或 `pw-play` 播放 `voice.mp3` |
| `disc_vision.py` | 随机森林辨色兼容实现与样例评估入口 |
| `point_model.py`, `point_forest.xml` | 196 维局部颜色/明暗特征与随机森林模型 |
| `samples/`, `labels.json` | 21 张人工 ROI 标定样例 |
| `field_*_validation.json` | 672 帧和 943 帧现场 JPEG 回放记录 |
| `docs/` | 架构剖析、现场参数、验证范围与发布说明 |
| `tests/` | 针对当前运行契约的离线测试 |

## 已验证与未验证

当前 Windows 环境可执行：

- 主程序合成图像 `--self-test`
- 灯带选择、平行道排除、直角弯识别、运动状态转换
- 51% 到 100% 舵机占空比边界和回中输出
- 38 项离线单元测试
- 21 个手工 ROI 的黑色、其他颜色和弯道区域分类
- 中线剖面漏油检测、两帧确认和越线队列

没有在当前仓库验证：

- 树莓派摄像头实拍帧率
- GPIO 电平、舵机机械行程和实际转向方向
- USB 音频设备选择
- 串口下位机协议
- 现场检测准确率

现场参数与原始实测摘要见
[`docs/FIELD_TUNING.md`](docs/FIELD_TUNING.md)，证据边界见
[`docs/VALIDATION.md`](docs/VALIDATION.md)。

## 公开发布说明

公开版来源于用户提供的 `2026水中鱼.zip`，原始 SHA256 为
`DC5A0CC39CBE147760B7ADEAB87A64364E58F1B5653D170906F2AEDD7C377225`。
原始附件和版本档案保存在本地归档中。公开副本移除了脚本中的树莓派登录信息，
并修正了少量实现与说明不一致。完整变更见
[`docs/SOURCE_NOTES.md`](docs/SOURCE_NOTES.md)。

