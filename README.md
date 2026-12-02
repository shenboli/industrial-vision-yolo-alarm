# 基于海康工业相机的实时视觉检测与声光报警系统 (Industrial Vision & Alarm)

## 项目简介
本项目将 **海康工业相机 MVS SDK（Python `ctypes` 封装）**、**YOLOv8 目标检测** 与 **CP210x USB 串口声光报警器** 打通，构建低延迟工业视觉检测与硬件联动闭环；同时内置无硬件 `MockCamera` / `MockDetector` / `dry_run` 串口模拟模式，便于在无相机与工控机环境下验证并发流水线逻辑。

## 系统流水线架构

```mermaid
flowchart LR
    CAM[海康工业相机 / MockCamera] -->|采集线程 + LatestImagesOnly| SLOT[LatestFrameBuffer 单槽覆盖防堆积]
    SLOT -->|推理线程取出最新帧| YOLO[YOLOv8s 检测模型 960px]
    YOLO -->|检测框与类别| FILTER[滑窗连续帧确认 + 冷却防抖]
    FILTER -->|异常触发| ALARM[CP210x USB 串口声光报警器]
```

## 核心技术亮点
- **海康 MVS SDK `ctypes` 面向对象封装**：封装设备枚举、句柄生命周期（`StopGrabbing -> CloseDevice -> DestroyHandle`）、曝光/增益节点读写、回调取流（`WINFUNCTYPE`）与主动取流（`GetImageBuffer`），并在 `try...finally` 中确保 `MV_CC_FreeImageBuffer` 释放，杜绝内存泄漏。
- **双线程解耦与单槽最新帧覆盖**：设置 SDK `LatestImagesOnly` 取流策略并在 Python 采集/推理双线程之间使用 `LatestFrameBuffer` 单槽覆盖队列，确保推理波动时不堆积历史旧帧，端到端处理稳定达到 ~25 FPS、报警延迟控制在 200ms 以内。
- **多像素格式兼容**：支持 `Mono8`、`BayerGB8`、`RGB8`、`YUV422` 像素格式到 OpenCV `BGR` 的转换及 SDK 硬件像素格式转换。
- **防数据泄露的数据集划分与 YOLOv8s 消融**：
  - `convert_dataset.py` 校验 Labelme 框坐标合法性后，按 **100 帧连续切片分组（`group_size=100`）** 随机打乱并按 `8:1:1` 划分 `train/val/test`，彻底避免视频相邻帧泄露；
  - 19 类约 5,900 张图片上开展分辨率与类别加权对比实验：

| 实验名称 | 输入分辨率 | 类别加权 `cls_pw` | Mosaic | mAP50 | 相对基准提升 |
|---|---|---|---|---|---|
| `yolov8s_640_mosaic05` | 640 | 0.0 | 0.5 | 0.1331 | 基准 |
| `yolov8s_960_test` | 960 | 0.0 | 1.0 | 0.1574 | +18.3% |
| `yolov8s_960_cls025` | 960 | 0.25 | 1.0 | **0.1687** | **+26.7%** |

> 注：19 类细粒度道路病害存在极度长尾分布且部分细小裂纹像素占比极低，叠加严格 100 帧连续分组防泄露（验证集为完全未见路段），因此绝对 mAP 偏低但调优趋势清晰可靠。

## 快速开始

### 1. 运行离线单元测试
```bash
python -m unittest discover -s tests -v
```

### 2. 无硬件 Mock 闭环演示（双线程 + 滑窗防误报）
```bash
python -m src.vision_alarm.pipeline.runner --mock --max-frames 12
```

### 3. 连接真实海康相机与串口报警器
```bash
pip install -r requirements.txt
python -m src.vision_alarm.pipeline.runner --weights weights/best.pt --serial-port COM3 --mvs-path "C:\Program Files (x86)\MVS\Development\Samples\Python\MvImport"
```
