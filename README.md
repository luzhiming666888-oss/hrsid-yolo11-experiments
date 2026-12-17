# HRSID 实验：YOLO11n 与 Lite-NSFE11

一组高分辨率 SAR 图像船舶检测的可复现实验。问题很具体：**只替换 YOLO11n 的两处浅层下采样，能否在减少参数的同时保住定位精度？** 这里保留对照、失败结果和权重，不把未通过门槛的结构包装成性能改进。

## 实验设计与结果

Lite-NSFE11 只替换 P2、P3 前的 stride-2 卷积，其他主干与检测头保持不变。两个变体都先做 Space-to-Depth，把 2×2 空间邻域重新排列到通道，再在约四分之一通道上做长条卷积，最后融合并加残差。区别在于 **1×1 通道压缩发生在长条卷积前还是后**，并不意味着整个模块无信息损失。

| 协议 | 模型 | 参数量 | 最佳 mAP50–95 所在轮 | 同轮 mAP50 | mAP50–95 |
| --- | --- | ---: | ---: | ---: | ---: |
| 全量，300 轮 | YOLO11n | 2,590,035 | 299 | 0.87664 | **0.62457** |
| 全量，300 轮 | Lite-NSFE11 早压缩 | 2,576,835 | 287 | 0.87122 | 0.61156 |
| 25% 门槛，50 轮 | YOLO11n | 2,590,035 | 49 | 0.76329 | **0.51227** |
| 25% 门槛，50 轮 | Lite-NSFE11 早压缩 | 2,576,835 | 50 | 0.75948 | 0.50089 |
| 25% 门槛，50 轮 | Lite-NSFE11 晚压缩 | 2,633,395 | 50 | 0.76262 | 0.50485 |

- **全量：** 早压缩只减少约 0.51% 参数，mAP50–95 低 0.01301。这里没有测速对照，不能据参数量推断实际延迟。
- **门槛：** 晚压缩比早压缩高 0.00396，但比同协议 YOLO11n 低 0.00742。通过规则是领先早压缩至少 0.002，同时落后基线不超过 0.0005。**门槛未通过，未跑晚压缩的 300 轮全量实验。**
- 单次、单种子对照；同表的两个 mAP 是同一轮的记录，而非各自取最大值。50 轮和 300 轮两组不做横向排名。官方测试部分被本实验作为每轮验证集观察，因此这里不声称有独立测试成绩。

原始数值曲线在 [metrics/](metrics/)；运行 `python report_metrics.py` 可从 CSV 重建表格及判定。

## 快速开始

建议使用独立 Python 虚拟环境，先按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 装好匹配环境的 PyTorch 2.5+ 和 torchvision。验证可用 CPU，300 轮训练建议单张 CUDA GPU。

```sh
python -m pip install -r requirements.txt
python setup_runtime.py
python smoke_late.py
```

`setup_runtime.py` 将官方固定版 Ultralytics 8.4.118 复制到本仓库的 `.runtime/` 并注册 Lite-NSFE11，不修改环境里的已安装包。原实验源码中与本实验无关的其他网络模块未打包；[可审计的改动](patches/)及其生成方式都在仓库内。

### 数据与复跑

从 [HRSID 作者仓库](https://github.com/chaozhong2010/HRSID) 获取并解压原版 JPG 数据集。将下面路径改为同时含 `JPEGImages/` 与 `annotations/` 的实际目录：

```sh
python prepare_hrsid.py /path/to/HRSID_JPG
python train_job.py yolo11n
python train_job.py lite_nsfe11
python run_gate.py
python report_metrics.py --live
```

- 转换采用官方 `train2017.json` / `test2017.json`，分别 3,642 张训练、1,962 张验证。COCO 横框转为单类 `ship` 的 YOLO 标签；项目不提供原始影像和标注。已有 YOLO 数据可把环境变量 `HRSID_DATA_ROOT` 设为包含 `images/{train,val}` 和 `labels/{train,val}` 的根目录，不需要再次转换。
- 统一设置：Adam、初始学习率 0.01、输入 640、batch 16、seed 0、`pretrained=False`、单卡、AMP；原训练脚本为离线运行跳过联网的 AMP 自检。门槛使用从训练集固定抽出的 910 张图，验证部分保持完整。
- 默认 GPU 是 `0`，用 `HRSID_DEVICE` 选择其他设备。历史门槛基线从同一实验的第 29 轮断点续训，其他四组未续训。不同环境/硬件不保证逐位复现。
- `run_gate.py --full-if-pass` 仅在本次三组结果通过既定门槛时才追加全量晚压缩训练。已发布结果未通过。

## 训练权重与验证

从 [v0.1.0 Release](https://github.com/luzhiming666888-oss/hrsid-yolo11-experiments/releases/tag/v0.1.0) 下载所需 `.pt` 至项目根目录的 `weights/`。五个模型都是本项目用各自 YAML 从头训练得到的 `best.pt`，不是官方预训练权重。

```sh
python evaluate.py yolo11n-hrsid-baseline --device cpu
# 其他可选：yolo11n-lite-nsfe11-hrsid、exp06g-y11、exp06g-lite、exp06g-late
```

[校验清单](weights/manifest.json)列出每个权重的架构、大小和 SHA-256。打包时仅去掉权重元数据里的本机绝对路径，张量数据不变。验证入口先校验哈希，并使用受限 PyTorch 加载。不要加载来源不明的 PyTorch 检查点。这些归档权重用于评估，不用于恢复训练。

## 代码入口

| 路径 | 用途 |
| --- | --- |
| `train_job.py`、`yolo11n*.yaml` | 固定训练协议、复现实验及定义模型 |
| `prepare_hrsid.py`、`make_split.py` | COCO 转换、固定抽样 |
| `run_gate.py`、`report_metrics.py` | 三模型门槛实验、CSV 汇总 |
| `evaluate.py`、`smoke_late.py` | 权重验证与架构前向冒烟测试 |
| `predict_late_compress.py` | 可选的早压缩特征诊断，不产生正式指标 |

## 许可与引用

本仓库代码和发布权重按 [AGPL-3.0](LICENSE) 提供。Ultralytics 是独立上游；见 [第三方声明](THIRD_PARTY_NOTICES.md)。HRSID 数据未随项目分发，请遵循其来源条款。使用数据请引用：

Wei, S., Zeng, X., Qu, Q., Wang, M., Su, H., & Shi, J. (2020). *HRSID: A High-Resolution SAR Images Dataset for Ship Detection and Instance Segmentation*. IEEE Access. [原论文](https://ieeexplore.ieee.org/document/9127939/)。
