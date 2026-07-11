# movie-review-classifier

基于 **BERT-base-Chinese** 的中文电影评论三分类（好评 / 中评 / 差评）项目。完整覆盖：数据处理 → 模型训练 → 评估 → 推理 → 可视化。在 RTX 5060 Laptop（Blackwell sm_120）上完成真实数据训练。

---

## 目录

- [项目简介](#项目简介)
- [训练效果一览](#训练效果一览)
- [环境配置](#环境配置)
- [目录结构](#目录结构)
- [数据来源](#数据来源)
- [数据格式](#数据格式)
- [快速开始（示例数据）](#快速开始示例数据)
- [接入真实数据集](#接入真实数据集)
- [训练参数](#训练参数)
- [评估](#评估)
- [推理](#推理)
- [在 Python 代码里调用](#在-python-代码里调用)
- [可视化结果](#可视化结果)
- [常见问题](#常见问题)

---

## 项目简介

| 项 | 说明 |
|---|---|
| 任务 | 文本三分类（情感极性） |
| 标签 | `差评(0)` / `中评(1)` / `好评(2)` |
| 预训练模型 | `bert-base-chinese`（HuggingFace） |
| 模型参数量 | 约 102.3M |
| 序列长度 | 默认 `max_len=128` |
| 优化器 | AdamW（lr=2e-5, weight_decay=0.01） |
| 学习率调度 | 线性预热（10%）+ 线性衰减 |
| 早停策略 | 基于 dev_acc，patience=10 |
| 硬件 | RTX 5060 Laptop GPU（8GB 显存，Blackwell 架构 sm_120） |
| PyTorch | 2.x + cu128（必须匹配 Blackwell） |
| Python 环境 | 复用已有 `yolov8` conda 环境，不新建 |

---

## 训练效果一览

本次实验使用 DMSC（豆瓣电影短评）数据集，从全量 9.17M 条清洗后数据中**按类别平衡采样每类 3 万条**（共 9 万条），按 8:1:1 划分 train/dev/test（每集每类约 24000 / 3000 / 3000）。

### 总体指标

| 指标 | 值 |
|---|---|
| **Test Accuracy** | **0.6180** |
| **Macro F1** | **0.6148** |
| **Best Epoch** | 2（dev_acc=0.6148） |
| Test 样本数 | 9000 |

### 每类 P/R/F1

| 类别 | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 差评 | 0.6931 | 0.7058 | **0.6994** | 3110 |
| 中评 | 0.4977 | 0.4720 | **0.4845** | 2943 |
| 好评 | 0.6502 | 0.6712 | **0.6605** | 2947 |

**关键观察：**

- **差评**最容易被识别（F1≈0.70），符合直觉——差评的负面情绪词集中且强烈。
- **中评是最大瓶颈**（F1≈0.48），因为「3 星」语义本身就介于好/坏之间，人工标注的一致性也最低，模型很容易把它误判到两侧。
- 训练在 **epoch 2 达到峰值**，之后 train_loss 持续下降而 dev_loss 反弹 → 经典**过拟合**信号，详见下面的训练曲线。

### 混淆矩阵

|  | 预测差评 | 预测中评 | 预测好评 |
|---|---|---|---|
| **真实差评** | 2195 | 658 | 257 |
| **真实中评** | 747 | 1389 | 807 |
| **真实好评** | 225 | 744 | 1978 |

可以看到：

- 好评 ↔ 差评 几乎不会直接混淆（225 / 257）。
- 中评被分散到两侧的总数（747+807=1554）甚至超过被正确预测的数量（1389）—— 这是任务本身的固有难度。
- 详见下方 [可视化结果](#可视化结果) 中的混淆矩阵热力图。

---

## 环境配置

> 本项目**不创建新 conda 环境**，直接复用已有的 `yolov8` 环境（其中已装好 `torch 2.x+cu128`，匹配 RTX 5060 Laptop 的 Blackwell sm_120 架构）。

### 一键安装

```bash
setup.bat
```

等价于：

```bash
C:\ProgramData\miniconda3\envs\yolov8\python.exe -m pip install -r requirements.txt
```

### 依赖列表（`requirements.txt`）

```
transformers>=4.44
tokenizers
tqdm
scikit-learn
numpy
pandas
matplotlib
huggingface_hub
# 注：torch 不在 requirements 中，因为 Blackwell (sm_120) 必须用 cu128 轮子，
#     yolov8 环境已装好，重装会覆盖到错误版本。
```

### 手动验证 GPU 可用

```bash
C:\ProgramData\miniconda3\envs\yolov8\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

预期输出类似：

```
2.x.0+cu128 True NVIDIA GeForce RTX 5060 Laptop GPU
```

---

## 目录结构

```
movie-review-classifier/
├── data/                      # 数据集（train/dev/test.csv）
│   ├── train.csv
│   ├── dev.csv
│   └── test.csv
├── checkpoints/               # 训练产物
│   ├── best.pt                # 最优权重
│   ├── history.json           # 每 epoch 指标
│   ├── summary.json           # 训练 + 测试摘要
│   ├── test_report.txt        # 测试集分类报告（文本）
│   └── test_report.json       # 测试集分类报告（JSON）
├── assets/                    # 可视化截图
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── data_distribution.png
├── logs/                      # 训练日志（按时间戳）
├── src/
│   ├── data_utils.py          # 数据加载 + tokenizer
│   ├── model.py               # BERT 三分类模型
│   ├── train.py               # 训练入口（含每分钟心跳日志）
│   ├── evaluate.py            # 评估入口
│   └── predict.py             # 推理入口（单条 / 批量 / 交互式）
├── prepare_data.py            # 原始 CSV/TSV/Excel → train/dev/test
├── demo_data.py               # 生成玩具数据（跑通用）
├── plot_results.py            # 生成可视化截图
├── setup.bat                  # 一键补装依赖
├── run_train.bat              # 一键跑通示例训练流程
├── requirements.txt
└── README.md
```

---

## 数据来源

### DMSC（Douban Movie Short Comments）豆瓣电影短评

- **数据集仓库**：`dirtycomputer/douban_movie_review`（HuggingFace Datasets）
- **原始文件**：`all_movies_with_id.csv`，约 **2.2GB**，**10.3M** 条原始评论
- **清洗后**：约 **9.17M** 条有效样本
- **下载镜像**：`https://hf-mirror.com/datasets/dirtycomputer/douban_movie_review/resolve/main/all_movies_with_id.csv`（国内推荐使用 HF 镜像）
- **标签映射**：
  - 星级 `1-2` → `差评(0)`
  - 星级 `3` → `中评(1)`
  - 星级 `4-5` → `好评(2)`

### 本次实验的采样

为了在 8GB 显存的笔记本 GPU 上 30 个 epoch 内训练完成，从 9.17M 全量中**按类别平衡采样**：

```
每类采样 30000 条 → 共 90000 条
划分比例 0.8 / 0.1 / 0.1
→ train ≈ 72000（每类 24000）
   dev   ≈ 9000 （每类 3000）
   test  ≈ 9000 （每类 3000）
```

划分后的数据集分布见下方 [数据分布图](#1-数据集分布)。

---

## 数据格式

CSV 两列：`text,label`。`label` 列支持多种写法，由 `src/data_utils.py:parse_label()` 自动识别：

| 写法 | 示例 | 映射 |
|---|---|---|
| 数字 | `0` / `1` / `2` | 直接对应 |
| 中文 | `差评` / `中评` / `好评` | 0 / 1 / 2 |
| 英文 | `negative` / `neutral` / `positive` | 0 / 1 / 2 |
| 星级 | `1`、`2` / `3` / `4`、`5` | 0 / 1 / 2 |

> 当传入星级时，`prepare_data.py` 已经做了 1-5 → 三类的聚合；如果直接给 `train.py` 传 1-5 数字会被当作类别 ID 处理，请先用 `prepare_data.py` 转换。

---

## 快速开始（示例数据）

如果想先验证流程能跑通，可以用玩具数据：

```bash
run_train.bat
```

等价命令：

```bash
python demo_data.py
python -m src.train --train data/train.csv --dev data/dev.csv --test data/test.csv \
    --pretrained bert-base-chinese --batch_size 16 --epochs 3
python -m src.evaluate --data data/test.csv --checkpoint checkpoints/best.pt
python -m src.predict --text "剧情扎实、演技在线，强烈推荐！"
```

> 示例数据是手写的玩具数据，只能验证流程跑通，准确率没有参考意义。

---

## 接入真实数据集

### 方式 1：用项目自带的下载脚本拉 DMSC（推荐）

```bash
# 1) 下载原始 CSV（约 2.2GB，首次会慢；走 hf-mirror.com）
python -c "import requests; r=requests.get('https://hf-mirror.com/datasets/dirtycomputer/douban_movie_review/resolve/main/all_movies_with_id.csv', stream=True); open('raw.csv','wb').write(r.content)"

# 2) 清洗 + 类别平衡采样 + 切分
python prepare_data.py --input raw.csv --out_dir data --split 0.8 0.1 0.1 --per_class 30000
```

`--per_class N` 控制每类最多取多少条，做类别平衡 / 快速实验。不传则用全部。

### 方式 2：自己已有的 CSV

```csv
text,label
"这部电影太好看了",好评
"剧情烂透了",差评
"还行吧一般般",中评
```

```bash
python prepare_data.py --input my.csv --out_dir data
```

`prepare_data.py` 会自动识别输入列名（`text/comment/review/content` 和 `label/star/rating/sentiment`），并兼容 `.csv` / `.tsv` / `.xlsx`。

---

## 训练参数

### 完整命令

```bash
python -m src.train \
    --train data/train.csv \
    --dev   data/dev.csv \
    --test  data/test.csv \
    --pretrained bert-base-chinese \
    --max_len 128 \
    --batch_size 32 \
    --epochs 30 \
    --lr 2e-5 \
    --weight_decay 0.01 \
    --patience 10 \
    --log_every_sec 60 \
    --output_dir checkpoints
```

### 参数说明

| 参数 | 默认 | 说明 |
|---|---|---|
| `--pretrained` | `bert-base-chinese` | HuggingFace 模型名，可换 `hfl/chinese-roberta-wwm-ext` 等 |
| `--max_len` | 128 | 序列最大长度，短评 128 够用，长评改 256 |
| `--batch_size` | 32 | 8GB 显存 + max_len=128 建议 16-32 |
| `--grad_accum` | 1 | 显存不够可设 2/4，等效翻倍 batch |
| `--epochs` | 5 | 上限，会被 early stop 提前结束 |
| `--lr` | 2e-5 | BERT 微调典型值 |
| `--weight_decay` | 0.01 | AdamW 权重衰减 |
| `--dropout` | None | 覆盖 BERT 默认 hidden_dropout_prob=0.1 |
| `--patience` | 10 | dev_acc 连续多少 epoch 不提升则早停 |
| `--log_every_sec` | 60 | 多少秒打一行进度心跳 |
| `--num_workers` | 0 | DataLoader 工作进程数（Windows 下建议 0） |
| `--seed` | 42 | 随机种子 |

### 训练心跳日志

`train.py` 默认每 60 秒打一行 `[tick]` 进度，方便长训练时观察：

```
14:23:08 | [tick] epoch 2/30 step 540/2250 (24.0%) loss=0.8423 lr=1.78e-05 speed=3.21it/s eta_epoch=533s
14:24:08 | [tick] epoch 2/30 step 730/2250 (32.4%) loss=0.8091 lr=1.71e-05 speed=3.18it/s eta_epoch=476s
...
14:31:25 | [EPOCH 2/30] train_loss=0.7843 dev_loss=0.8421 dev_acc=0.6148 *BEST* epoch_time=512s total=17.3min
```

每个 epoch 结束后写一行 `[EPOCH]` 摘要，并实时保存 `checkpoints/history.json`。

---

## 评估

```bash
python -m src.evaluate --data data/test.csv --checkpoint checkpoints/best.pt
```

输出三类的 precision / recall / f1 和混淆矩阵。本项目还会在 `plot_results.py` 里把同样的报告同时写到：

- `checkpoints/test_report.txt`（人读）
- `checkpoints/test_report.json`（程序读）
- `checkpoints/summary.json`（训练 + 测试摘要）

---

## 推理

```bash
# 单条
python -m src.predict --text "看完想再看一遍"

# 批量：input.txt 每行一条
python -m src.predict --input input.txt --output predictions.csv

# 交互式
python -m src.predict
>>> 这片子绝了
  -> 好评   差评:0.012  中评:0.034  好评:0.954
```

---

## 在 Python 代码里调用

```python
import torch
from src.predict import load_model, predict_texts

device = torch.device("cuda")
model, tokenizer, max_len = load_model("checkpoints/best.pt", device)
results = predict_texts(model, tokenizer, ["剧情烂", "神作"], max_len, device)
for r in results:
    print(r["text"], r["label"], r["probs"])
```

---

## 可视化结果

运行 `python plot_results.py` 会生成 3 张 PNG 到 `assets/`，对应下面三段。

### 1. 数据集分布

`assets/data_distribution.png`：train / dev / test 三个子集的类别条形图，验证「按类别平衡采样 + 8:1:1 切分」确实做到了每类等量分布。

![data distribution](assets/data_distribution.png)

### 2. 训练曲线

`assets/training_curves.png`：左图是 train/dev 的 loss 曲线，右图是 dev accuracy。

- **左图关键现象**：epoch 2 之后，train_loss 持续下降（0.96 → 0.56 → 0.43 → …），但 dev_loss 不降反升（0.81 → 0.84 → 0.88 → 0.96）—— 典型**过拟合**。
- **右图关键现象**：dev_acc 在 epoch 2 见顶（约 61.5%），之后回落。
- 因此本次实际有用的就是 epoch 2 保存的 `best.pt`。

![training curves](assets/training_curves.png)

### 3. 混淆矩阵

`assets/confusion_matrix.png`：左图是计数矩阵，右图是行归一化（每真实类别的预测分布）。

- 对角线越亮 = 越准确。
- 中评那一行（中间）有大量样本被分到了两侧的列，对应上面 F1=0.48 的瓶颈。

![confusion matrix](assets/confusion_matrix.png)

### 如何重新生成

```bash
python plot_results.py
```

会读取 `checkpoints/history.json`、`checkpoints/best.pt`、`data/*.csv`，重新生成 3 张图。

---

## 常见问题

### Q1: 中评 F1 这么低，怎么提升？

- **数据层面**：中评本身定义模糊，可考虑：① 把任务改成二分类（好 vs 差，丢弃中评）；② 引入更多有区分度的中评样本；③ 改用 5 分类或回归。
- **模型层面**：① 换更强的预训练模型（`hfl/chinese-roberta-wwm-ext-large`、`hfl/chinese-macbert-base`）；② 加 `--dropout 0.2` 抑制过拟合；③ 用 `--grad_accum 4` 等效大 batch。
- **训练层面**：epoch 2 就过拟合说明学习率/步数偏大，可尝试 `--lr 1e-5 --epochs 5`。

### Q2: 显存不够怎么办？

- 减小 `--batch_size`（最低 8）。
- 增大 `--grad_accum`（2/4/8）等效大 batch。
- 减小 `--max_len`（最低 64）。

### Q3: 想跑全量 9.17M 数据怎么做？

- 取消 `--per_class` 参数：`python prepare_data.py --input raw.csv --out_dir data`。
- 训练时建议 `--batch_size 16 --grad_accum 4`，epoch 时间会显著变长。

### Q4: 模型下载很慢 / 连不上 huggingface.co？

设置国内镜像：

```bash
set HF_ENDPOINT=https://hf-mirror.com
```

或者在代码里：

```python
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
```

### Q5: 为什么不创建新的 conda 环境？

因为这台机器的 `yolov8` 环境已经装好了 `torch 2.x+cu128`，对应 RTX 5060 Laptop 的 Blackwell sm_120 架构。重装其他版本会导致 CUDA kernel 不兼容（`sm_120` 不支持老 cu 轮子）。

---

## 项目状态

| 项 | 状态 |
|---|---|
| 数据接入 | DMSC 已接入，90k 平衡采样 |
| 训练流程 | 跑通，含心跳日志 + 早停 |
| 评估 | 跑通，输出 P/R/F1 + 混淆矩阵 |
| 推理 | 单条 / 批量 / 交互式 三种模式 |
| 可视化 | 训练曲线 / 混淆矩阵 / 数据分布 三张图 |
| README | 含真实结果 + 截图 |

如需进一步提升效果，参考 [常见问题 Q1](#q1-中评-f1-这么低怎么提升)。
