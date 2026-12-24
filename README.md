# AnimeLens · 次元识别档案馆

> 基于深度度量学习、FAISS 向量检索与开放集拒识的大规模二次元角色识别与多模态检索系统。

🌐 **在线体验（Live Demo）**：[https://www.animelens.top/](https://www.animelens.top/)

---

## 项目简介

**AnimeLens** 是一套端到端的二次元角色识别与资料检索 Web 系统，旨在解决动漫截图、同人插画和多人合照中“画风多变、换装裁剪、长尾配角难以以图找人”的实际问题。项目包含原生前端网站（无需 Node 构建）、FastAPI 后端、SQLite 角色与作品资料库、多源数据采集与防泄漏清洗流水线、FAISS 向量检索、PyTorch GPU 迁移学习分类头训练以及开放集拒识校准与评估工具链。

### 核心特性

- **以图识人（单人 & 多人合照）**：集成动漫人物检测（`deepghs/anime_person_detection`），自动框选画面中的多个人物并逐一裁剪识别；对重叠人物框支持邻近区域淡化增强。
- **两阶段深度向量检索**：基于冻结预训练动漫角色特征模型 CCIP（`ccip-caformer-24-randaug-pruned`，768 维特征），采用 **FAISS `IndexFlatIP` 粗排 + CCIP 专用距离精排**，兼顾角色多样性与毫秒级响应（单次平均检索约 46.8 ms）。
- **开放集拒识校准**：基于验证集 95% 距离分位数与独立未知角色集 5% 误报率上限双约束校准，并结合次优间隔门控（ambiguity margin），面对库外角色或低置信画面主动提示“无法确认”，避免强行误判。
- **大规模迁移学习分类头**：支持在冻结 CCIP 特征上训练轻量神经网络分类头（`768 → 128 ReLU → Classes`），同时提供 NumPy CPU 与 PyTorch CUDA（AMP + memmap 流式训练）实现。
- **多维度图文检索与百科聚合**：支持角色中/日文名、别名、作品名与中英文外观特征标签（发色、瞳色、服饰等）的组合检索，并提供 Bangumi、AniList、萌娘百科、Pixiv、Danbooru、Safebooru、Zerochan、Yande.re 外部资料直达入口。
- **防数据泄漏的数据流水线**：采用 SHA-256 精确去重 + 64 位 dHash（汉明距离 ≤ 3）近似去重 + 同源/父子图分组切分（Group-aware Split），杜绝近似图跨训练/验证/测试集泄漏。
- **零构建原生前端与原子版本切换**：原生 HTML/CSS/JavaScript 实现上传、拖拽、粘贴识图、多主题切换与检测框可视化；特征、索引与分类器使用不可变版本目录与原子指针切换，保障线上服务不中断。

---

## 系统架构

```mermaid
flowchart LR
  A[图片上传 / 拖拽 / 粘贴] --> B[格式与像素校验]
  B --> C[动漫人物检测 ONNX]
  C --> D[单人裁剪与重叠框处理]
  D --> E[CCIP 768 维深度特征]
  E --> F[FAISS 粗排 + CCIP 距离精排]
  E --> G[迁移学习分类头]
  F --> H[开放集拒识阈值与间隔门控]
  G --> H
  H --> I[角色详情 / 相似参考图 / 作品关联]
  J[关键词与外观标签] --> K[SQLite 别名与属性组合检索]
  K --> I
```

### 技术栈

| 层级 | 技术选型 |
|---|---|
| 前端 | 原生 HTML5 / CSS3 / ES Modules JavaScript（零前端构建依赖） |
| 后端服务 | Python 3.13、FastAPI、Uvicorn、SQLite |
| 视觉推理 | ONNX Runtime（Windows DirectML / Linux CPU）、`deepghs/anime_person_detection`、`deepghs/ccip_onnx` |
| 检索与训练 | FAISS (`faiss-cpu`)、NumPy memmap、PyTorch CUDA（可选，用于分类头 GPU 训练） |
| 容器部署 | Docker、Docker Compose |

---

## 数据规模与评测结果

全量图库基准评测（覆盖 920 部动画作品、29,727 位建档角色、累计采集 362,253 张多源图像、清洗后有效样本 319,141 张）：

| 指标 | 质量门禁子集（≥50 独立训练组） | 全量覆盖正式版（≥1 训练样本） |
|---|---|---|
| 可识别角色数（Train Classes） | 1,459 位 | 28,237 位 |
| 图库训练参考图数 | 160,398 张 | 257,442 张 |
| 独立测试查询 Top-1 / Top-5（3,000 条） | — | **77.63% / 86.90%** |
| 经开放集拒识阈值确认后 Top-1 | — | **94.86%** |
| 训练样本 ≥ 16 张角色 Top-1 / 确认后 Top-1 | — | **83.82% / 96.68%** |
| 单次向量检索平均耗时 | — | **46.79 ms** |

> 说明：本仓库仅开源项目源码、脚本、测试与文档；超过 100 GB 的原始采集图片、SQLite 完整图库、特征向量与训练权重不包含在 Git 仓库中（见 `.gitignore`）。你可以使用下方脚本自行下载开源推理模型并构建本地图库。

---

## 快速开始

### 1. 环境准备（Windows / Linux）

验证环境为 Python 3.13（Windows 默认使用 `onnxruntime-directml`，Linux 使用 CPU 版 `onnxruntime`；基础运行不依赖 PyTorch）：

```bash
git clone https://github.com/kun101417/AnimeLens.git
cd AnimeLens

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements-dev.txt
```

### 2. 下载预训练 ONNX 推理模型

运行模型初始化脚本，自动拉取人物检测模型与 CCIP 特征提取模型至 `data/models/`：

```bash
python scripts/setup_models.py
```

如需强制使用 CPU 推理，可设置环境变量 `ANIMELENS_PROVIDER=cpu`。

### 3. 启动 Web 服务

```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

Windows 用户也可直接双击根目录的 `启动网站.cmd`。启动后访问：

- **网站主页**：http://127.0.0.1:8765
- **OpenAPI 文档**：http://127.0.0.1:8765/docs

### 4. Docker 部署

```bash
docker compose up --build -d
```

容器会将当前目录的 `./data` 挂载到 `/app/data`，默认监听 `127.0.0.1:8765`。公网部署建议在前端配合 Caddy 或 Nginx 提供 HTTPS 反向代理。

---

## 数据构建、训练与评估流水线

如需从零构建角色资料库、采集图片、提取特征并训练自己的分类头与向量索引，可按以下阶段执行：

```bash
# 1. 导入作品范围与 Bangumi 官方角色归档
python scripts/import_scope.py
python scripts/fetch_bangumi_archive.py
python scripts/import_archive.py

# 2. 标签映射与按作品采集样本（或导入本地标注集）
python scripts/sync_danbooru_names.py
python scripts/map_characters.py
python scripts/collect.py --work 凉宫春日的忧郁 --per-character 40
# 本地数据集导入示例：
# python scripts/import_local.py --csv docs/本地数据清单示例.csv

# 3. 清洗、去重分组与防泄漏划分
python scripts/repair_catalog.py
python scripts/audit_manifest.py
python scripts/prepare_dataset.py

# 4. 提取 CCIP 深度特征
python scripts/extract_features.py --batch-size 8

# 5. 训练分类头（CUDA 使用 train_gpu.py；无 GPU 使用 train_classifier.py）
python scripts/train_gpu.py --epochs 100
# python scripts/train_classifier.py

# 6. 构建 FAISS 检索索引、阈值校准与离线评估
python scripts/build_index.py
python scripts/evaluate.py --split val --calibrate
python scripts/evaluate.py --split test
python scripts/evaluate.py --split test --method classifier
python scripts/coverage_report.py
```

### 运行自动化测试

```bash
pytest -q
node --check frontend/app.js
```

---

## 项目目录结构

```text
AnimeLens/
├── backend/          # FastAPI 后端服务、视觉推理、FAISS 检索、校准、迁移学习与数据库模块
├── frontend/         # 原生 HTML/CSS/JS 前端界面、多主题样式与静态图标资源
├── scripts/          # 模型下载、归档导入、采集清洗、特征提取、GPU/CPU 训练与评估脚本
├── tests/            # 后端 API、数据防泄漏、向量索引、校准与采集恢复自动化测试
├── docs/             # 技术方案、接口约定、开放集校准与实验分析文档
├── Dockerfile        # 容器构建文件
├── compose.yaml      # Docker Compose 编排配置
├── requirements.txt  # 运行时核心依赖
└── LICENSE           # MIT 开源许可证
```

---

## 技术致谢与数据声明

本项目在开发与研究过程中参考或使用了以下优秀开源项目与公开服务：

- [deepghs/ccip](https://huggingface.co/deepghs/ccip) & [ccip_onnx](https://huggingface.co/deepghs/ccip_onnx) — 动漫角色深度特征提取模型
- [deepghs/anime_person_detection](https://huggingface.co/deepghs/anime_person_detection) — 动漫人物目标检测模型
- [Bangumi Archive](https://github.com/bangumi/Archive) & [Bangumi API](https://github.com/bangumi/api) — 动画作品与角色基础资料归档
- [Danbooru](https://danbooru.donmai.us/) & [AniList](https://anilist.co/) — 角色标签映射与按需元数据查询
- [FAISS](https://github.com/facebookresearch/faiss) — 高效向量相似度检索库

> **版权与合规提示**：各第三方图站、百科及模型权重均归原权利人所有，遵循各自原始协议与使用条款。本项目仅开源代码与工程实现，不直接分发受版权保护的第三方图像数据集；部署或二次分发时请遵守对应数据源与模型的许可要求。

## 开源协议

本项目采用 [MIT License](LICENSE) 开源。
