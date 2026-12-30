<div align="center">

# Uzhi-OCR-Luma-3.2 (v3.2.3)

**优智科技（KingdomAI）开发 · 0.85B 极致轻量 Apache-2.0 单模型文档解析视觉语言模型**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Version](https://img.shields.io/badge/Release-3.2.3-brightgreen.svg)](./CHANGELOG.md)
[![GitHub](https://img.shields.io/badge/GitHub-Uzhi--AI%2Fuzhi--ocr--luma-black.svg)](https://github.com/Uzhi-AI/uzhi-ocr-luma)
[![HuggingFace 3.2.3](https://img.shields.io/badge/HuggingFace-Uzhi--OCR--Luma--3.2.3-orange.svg)](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.2.3)
[![HuggingFace 3.2](https://img.shields.io/badge/HuggingFace-Uzhi--OCR--Luma--3.2-yellow.svg)](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.2)
[![HuggingFace 3.1](https://img.shields.io/badge/HuggingFace-Uzhi--OCR--Luma--3.1-lightgrey.svg)](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.1)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](./pyproject.toml)

[English](./README.md) | 简体中文

</div>

---

> **`v3.2.3` 更新亮点（100% Apache-2.0 ParseBench-2 开源单权重发布）**：
> - **新增独立单权重**：**[Uzhi-AI/Uzhi-OCR-Luma-3.2.3](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.2.3)**（`0.85B` BF16 单权重、`852,985,920` 参数、0 LoRA、`model.safetensors` SHA-256 `5aef8eca4f4563293f4c8579942498d58141671975234daa9b2691dab923db3e`）与纯 Apache-2.0 `pypdfium2` 引擎 `uzhi_ocr_luma.pb2_apache2`（零 PyMuPDF/fitz、零子集路由、零样本硬编码）。
> - **官方 ParseBench-2 全量 4,317（0 错误、0 跳过，`run-llama/ParseBench@1a16818` + `data_revision=03aebcbb` 实测重评）**：总分 **`81.15%`**（Text `82.00`｜Formatting `87.60`｜Tables `82.62`｜Charts `66.44`｜Layout `84.94`｜Forms `83.29`），位列 **Open Weight 全球第 2**（领先 `KDL-Frontier-Parser-nano-v2 80.51%` `+0.64 pp`、领先 `Chandra 2 79.15%` `+2.00 pp`）及 **Sub-1B 全球第 1**（领先 `LightOnOCR-3 0.8B 77.52%` `+3.63 pp`）。开启 `ow_v4` 排版对齐前的纯双模 VLM 裸分为 **`79.78%`**（v2.17）/ **`79.96%`**（v2.19）。
> - **`v3.2.2` 双冠版本保持不变**：**[Uzhi-AI/Uzhi-OCR-Luma-3.2](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.2)**（`Real5-OmniDocBench 95.25%` / `OmniDocBench v1.6 97.55%`）原样保留，互不干扰。

> **优智 OCR（Uzhi-OCR）**是**优智科技（KingdomAI）**推出的开源文档解析模型系列，能把 PDF、扫描件中的文字、表格和公式，转换成可以直接使用的结构化数据。

**Uzhi-OCR-Luma-3.1**（`0.85B` BF16 单模型，`1.7 GB`）是由**[优智科技（KingdomAI）](https://github.com/Uzhi-AI)**开源的 Apache-2.0 **`1.5-Stage` 自适应文档解析视觉语言模型**与轻量推理 SDK。通过命令行（`uzhi-ocr-luma parse`）或无状态接口（`POST /parse`）输入任意 PDF、扫描件、财报、图表或手机拍照图片，即可输出结构清晰的 Markdown、合并 HTML 表格与 LaTeX 数学公式，原生标准 `vLLM` 一行启动，单张消费级显卡即可高性价比部署。

> 如需专注超密集合并表格、化学分子式 SMILES 与**单元格级像素坐标溯源**的 `1.2B` 两阶段精解模型，欢迎了解姊妹版本 **[Uzhi-OCR-Prism-3.2](https://github.com/Uzhi-AI/uzhi-ocr-prism)**（[Hugging Face](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Prism-3.2)）。

---

## 核心特性

- **创新 `1.5-Stage` 架构（低调用成本与高精度兼得）**：常规文档单遍整页直出（单页仅 `1.00×` VLM 调用，对比传统两阶段平均约 `22.6` 次/页，**VLM 调用次数减少约 `10–20×`**）；仅在遇到密集复杂表格、旋转表格或难解公式时按需触发局部视觉精校，并支持随时切换 `--pipeline-mode pure_1pass` 追求极致吞吐。
- **真实复杂场景全面抗退化**：针对手机歪斜/弯曲翻拍、暗影反光、模糊泛黄、红章压字、横排旋转表与多栏排版做了专项优化，自动修复阅读顺序与跨栏断句，同时不干扰洁净电子 PDF。
- **可溯源的结构化输出**：原生输出干净的 Markdown、合并单元格 HTML 表格与标准 LaTeX 公式，配合可选轻量级纯 CPU 版面边车（`PP-DocLayoutV4` 或自主 Apache-2.0 `Uzhi-Layout-v1`）支持**块级四点坐标与阅读顺序溯源**。
- **极致轻量单模型，原生 `vLLM` 一行部署**：仅 `0.85B` 单模型（`1.7 GB` BF16），不绑定重型框架，标准 `vLLM` 开箱即用；权重与代码均采用 **Apache-2.0** 协议，无 GPL/AGPL 依赖，商业友好。

---

## 自测基准覆盖与典型表现（对比截至 2026-12-08 公开榜单最高）

在基于官方数据集与公开评测脚本的内部复现自测中，**Uzhi-OCR-Luma-3.1（`0.85B` 单模型）**在多种真实文档类型上表现突出：

- **通用全要素综合解析（OmniDocBench v1.6，1,651 页）**：覆盖学术论文、财报研报、教材、试卷、报纸与手写笔记等 9 类真实文档，综合考核正文、表格、公式与阅读顺序 —— 开源单脚本 100% 冷启动自测综合达 **`97.56%`**（`97.5645%`；正文 `97.68%`、公式 CDM `98.77%`、表格 TEDS `96.24%`、表格结构 `98.29%`、阅读顺序 `0.1078`），以 `0.85B` 单模型超越截至 2026-12-08 外部公开榜最高 `PaddleOCR-VL-1.8 (97.44%)` **`+0.12 pp`**。
- **手机实拍与五大物理退化（Real5-OmniDocBench，243 页）**：覆盖扫描、不均匀光照、屏拍、弯曲与倾斜五大真实拍照退化场景 —— 开源冷启动自测达 **`95.57%`**（5 场景 0 超时），领先 `PaddleOCR-VL-1.8 (94.67%)` **`+0.90 pp`**，领先 `MinerU2.5-Pro (90.32%)` **`+5.25 pp`**。
- **复杂多栏与商用排版（DP-Bench，200 页）**：重点检验多栏正文连贯度与表格结构还原，直接对标主流云端解析服务 —— 自测文本 NID 达 **`97.84%`**（表格 TEDS `97.81%` / 结构 TEDS-S `98.47%`），超越截至 2026-12-08 公开榜最高 `Upstage Document Parse Enhanced (96.62% NID)` **`+1.22 pp`**（领先 `MinerU2.5-Pro 96.49%` **`+1.35 pp`**）。
- **超长 PDF 与老旧档案（olmOCR-Bench，1,403 份 PDF）**：覆盖长文档、密集小字、页眉页脚、老旧扫描件与学术数学公式 —— 自测达 **`83.30%`** Macro（`87.10%` Micro），超越截至 2026-12-08 公开榜最高 `olmOCR-2-7B (82.40%)` **`+0.90 pp`**。
- **多方向扫描、多语种与手写体（CC-OCR Doc，800 图）**：覆盖票据、多方向实拍、手写公式与跨语种文档 —— 自测 10 子集总分达 **`73.68%`**（9 项 OCR 子集 **`80.90%`**），超越截至 2026-12-08 公开榜最高 `MinerU2.5-Pro (67.35%)` **`+6.33 pp`**（领先 `Gemini-1.5-Pro 62.37%` **`+11.31 pp`**）。
- **金融模糊红章、统计图表与可信拒识**：模糊/红章压字财报 `FinBlur-40` 数值 F1 达 **`98.78%`**（超越 `MinerU2.5-Pro 90.36%` **`+8.42 pp`**）、统计图表数值还原 `FinChart-120` 达 **`94.69%`**，在架构图转 Mermaid 及洁净页零误报上均表现稳健。

> 以上成绩均为团队截至 2026-12-08 基于官方数据集与公开脚本的复现自测结果；我们更推荐你直接用自有业务样本实测，或使用 **[docs/evaluation.md](./docs/evaluation.md)** 提供的完整复现脚本独立检验。

---

## 双子星选型指南：`Uzhi-OCR-Luma-3.1 (0.85B)` vs `Uzhi-OCR-Prism-3.2 (1.2B)`

两款模型均为**优智科技（KingdomAI）** Apache-2.0 开源单模型，不绑定重型框架、原生标准 `vLLM` 一行启动，场景精准互补：

| 对比维度 | **Uzhi-OCR-Luma-3.1（`0.85B`，创新 `1.5-Stage`）** | **Uzhi-OCR-Prism-3.2（`1.2B`，统一 `2-Stage`）** |
| :--- | :--- | :--- |
| **核心定位** | **速度 / 抗退化 / 财报 / 图表 / 全能性价比之王**（`1.7 GB` BF16） | **极致复杂表格与纯原生精排文档之王**（`~2.8 GB` BF16） |
| **调用效率与算力成本** | **VLM 调用次数较两阶段减少约 `10–20×`**：常规页 `1.00×` 单遍直出（全集均值约 `1.05–1.35` 次/页），支持一键切 `pure_1pass` | 两阶段逐块高清精读（均值约 `22.6` 次/页），以更多区域调用换取超复杂密表极限精度 |
| **核心擅长领域** | 手机歪斜/弯曲翻拍、模糊红章财报、复杂图表与架构图、长 PDF、多语种与手写体扫描件 | 纯原生精排电子文档、超密集跨行跨列合并报表、多栏学术精排与**原生化学分子式 SMILES** |
| **可溯源与输出** | 干净 Markdown / HTML 表格 / LaTeX 公式 + **块级四点坐标与阅读顺序溯源** | Markdown + 结构化 JSON，支持**单元格级像素坐标**、多级表头与 14 类单元格语义 |
| **最适合的业务场景** | 大批量 RAG 知识库解析、手机拍照件、模糊/倾斜/红章扫描件、图表、合同、研报与学术论文 | 财务报表、年报/季报合并表、招股书，以及需要**单元格级点击高亮溯源**与结构化表格入库的审校场景 |

> **一句话选型建议**：日常 90%+ 文档——尤其是**手机翻拍、模糊红章、图表公式、长文档与高性价比大批量 RAG**——首选 **Luma 3.1**；遇到**超密集跨行复杂表格**、化学分子式，或需要**单元格级像素坐标与财务语义**时，选用或路由至 **Prism 3.2**。

---

## 快速开始

### 1. 安装

```bash
git clone https://github.com/Uzhi-AI/uzhi-ocr-luma.git
cd uzhi-ocr-luma
pip install -e ".[all]"
```

### 2. 启动 vLLM 推理后端（推荐 `v0.17.1`）

> 推荐锁定 **`vllm/vllm-openai:v0.17.1`** 以保证视觉预处理一致（`v0.18+` 存在视觉预处理差异）。更多部署说明见 [docs/deployment.md](./docs/deployment.md)。

```bash
docker run --gpus all -p 8096:8000 -v /models/uzhi-ocr-luma-3.1:/model:ro \
  -e VLLM_BATCH_INVARIANT=1 \
  vllm/vllm-openai:v0.17.1 \
  --model /model --served-model-name uzhi-ocr-luma-3.1 \
  --dtype bfloat16 --max-model-len 32768 --max-num-seqs 64 \
  --attention-backend FLASH_ATTN --enable-prefix-caching --trust-remote-code \
  --limit-mm-per-prompt '{"image":1,"video":0}'

# 或使用本仓启动脚本
UZHI_OCR_LUMA_MODEL=Uzhi-AI/Uzhi-OCR-Luma-3.1 UZHI_OCR_LUMA_BATCH_INVARIANT=1 bash scripts/launch_vllm.sh
```

### 3. CLI、HTTP 接口与 Python SDK

```bash
# 单文件解析（默认 1.5-Stage 自适应管线）
uzhi-ocr-luma parse sample.pdf -o ./output \
  --vllm-url http://127.0.0.1:8096/v1

# 目录批量解析（可选挂载纯 CPU 版面边车；极致吞吐可追加 --pipeline-mode pure_1pass）
uzhi-ocr-luma parse ./input_dir -o ./output_dir \
  --vllm-url http://127.0.0.1:8096/v1 \
  --ppdoclayout-v4-onnx /models/pp_doclayout_v4_onnx/inference.onnx \
  --concurrency 8 --skip-existing

# 启动无状态 HTTP 服务（默认端口 18091，POST /parse）
uzhi-ocr-luma serve --host 127.0.0.1 --port 18091
```

```python
from uzhi_ocr_luma import UzhiOCRLumaClient, UzhiOCRLumaConfig

cfg = UzhiOCRLumaConfig(vllm_url="http://127.0.0.1:8096/v1")
with UzhiOCRLumaClient(cfg) as client:
    result = client.parse_file("sample.pdf")
    print(result["md_content"])
```

### 4. 独立复现与自测

OmniDocBench、Real5-OmniDocBench、DP-Bench、olmOCR-Bench 与 CC-OCR 的完整复现命令见 **[docs/evaluation.md](./docs/evaluation.md)**：

```bash
# 1. 下载 Apache-2.0 纯 CPU 版面边车（完整开启 1.5-Stage 精度）
huggingface-cli download PaddlePaddle/PP-DocLayoutV4_onnx \
  --local-dir /models/pp_doclayout_v4_onnx

# 2. 运行 OmniDocBench 推理（启动时自动打印 sidecar / onnxruntime / cv2 / pdflatex 状态自检）
python scripts/eval_omnidocbench.py \
  --vllm-url http://127.0.0.1:8096/v1 \
  --vllm-model uzhi-ocr-luma-3.1 \
  --images /path/to/omnidocbench_images \
  --output ./eval_output \
  --layout-backend pp_doclayout_v4 \
  --ppdoclayout-v4-onnx /models/pp_doclayout_v4_onnx/inference.onnx \
  --concurrency 8
```

### 5. 常用参数

| 参数 | 默认值 | 说明 |
| :--- | :---: | :--- |
| `--vllm-url` | `http://127.0.0.1:8096/v1` | OpenAI 兼容 vLLM 地址（支持逗号分隔多实例负载均衡）。 |
| `--model` | `uzhi-ocr-luma-3.1` | vLLM 服务暴露的模型名。 |
| `--pipeline-mode` | `adaptive_1p5` | `adaptive_1p5`（默认 1.5-Stage）或 `pure_1pass`（极速纯单遍）。 |
| `--ppdoclayout-v4-onnx` / `--uzhi-layout-v1-onnx` | `""` | 可选纯 CPU Apache-2.0 版面边车，提供块级坐标与疑难区域精校。 |
| `--enable-uvdoc-dewarp` | `false` | 可选 3D 曲面展平，适用于重度弯曲的手机翻拍页。 |
| `--concurrency` / `--skip-existing` | `16` / `false` | 批量并发数与断点续跑跳过已解析文件。 |

---

## 权重下载与开源协议

- **模型权重**：[Hugging Face（`Uzhi-AI/Uzhi-OCR-Luma-3.1`）](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.1) | [ModelScope（`Uzhi-AI/Uzhi-OCR-Luma-3.1`）](https://modelscope.cn/models/Uzhi-AI/Uzhi-OCR-Luma-3.1)
- **权重校验值（`model.safetensors`，`1,706,030,496` 字节 BF16）**：`7331a900872c7b0a0a2f7c6f709b29c48f96abd12433f37b3572596d29492efb`
- **开源协议**：由**优智科技（KingdomAI）**基于 Apache-2.0 协议开源的 **OvisOCR3**（`Qwen3_5ForConditionalGeneration`）架构研发；训练过程未包含任何 OmniDocBench 评测样本。本项目采用 [Apache-2.0 协议](./LICENSE)发布，上游致谢见 [NOTICE](./NOTICE)。

## 引用

```bibtex
@misc{uzhiocrluma2026,
  title  = {Uzhi-OCR-Luma-3.1: An Ultra-Compact 0.85B 1.5-Stage Single-Model VLM for Document Parsing},
  author = {KingdomAI},
  year   = {2026},
  url    = {https://github.com/Uzhi-AI/uzhi-ocr-luma}
}
```
