# Clinical Knowledge Kernel · OpenCKP 0.1

CKK 是面向产科指南研究的 Python 参考实现，提供 OpenCKP JSON Schema、SHACL 校验、确定性规则、证据检索、引用核验和 MCP 六工具服务。

## 安装和离线验收

在项目根目录使用 Python 3.11 或更新版本。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[test]'
.\.venv\Scripts\ckk.exe --help
.\.venv\Scripts\python.exe -m pytest tests/unit -v

foreach ($pack in @('obstetrics-hdp', 'obstetrics-gdm', 'obstetrics-pph-core')) {
    .\.venv\Scripts\ckk.exe validate "packs/$pack" --strict --research
    .\.venv\Scripts\ckk.exe test "packs/$pack" --research
}
```

`ckk schemas` 从 Pydantic 模型重新导出规范。 `python packs/compile_packs.py` 从各病种的指南标注文件构建候选包。 `python benchmarks/datasets/materialize.py` 生成基准集和模拟噪声。包内 `sources/` 登记原始指南和短摘录锚点。

## 签审状态和研究数据

三包包含指南对照后的机器初审条目，状态为 `auto_validated`。以 `--research` 运行可核对候选知识和规则。默认 `ckk-mcp-server` 只读取已发布条目，高风险条目发布需要两份不同人工审核者的批准记录。当前没有本院 Rank 1 规范或人工签审记录，研究结果适用于离线方法评估。

临床和科普题为合成情境。抽取集包含指南释义与按指南制作的试验表格。同一来源条目可能有多种表达，临床与患者集也存在同场景变体。解释实验置信区间时应考虑样本相关性。详见 [产科包构建说明](packs/BUILD_NOTES.md)。

## 模型配置和实验

在本机复制 `.env.example` 为 `.env`，分别配置主模型、裁判和向量模型。主模型与裁判必须不同。用 `local:BAAI/bge-small-zh-v1.5` 时先安装 `.[local]` 依赖。本地首次运行需要下载模型权重。

```powershell
.\.venv\Scripts\ckk.exe probe
.\.venv\Scripts\python.exe -m benchmarks.runners.run_exp1_extraction
.\.venv\Scripts\python.exe -m benchmarks.runners.run_exp2_cdss_ablation
.\.venv\Scripts\python.exe -m benchmarks.runners.run_exp3_patient_dual
.\.venv\Scripts\python.exe -m benchmarks.metrics.summarize
```

脚本按题保存真实推理、检索、核验和评分，已完成题号可断点续跑。更换模型、代码或基准数据前，先归档已有 `results/`，并保留请求缓存用于相同请求复用。人工审阅者只需收到 `human_blind_review_sheet.csv`，分组映射保存在独立文件。

已有完整实验时，可用 `python -m benchmarks.runners.rerun_guardrails` 仅刷新 Exp-2 的五个守门员组、Exp-3 的患者双层组及独立盲评。结果齐全后自动归档原始结果，并写入新报告和前后对照表。主模型变更时，前后差值同时反映模型和守门员改动。

`ckk parse source.pdf --multimodal --out anchors.jsonl` 可补录 PDF 中的流程图与扫描页，也可以直接输入 PNG、JPEG 或 WebP。视觉端点由 `CKK_VISION_*` 配置，留空时继承主端点并要求主模型支持图片。普通文档解析默认使用离线文本模式。

## MCP 接入

用 `ckk-mcp-server` 通过 stdio 启动。可通过 `CKK_PACK_PATHS` 传入包目录，多个目录使用系统的路径列表分隔符。SDK 可通过 `from ckk.mcp_server import Kernel` 在进程内调用。

## 临床路径与人工审核

每份路径定义放在知识包的 `pathways/` 下，使用 JSON 或 YAML。调用 `ckk_step_pathway` 时，`patient_metrics.elapsed_min` 是进入当前节点后经过的分钟数，`completed_actions` 填写已完成的核查项 ID。处置路径的生产发布需要两位人工专家签审。

模板回填时，`modified_content` 使用 JSON 对象填写需要修改的字段，驳回时填写 `review_comment`。如果专家修改了内容，应重新导出，让下一位专家审核更新后的内容。一致性统计按审核者配对，只比较同一内容版本。

```powershell
ckk review export packs/<pack> --out review_sheet.csv --only-pending
ckk review import packs/<pack> review_sheet.csv
ckk review stats packs/<pack>
```
