# Clinical Knowledge Kernel · OpenCKP 0.1

CKK 是面向产科指南研究的 Python 参考实现，提供 OpenCKP JSON Schema、SHACL 校验、确定性规则、证据检索、引用核验和 MCP 七工具服务。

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

## 临床路径

每份路径定义放在知识包的 `pathways/` 下，使用 JSON 或 YAML。调用 `ckk_step_pathway` 时，`patient_metrics.elapsed_min` 是进入当前节点后经过的分钟数，`completed_actions` 填写已完成的核查项 ID。处置路径的生产发布需要两位人工专家签审。

## 专家审核

### 模式 A：CLI 批量审核（可用）

在项目根目录运行命令。下面以 HDP 包为例。如果该包是已完成实验所用的快照，请在副本上导入审核结果。

1. **导出 UTF‑8 审阅表。** 表中包含待审条目和路径、指南摘录、结构化内容，以及临床层和科普层文本。省略 `--only-pending` 可导出全部资产。

   ```powershell
   $pack = 'packs/obstetrics-hdp'
   .\.venv\Scripts\ckk.exe review export $pack --out review_sheet.csv --only-pending
   ```

2. **由专家回填签审列，再保存为 UTF‑8 CSV。** 保留原列名、资产 ID 和 `asset_revision_sha256`。暂不审核的行将所有签审列留空。

   | 列名 | 填写内容 |
   |---|---|
   | `reviewer_id` | 专家本人使用的唯一且稳定的 ID |
   | `reviewer_role` | 专家的实际角色，例如 `obstetrician`。导入拒绝 `machine_reviewer` |
   | `decision` | `approved` 通过、`modified` 修改后通过、`rejected` 驳回 |
   | `modified_content` | 仅在 `modified` 时填写 JSON 对象，例如 `{"dual_expression":{"clinician_layer":"专家修订后的临床表述"}}`。如修改列表，填写完整的新列表 |
   | `review_comment` | 审核意见。选择 `rejected` 时必须写明原因 |
   | `review_duration_sec` | 实际审核耗时，单位为秒，填写非负整数 |

3. **导入并查看统计。** 导入会在临时副本写入签审记录、刷新清单哈希，并在严格校验通过后更新知识包。统计以 JSON 输出通过率、字段修改率、平均耗时、驳回原因和 Cohen’s κ。有同一内容版本的成对审核时才纳入一致性计算。

   ```powershell
   .\.venv\Scripts\ckk.exe review import $pack review_sheet.csv
   .\.venv\Scripts\ckk.exe review stats $pack
   ```

普通条目经一位专家通过后发布。高风险条目和所有临床路径首轮通过后进入 `first_reviewed`，需要另一位专家独立批准同一内容版本才能发布。若首位专家修改了内容，先导入其审核，再重新导出供第二位专家审阅。

### 模式 B：Web 专家审核台

在项目根目录安装 Web 依赖并启动。传入知识包目录，服务在本机回环地址运行。不传 `--reviewers` 时可以只读预览。

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[web]'
.\.venv\Scripts\ckk.exe review web packs/obstetrics-hdp --port 8765
```

打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。选择待审条目或路径，左侧查看 PDF 原文、页码、锚点摘录和定位高亮，右侧核对阈值、禁忌、临床层与科普层话术。路径卡片同时显示 Mermaid 流程图和各分支条件。原始 PDF 或图片存放于包内 `sources/documents/`，并通过条目的 `source.anchor.doc_file` 关联。只有 `draft`、`auto_validated` 以及未完成签审的条目和路径出现在待审队列。

新 PDF 先使用 [文档解析命令](#模型配置和实验) 提取锚点，再用抽取器生成带有来源锚点的候选条目并写入草稿知识包。严格校验通过后，传入草稿包目录。下面是本工作区 BMI PDF 的本地预览命令。

```powershell
.\.venv\Scripts\ckk.exe review web .cache/review_studio/obstetrics-bmi
```

需要写入签审时，由管理员为每位实际参与的专家创建一条账号配置。为每人单独生成令牌，例如执行 `python -c "import secrets; print(secrets.token_urlsafe(32))"`。将 UTF‑8 JSON 文件保存在 `.cache/` 或其他受控目录。

```json
[
  {"reviewer_id": "实际专家编号", "role": "obstetrician", "token": "替换成专家专用的随机令牌", "arbitrator": false}
]
```

```powershell
.\.venv\Scripts\ckk.exe review web .cache/review_studio/obstetrics-bmi --reviewers .cache/reviewers.json
```

专家输入自己的令牌后，可选择通过、修改后通过或驳回。修改时输入 JSON 对象，驳回时填写原因。服务器以打开审核卡片到提交的时间记录耗时，然后刷新清单哈希并执行严格校验。双签资产首轮通过后留在第二位专家的待审队列，第二位专家看不到前一人的审核结论。仲裁员设为 `"arbitrator": true` 后可在仲裁队列维持驳回或退回重审。退回后重新开始签审，两轮审核记录都保留供审计。
