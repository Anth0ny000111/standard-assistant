# standard-assistant

`standard-assistant` 是一个阶段 1A 的轻量 RAG Agent 项目，当前知识库面向 **3GPP TS 23.501: System architecture for the 5G System (5GS)** 和 **3GPP TS 23.502: Procedures for the 5G System (5GS)**。项目目标不是一开始做大而全的多 Agent 系统，而是先把“标准文档可追溯问答”这件事做稳：能检索、能引用、能说明依据不足。

本项目同时保留两种模型接入方式：

- **API 接入**：使用 OpenAI-compatible API，支持自定义 Base URL、API Key、模型名，适合低算力电脑和快速验证。
- **本地模型接入**：预留 Ollama 本地 LLM + sentence-transformers 本地 embedding，适合无 API 成本实验。

当前版本支持从 `data/raw/` 扫描多个原始文件，并在问答时先判断检索范围，再执行检索。支持格式包括：

- `.docx`
- `.pdf`
- `.txt`
- `.md`

注意：3GPP 标准原稿常见是 Word 格式。现代 `.docx` 可以直接入库；老式 `.doc` 暂不直接支持，建议先用 Word 或 LibreOffice 转成 `.docx` 后放入 `data/raw/`。

## 1. 项目定位

阶段 1A 的目标是构建一个“单文档、轻量路由型 RAG Agent”：

```text
用户问题
  ↓
问题类型识别
  ↓
检索 TS 23.501 相关章节片段
  ↓
基于检索上下文生成回答
  ↓
输出答案、引用依据、置信提示
```

它可以处理多种输入问题，但知识边界限定在 TS 23.501：

- 概念解释：例如“AMF 是什么？”
- 架构关系：例如“AMF、SMF、UPF 的关系是什么？”
- 章节定位：例如“NSSF 在 TS 23.501 哪里出现？”
- 对比问题：例如“AMF 和 AUSF 有什么区别？”
- 架构原则类流程问题：例如“PDU Session 和系统架构有什么关系？”
- 超范围问题：例如未入库 TS 23.502 时询问详细注册信令步骤，Agent 应提示依据不足。

## 2. 推荐技术栈

### Python

Python 是 Agent/RAG 生态最完整的语言，适合初学者理解和拆分模块。本项目用普通函数节点组织流程，后续可以平滑迁移到 LangGraph。

### Chroma

Chroma 是本地向量数据库，用来保存文档切片、元数据和向量。第一阶段只有一份 TS 23.501，本地持久化 Chroma 足够使用，不需要 Docker，也没有云数据库费用。

### API Provider

API 模式适合低算力设备。默认配置：

```yaml
api:
  base_url: https://api.openai.com/v1
  llm_model: gpt-5-nano
  embedding_model: text-embedding-3-small
```

默认值适合 OpenAI API；如果使用其他 OpenAI-compatible API，可以在 UI 中填写对应的 Base URL、API Key 和模型名。若对方 API 不支持 embedding，可以选择本地 embedding。

### Local Provider

本地模式默认：

```yaml
local:
  llm_model: qwen2.5:7b
  embedding_model: sentence-transformers/all-MiniLM-L6-v2
```

LLM 通过 Ollama HTTP 接口调用；embedding 通过 sentence-transformers 在本地生成。这个方案无 API 调用费用，但需要一定 CPU/内存，首次加载模型会较慢。

### 为什么阶段 1A 不直接使用 LangGraph

LangGraph 很适合复杂 Agent 工作流，比如多分支、多工具、多轮追问、状态保存、人类确认。但阶段 1A 的核心是理解 RAG 基础闭环。当前项目把流程拆成可迁移节点：

```text
classify → retrieve → answer → verify
```

等流程稳定后，这些节点可以直接迁移为 LangGraph Node。

## 3. 项目目录

```text
standard-assistant/
  README.md
  requirements.txt
  config.yaml
  .env.example
  .gitignore
  app/
    __init__.py
    streamlit_app.py
    session_store.py
    ui_config.py
  data/
    raw/
      .gitkeep
      TS_23_501.docx
      TS_23_501.pdf
    processed/
      .gitkeep
  storage/
    chroma/
      .gitkeep
  prompts/
    system.md
    answer_with_citation.md
  scripts/
    ingest.py
  src/
    standard_assistant/
      __init__.py
      agent.py
      config.py
      main.py
      types.py
      llm/
        __init__.py
        base.py
        embeddings.py
        openai_provider.py
        local_provider.py
      nodes/
        __init__.py
        classifier.py
        document_router.py
        retriever_node.py
        answer_node.py
        verifier.py
      rag/
        __init__.py
        chunker.py
        indexer.py
        loader.py
        retriever.py
  evals/
    questions.json
  outputs/
    .gitkeep
  tests/
    test_classifier.py
```

## 4. 文件功能说明

### 根目录文件

| 文件 | 作用 |
| --- | --- |
| `README.md` | 项目说明书，描述架构、工作流、节点、文件和运行方式。 |
| `requirements.txt` | Python 依赖列表。 |
| `config.yaml` | 项目配置，包括模型 Provider、路径、Chroma collection、chunk 参数。 |
| `.env.example` | 环境变量模板，主要用于 `API_KEY`、`API_BASE_URL`。 |
| `.gitignore` | 避免提交密钥、缓存、索引和输出文件。 |

### `data/`

| 路径 | 作用 |
| --- | --- |
| `data/raw/` | 放原始 3GPP TS 23.501 文档，支持 `.docx`、`.pdf`、`.txt`、`.md` 多文件。 |
| `data/processed/` | 预留给后续保存解析后的文本、章节树或中间结果。 |

### `storage/`

| 路径 | 作用 |
| --- | --- |
| `storage/chroma/` | Chroma 本地持久化向量库目录。 |

### `prompts/`

| 文件 | 作用 |
| --- | --- |
| `system.md` | Agent 的系统行为约束。 |
| `answer_with_citation.md` | 生成带引用答案的任务提示词模板。 |

### `scripts/`

| 文件 | 作用 |
| --- | --- |
| `ingest.py` | 文档入库脚本入口，等价于调用 `python -m standard_assistant.main ingest`。 |

### `app/`

| 文件 | 作用 |
| --- | --- |
| `streamlit_app.py` | 本地 Web Demo，包含模型配置向导、多会话边栏和聊天输入。 |
| `session_store.py` | 管理会话对象、会话 ID、会话标题。 |
| `ui_config.py` | 根据 UI 输入生成运行时配置，不强制写入 `config.yaml`。 |

### `src/standard_assistant/`

| 文件 | 作用 |
| --- | --- |
| `main.py` | 命令行入口，支持 `ingest` 和 `ask`。 |
| `agent.py` | Agent 总控流程，串联分类、检索、回答、校验。 |
| `config.py` | 读取 `config.yaml` 和 `.env`。 |
| `types.py` | 定义 `QuestionType`、`RetrievedChunk`、`AgentResult` 等数据结构。 |

### `src/standard_assistant/llm/`

| 文件 | 作用 |
| --- | --- |
| `base.py` | 定义 LLM Provider 抽象接口。 |
| `openai_provider.py` | OpenAI-compatible API 接入，支持自定义 Base URL。 |
| `local_provider.py` | Ollama 本地 LLM 接入。 |
| `embeddings.py` | API embedding 和本地 sentence-transformers embedding。 |

### `src/standard_assistant/nodes/`

| 文件 | 节点 | 作用 |
| --- | --- | --- |
| `classifier.py` | Classifier Node | 判断问题类型。 |
| `document_router.py` | Document Router Node | 判断问题是否明确指定某个文档，并决定检索范围。 |
| `retriever_node.py` | Retriever Node | 在选定文档范围内，根据问题类型检索相关标准片段。 |
| `answer_node.py` | Answer Node | 基于上下文生成引用答案。 |
| `verifier.py` | Verifier Node | 检查是否有足够上下文和引用提示。 |

### `src/standard_assistant/rag/`

| 文件 | 作用 |
| --- | --- |
| `loader.py` | 从 `.docx`、`.pdf`、`.txt`、`.md` 提取文本。 |
| `chunker.py` | 按章节线索和长度切分文档。 |
| `indexer.py` | 生成 embedding 并写入 Chroma。 |
| `retriever.py` | 从 Chroma 检索相关 chunk。 |

### `evals/`

| 文件 | 作用 |
| --- | --- |
| `questions.json` | 初始评测问题集，用于人工检查命中章节和答案质量。 |

### `tests/`

| 文件 | 作用 |
| --- | --- |
| `test_classifier.py` | 测试问题分类规则是否符合预期。 |

## 5. 工作流详解

### 5.1 文档入库工作流

```text
data/raw/ 多个文档
  ↓ loader.py
按文件格式提取文本
  ↓ chunker.py
按章节线索和长度切块
  ↓ embeddings.py
生成向量
  ↓ indexer.py
写入 Chroma
```

入库输出不是一个“海量数据集”，而是一个小型、可增量更新的本地知识库。第一阶段建议只放 TS 23.501 的一个主文件；如果同一标准存在 Word、PDF、补充文本等多个文件，也可以一起放在 `data/raw/`。系统会写入同一个 Chroma collection，但问答时不会盲目假设每个问题都需要全库联立检索。

### 5.2 问答工作流

```text
用户问题
  ↓ Classifier Node
问题类型：definition / architecture / section_lookup / comparison / procedure / out_of_scope
  ↓ Document Router Node
判断是否只检索部分文档
  ↓ Retriever Node
构造检索 query，召回 top_k 个标准片段
  ↓ Answer Node
把问题、问题类型、检索上下文放入 Prompt
  ↓ Verifier Node
检查上下文是否足够，提醒知识边界
  ↓
最终回答
```

### 5.3 UI Demo 工作流

```text
启动 Streamlit
  ↓
Step 1: 模型配置
  ├─ API 接入：填写 Base URL、API Key、对话模型、Embedding 方式
  └─ 本地模型：填写 Ollama 地址、本地对话模型、本地 Embedding 模型
  ↓
Step 2: 多会话聊天
  ├─ 左侧会话边栏：新建会话、切换会话、重新配置模型
  ├─ 中间聊天区：展示当前会话历史
  └─ 底部输入框：支持连续追问
```

UI 配置只保存在当前 Streamlit 会话状态中，不会自动写入 `.env` 或 `config.yaml`。

## 6. 节点功能说明

### Classifier Node

文件：`src/standard_assistant/nodes/classifier.py`

第一阶段使用规则分类，成本为 0，也便于理解。规则包括：

- 包含“是什么 / define / what is” → `definition`
- 包含“架构 / 关系 / interface / reference point” → `architecture`
- 包含“哪一章 / section / clause” → `section_lookup`
- 包含“区别 / compare / vs” → `comparison`
- 包含“流程 / procedure / steps” → `procedure`

### Retriever Node

文件：`src/standard_assistant/nodes/retriever_node.py`

根据问题类型做轻量查询增强。例如：

- `section_lookup` 更强调 `section clause title`
- `architecture` 更强调 `architecture function interface`
- `procedure` 会追加提示：TS 23.501 主要覆盖架构原则，详细流程可能需要 TS 23.502

### Document Router Node

文件：`src/standard_assistant/nodes/document_router.py`

多文件知识库不能总是无脑联立检索。当前阶段使用低成本规则路由：

- 如果问题中出现文件名、标准号或文档 ID，例如 `23.501`、`23501`、`TS_23_501`，则只检索匹配文件。
- 如果问题没有明确指定文档，则在当前知识库全部文档中检索。
- 如果向量库中没有文档，则返回空范围。

这种策略适合阶段 1A，因为它不增加额外 LLM 调用费用，也容易解释和调试。后续阶段可以升级为“先检索文档摘要/目录，再选择候选文档”的语义路由。

### Answer Node

文件：`src/standard_assistant/nodes/answer_node.py`

把检索结果组织成上下文，并要求模型：

- 只能基于上下文回答；
- 必须给出引用依据；
- 不确定时说明“当前 TS 23.501 知识库依据不足”；
- 区分 TS 23.501 中的架构原则和 TS 23.502 中的详细流程。

### Verifier Node

文件：`src/standard_assistant/nodes/verifier.py`

第一阶段做轻量校验：

- 如果检索上下文过短，标记为低置信；
- 如果问题类型是流程类，提醒详细步骤可能超出 TS 23.501；
- 如果没有检索结果，直接拒答。

## 7. 安装

建议使用 Python 3.11 或更新版本。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

复制环境变量模板：

```bash
copy .env.example .env
```

如果使用 API 模式，也可以在 `.env` 中填入默认值：

```text
API_BASE_URL=https://api.openai.com/v1
API_KEY=sk-...
```

## 8. 准备知识库

把 3GPP TS 23.501 文档放到：

```text
data/raw/TS_23_501.docx
```

然后执行：

```bash
python -m standard_assistant.main ingest
```

`ingest` 会扫描 `data/raw/` 下所有支持格式文件，而不是只读取固定文件名。因此以下形式都可以：

```text
data/raw/
  TS_23_501.docx
```

或：

```text
data/raw/
  TS_23_501.docx
  TS_23_501_appendix_notes.md
```

如果放入多个文件，它们会进入同一个向量集合，但问答时会先判断检索范围：

```text
问题明确指定文档
  → 只检索匹配文档

问题未指定文档
  → 全部文档作为候选范围
  → 从全库召回 top_k 个最相关 chunk
```

因此，多文件入库不等于每次回答都必须把所有文件内容一起塞给模型。最终进入模型上下文的只有检索命中的少量片段。

## 8.1 当前多文件检索机制评估

### 原始全库检索的优点

- 实现简单；
- 适合只有一份 TS 23.501 的阶段 1A；
- 用户不需要先选择文档；
- 可以自动发现跨文件相关内容。

### 原始全库检索的风险

- 文件增多后，相关性相近的片段可能来自错误文档；
- 如果多个 Release 或多个标准同时存在，答案可能混用来源；
- 对“只问 TS 23.501 某章节”的问题，全库检索会带来噪声；
- 对版本对比问题，简单 top_k 可能无法保证每个版本都被检索到。

### 当前改进

当前版本新增 `Document Router Node`，先判断问题是否明确指向某个文档：

- 明确指向：做单文件或部分文件检索；
- 没有指向：做全库候选检索；
- 输出中会打印 `Document scope`、`Scope files` 和 `Scope reason`，方便排查。

### 后续可升级方向

- 给每个文档建立摘要和目录索引；
- 先检索文档级索引，再检索 chunk 级索引；
- 对版本对比类问题强制检索两个版本；
- 对 TS 23.501 / TS 23.502 / TS 29 系列建立标准号路由；
- 在 UI 中允许用户手动选择检索范围。

如果源码包无法被 Python 找到，可以先设置：

```bash
set PYTHONPATH=src
```

PowerShell：

```powershell
$env:PYTHONPATH="src"
```

## 9. 提问

```bash
python -m standard_assistant.main ask "AMF 是什么？"
```

或：

```bash
python -m standard_assistant.main ask "AMF 和 SMF 的关系是什么？"
```

## 9.1 启动 UI Demo

本项目提供 Streamlit 本地 Demo：

```bash
streamlit run app/streamlit_app.py
```

打开后先进入模型配置页：

- API 接入：填写 API Base URL、API Key、对话模型；Embedding 可选 API 或本地。
- 本地模型：填写 Ollama Base URL、本地对话模型、本地 Embedding 模型。

配置完成后进入聊天页：

- 左侧支持新建会话和切换会话；
- 左侧支持用当前模型配置重建知识库索引；
- 中间展示当前会话历史；
- 底部输入框支持连续追问；
- 每轮回答会展示问题类型、检索范围和候选文件。

## 10. 切换 API / 本地模型

在 `config.yaml` 中修改：

```yaml
runtime:
  provider: api
  embedding_provider: api
```

或：

```yaml
runtime:
  provider: local
```

### API 模式

需要 `.env` 中存在：

```text
API_BASE_URL=https://api.openai.com/v1
API_KEY=...
```

### 本地模式

需要先安装并启动 Ollama，然后拉取模型：

```bash
ollama pull qwen2.5:7b
```

embedding 默认使用 sentence-transformers 模型，首次运行会下载模型。若希望完全离线，需要提前缓存该模型。

## 11. 阶段 1A 的边界

当前阶段只承诺回答已入库文档覆盖范围内的问题。当前建议入库 TS 23.501 和 TS 23.502。以下问题可能无法完整回答：

- 超出 TS 23.501 / TS 23.502 的详细 NAS/NGAP 字段级细节；
- TS 29 系列 SBI API 字段；
- 具体厂商实现；
- 内部设计规范；
- 不同 Release 的差异分析。

这些内容可以作为阶段 1B / 阶段 2 扩展。

## 11.1 Phase 1 当前更新：Agent / LLM Harness 与检索优化

当前版本已经从阶段 1A 的“轻量 RAG Demo”推进到 Phase 1 的工程化版本。核心变化不是引入复杂多 Agent，而是先把 Agent / LLM 运行过程收束到一个可复用、可观测的 runtime harness 中，并同步增强检索链路。

### Agent / LLM Runtime Harness

新增文件：

```text
src/standard_assistant/harness.py
```

`AssistantHarness` 是当前 Agent 的统一运行外壳，负责：

- 构建 LLM Provider、Embedding Provider 和 Chroma Retriever；
- 统一编排 `classify → route_documents → retrieve → verify_context → generate_answer`；
- 记录每个节点的输入摘要、输出摘要、耗时、状态和错误；
- 记录 LLM 调用信息，包括 provider、model、system/user prompt 字符数、response 字符数和耗时；
- 为 CLI、Streamlit、eval runner 提供同一套运行入口，避免多个入口各自拼装流程。

当前保留两个主要入口：

```python
AssistantHarness.retrieve(question)
AssistantHarness.run(question, history=None)
```

二者区别：

- `retrieve()` 只执行分类、文档路由和检索，不调用 LLM，适合调试检索、评测召回和 UI 预览依据；
- `run()` 执行完整 Agent / LLM 问答链路，返回最终答案、检索片段、warning、trace 和 LLM call 记录。

`StandardAssistantAgent` 现在是 `AssistantHarness` 的薄封装，旧的 `agent.ask(...)` 用法仍然可用。

### CLI Trace

命令行问答新增 `--trace` 参数：

```bash
python -m standard_assistant.main ask "AMF 是什么？" --trace
```

输出中会额外包含：

- run id；
- provider 和 model；
- 每个 harness step 的耗时；
- 检索 query 和命中的 chunk 摘要；
- LLM prompt / response 字符数；
- 运行错误信息。

这使得一次回答可以被还原成一条清晰的运行轨迹，便于定位问题发生在分类、路由、检索、上下文校验还是 LLM 生成阶段。

### Phase 1 RAG 检索优化

当前检索链路也做了 Phase 1 优化：

- `chunker.py` 从按页字符切分升级为章节感知切分；
- chunk metadata 新增 `page_start`、`page_end`、`section_index` 等字段；
- `retriever_node.py` 会为标准号和章节号生成检索别名，例如 `TS 23.501`、`TS_23_501`、`23501`、`section 6.2.1`；
- `retriever.py` 会先 over-fetch，再结合章节号、NF 缩写和元数据进行轻量重排；
- `indexer.py` 在重新入库同一个源文件前会删除旧 chunk，避免新旧切分策略混在同一个 Chroma collection 中。

由于 chunk id 和切分策略已经变化，升级后建议重新入库：

```bash
python -m standard_assistant.main ingest
```

如果使用 PowerShell 且源码包无法找到，可以先设置：

```powershell
$env:PYTHONPATH="src"
python -m standard_assistant.main ingest
```

### Eval Runner

原本容易被误解为 runtime harness 的评测脚本已明确为 eval runner：

```text
scripts/eval_runner.py
```

运行分类和路由基线：

```bash
python scripts/eval_runner.py --skip-retrieval
```

运行包含检索的评测：

```bash
python scripts/eval_runner.py
```

`eval_runner.py` 会复用 `AssistantHarness.retrieve()`，因此评测时使用的分类、路由和检索路径与实际 Agent 运行路径一致。

## 12. 后续演进路线

### 阶段 1B：增强 RAG

- 更精细的章节树解析；
- 查询改写；
- 混合检索；
- 答案自检；
- 评测脚本；
- Streamlit 简单界面。

### 阶段 2：LangGraph 工作流

把当前函数节点迁移为图节点：

```text
classify → retrieve → answer → verify → final
```

并加入：

- 多文档路由；
- TS 23.501 / 23.502 / 23.503 分流；
- 缺少信息时反问；
- 标准问答、版本对比、测试用例生成三条工作流。

### 阶段 3：专业标准助手

- 多 Release 对比；
- 流程图生成；
- 测试用例生成；
- 设计文档一致性检查；
- 标准条款引用报告导出。
