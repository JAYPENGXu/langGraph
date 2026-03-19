---
name: RAG tutorial project
overview: 在现有 LangGraph + LanceDB 项目（level6）基础上，创建 Level 7 教学项目，从零讲解 RAG 概念并实现完整的 RAG 系统：用 sentence-transformers 做真实 Embedding + LanceDB 做向量检索 + OpenAI 兼容 API（DeepSeek 等）做 LLM 生成。
todos:
  - id: deps
    content: 安装新依赖：sentence-transformers, openai, python-dotenv
    status: completed
  - id: env
    content: 创建 .env 模板文件（API Key / Base URL / Model 配置）
    status: completed
  - id: level7
    content: 创建 level7_rag.py：完整 RAG 系统 + 零基础教学注释
    status: completed
  - id: run
    content: 运行验证 RAG 效果
    status: completed
isProject: false
---

# Level 7: RAG 从零到实战

## 一、什么是 RAG？（概念讲解，写在文件注释中）

RAG = Retrieval-Augmented Generation（检索增强生成），核心思想：

```
用户提问 → 先从知识库检索相关文档 → 把文档 + 问题一起喂给 LLM → LLM 基于文档生成回答
```

```mermaid
flowchart LR
    Q[用户提问] --> Embed[Embedding模型]
    Embed --> Search[LanceDB向量搜索]
    Search --> Context[检索到的文档]
    Context --> Prompt[构造Prompt]
    Q --> Prompt
    Prompt --> LLM[大语言模型]
    LLM --> Answer[生成回答]
```



对比当前 level6 项目的差距：

- **level6 现状**：搜索后只是"罗列搜索结果"，`generate_answer_node` 仅做格式化拼接
- **RAG 升级后**：搜索后把结果作为"上下文"交给 LLM，让 LLM **理解并总结**出自然语言回答

RAG 的三大核心组件：


| 组件        | level6 现状           | level7 升级                    |
| --------- | ------------------- | ---------------------------- |
| Embedding | MD5 伪向量（无语义）        | sentence-transformers 真实语义向量 |
| 检索        | LanceDB search (已有) | 保持不变，但搜索质量大幅提升               |
| 生成        | 拼接字符串               | LLM 根据检索结果生成自然语言回答           |


## 二、技术选型

- **Embedding**: `sentence-transformers` 的 `all-MiniLM-L6-v2` 模型（384 维，约 80MB，免费本地运行）
- **向量库**: LanceDB（已有）
- **LLM**: OpenAI 兼容 API（用户自行配置 base_url 和 model，支持 DeepSeek / 通义千问等）
- **编排**: LangGraph Graph API（已有）

## 三、文件结构

- `lessons/level7_rag.py` — 主文件，完整 RAG 系统 + 详细中文注释教学
- `.env` — 存放 API Key 和配置（已在 .gitignore 中）
- `requirements.txt` — 新增依赖

## 四、实现计划

### Step 1: 安装依赖

新增到 `requirements.txt`：

- `sentence-transformers` — 本地 Embedding 模型
- `openai` — OpenAI 兼容 API 客户端
- `python-dotenv` — 读取 .env 配置

### Step 2: 创建 `.env` 模板

```
OPENAI_API_KEY=sk-xxx
OPENAI_BASE_URL=https://api.deepseek.com/v1
OPENAI_MODEL=deepseek-chat
```

用户需要根据自己的服务商填写。

### Step 3: 创建 `level7_rag.py`

文件结构（约 350-400 行）：

**Part A: RAG 概念讲解**（文件顶部大段注释，零基础教学）

**Part B: 工具层**

- `EmbeddingModel` 类：封装 sentence-transformers，提供 `embed_text()` 和 `embed_texts()` 方法
- `LLMClient` 类：封装 OpenAI 兼容 API，提供 `chat()` 方法
- LanceDB 操作函数（从 level6 复用改造）

**Part C: State 定义**

- 在 level6 基础上增加 `llm_answer` 字段

**Part D: Graph 节点**（核心 RAG 流程）

- `ingest_node`: 文档入库（用真实 Embedding）
- `retrieve_node`: 向量检索（用真实 Embedding 搜索）
- `generate_node`: **RAG 核心** — 构造 prompt + 调用 LLM 生成回答
- `format_output_node`: 格式化最终输出

**Part E: 构建 Graph**

```mermaid
flowchart TD
    Start([START]) --> Router{意图路由}
    Router -->|ask| Retrieve[retrieve_node]
    Router -->|add| Ingest[ingest_node]
    Retrieve --> Generate[generate_node]
    Generate --> Format[format_output_node]
    Ingest --> Format
    Format --> End([END])
```



**Part F: 运行演示**

1. 批量入库 8 条知识文档（使用真实 Embedding）
2. 提问 3-4 个问题，展示 RAG 效果
3. 对比"有 RAG"和"无 RAG"的回答差异

### Step 4: 关键代码设计

**RAG 核心 — generate_node 的 Prompt 构造**：

```python
def generate_node(state):
    context = "\n\n".join([
        f"[{i+1}] {r['title']}\n{r['content']}"
        for i, r in enumerate(state["search_results"])
    ])

    prompt = f"""基于以下参考资料回答用户的问题。
如果参考资料中没有相关信息，请如实说明。

参考资料：
{context}

用户问题：{state['query']}

请给出详细、准确的回答："""

    answer = llm.chat(prompt)
    return {"llm_answer": answer, ...}
```

这就是 RAG 最核心的部分 — 把检索结果塞进 Prompt。

### Step 5: 运行验证

运行脚本，观察：

1. Embedding 模型首次加载（自动下载约 80MB）
2. 文档入库时的真实向量生成
3. 搜索结果的语义相关性（vs level6 的随机结果）
4. LLM 生成的自然语言回答（vs level6 的拼接字符串）

