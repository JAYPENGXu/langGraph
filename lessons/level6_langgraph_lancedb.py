"""
=============================================================
Level 6: LangGraph Graph API + LanceDB 综合实战
=============================================================

实战项目：智能知识库管理系统 (Knowledge Base Manager)

场景描述：
  一个企业知识库系统，用户可以：
  1. 添加知识条目（文档入库）
  2. 搜索相关知识（语义检索）
  3. 更新/删除知识条目
  4. 智能问答（根据搜索结果生成答案）

系统架构（Graph API 调度）：

  用户请求 -> 意图识别(条件分支)
               |
               +-> "add"    -> 生成向量 -> 存入LanceDB
               +-> "search" -> 生成向量 -> 搜索LanceDB -> 生成回答
               +-> "update" -> 更新LanceDB
               +-> "delete" -> 从LanceDB删除
               +-> "stats"  -> 统计信息
               |
               v
            格式化输出

学习要点：
  1. Graph API 做复杂多分支路由
  2. LanceDB 做向量存储和语义搜索
  3. 模拟 embedding（用哈希向量代替真实模型，无需API Key）
  4. Annotated + operator.add 做日志追加
  5. 完整的 CRUD 操作通过 Graph 节点编排
"""

import operator
import hashlib
import shutil
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END

import lancedb
import numpy as np


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part A: 工具层 -- LanceDB 操作 + 模拟 Embedding
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

VECTOR_DIM = 64
DB_PATH = "/home/xpeng/langgraph/kb_lancedb"
TABLE_NAME = "knowledge_base"


def text_to_vector(text: str) -> list[float]:
    """
    模拟 embedding：把文本转成固定维度向量。
    真实项目中这里会调用 OpenAI / Sentence-Transformers 等模型。
    这里用 MD5 哈希 + 扩展的方式生成伪向量，保证相同文本 -> 相同向量。
    """
    h = hashlib.md5(text.encode()).hexdigest()
    seed = int(h, 16) % (2**32)
    rng = np.random.RandomState(seed)
    return rng.rand(VECTOR_DIM).astype(np.float32).tolist()


def get_db_table():
    """获取知识库表（不存在返回 None）"""
    db = lancedb.connect(DB_PATH)
    try:
        return db.open_table(TABLE_NAME)
    except Exception:
        return None


def ensure_db_table(initial_data=None):
    """确保表存在，必要时创建"""
    existing = get_db_table()
    if existing is not None:
        return existing
    db = lancedb.connect(DB_PATH)
    if initial_data:
        return db.create_table(TABLE_NAME, initial_data)
    import pyarrow as pa
    schema = pa.schema([
        pa.field("vector", pa.list_(pa.float32(), list_size=VECTOR_DIM)),
        pa.field("doc_id", pa.string()),
        pa.field("title", pa.string()),
        pa.field("content", pa.string()),
        pa.field("category", pa.string()),
    ])
    return db.create_table(TABLE_NAME, schema=schema)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part B: State 定义
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class KBState(TypedDict):
    action: str          # "add" | "search" | "update" | "delete" | "stats"
    query: str           # 搜索查询 或 内容文本
    doc_id: str          # 文档ID（用于更新/删除）
    title: str           # 文档标题
    category: str        # 文档分类
    top_k: int           # 搜索返回数量

    query_vector: list[float]
    search_results: list[dict]

    response: str
    logs: Annotated[list[str], operator.add]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part C: Graph 节点
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def intent_router(state: KBState) -> dict:
    """意图识别节点"""
    action = state.get("action", "stats")
    print(f"  [router] 识别意图: {action}")
    return {"logs": [f"意图识别: {action}"]}


def route_by_action(state: KBState) -> Literal[
    "add_doc", "search_docs", "update_doc", "delete_doc", "get_stats"
]:
    """条件路由函数"""
    mapping = {
        "add": "add_doc",
        "search": "search_docs",
        "update": "update_doc",
        "delete": "delete_doc",
        "stats": "get_stats",
    }
    return mapping.get(state["action"], "get_stats")


def add_doc_node(state: KBState) -> dict:
    """添加文档：生成向量 -> 存入 LanceDB"""
    content = state["query"]
    title = state.get("title", "未命名")
    category = state.get("category", "通用")
    doc_id = state.get("doc_id") or f"doc_{hashlib.md5(content.encode()).hexdigest()[:8]}"

    vector = text_to_vector(content)
    record = {
        "vector": vector,
        "doc_id": doc_id,
        "title": title,
        "content": content,
        "category": category,
    }

    table = get_db_table()
    if table is None:
        ensure_db_table([record])
    else:
        table.add([record])

    count = get_db_table().count_rows()
    print(f"  [add_doc] 添加 '{title}' (ID: {doc_id})，总数: {count}")

    return {
        "response": (
            f"文档添加成功！\n"
            f"  标题: {title}\n"
            f"  ID: {doc_id}\n"
            f"  分类: {category}\n"
            f"  知识库总条目: {count}"
        ),
        "logs": [f"添加文档: {title} ({doc_id})"],
    }


def search_docs_node(state: KBState) -> dict:
    """搜索文档：生成查询向量 -> LanceDB 语义搜索"""
    query = state["query"]
    top_k = state.get("top_k") or 3
    category_filter = state.get("category", "")

    query_vector = text_to_vector(query)
    table = get_db_table()

    if table is None or table.count_rows() == 0:
        print("  [search] 知识库为空")
        return {
            "query_vector": query_vector,
            "search_results": [],
            "response": "知识库为空，请先添加文档！",
            "logs": ["搜索: 知识库为空"],
        }

    search_q = table.search(query_vector).limit(top_k)
    if category_filter:
        search_q = search_q.where(f"category = '{category_filter}'")

    results_df = search_q.to_pandas()

    search_results = []
    for _, row in results_df.iterrows():
        search_results.append({
            "doc_id": row["doc_id"],
            "title": row["title"],
            "content": row["content"],
            "category": row["category"],
            "distance": float(row["_distance"]),
        })

    print(f"  [search] 查询 '{query}'，找到 {len(search_results)} 条")
    return {
        "query_vector": query_vector,
        "search_results": search_results,
        "logs": [f"搜索: '{query}' -> {len(search_results)} 条"],
    }


def generate_answer_node(state: KBState) -> dict:
    """根据搜索结果生成回答"""
    results = state.get("search_results", [])
    query = state["query"]

    if not results:
        response = f"未找到与 '{query}' 相关的知识。建议添加相关文档后重试。"
    else:
        lines = [f"针对您的查询「{query}」，找到以下相关知识：\n"]
        for i, r in enumerate(results, 1):
            similarity = 100 * np.exp(-r["distance"] * 3 / VECTOR_DIM)
            content_preview = r["content"][:80]
            if len(r["content"]) > 80:
                content_preview += "..."
            lines.append(
                f"  [{i}] {r['title']} (相似度: {similarity:.0f}%)\n"
                f"      分类: {r['category']}\n"
                f"      内容: {content_preview}"
            )
        lines.append(f"\n共找到 {len(results)} 条相关知识条目。")
        response = "\n".join(lines)

    print(f"  [answer] 生成回答")
    return {"response": response, "logs": ["生成回答"]}


def update_doc_node(state: KBState) -> dict:
    """更新文档"""
    doc_id = state["doc_id"]
    new_content = state.get("query", "")
    new_title = state.get("title", "")

    table = get_db_table()
    if table is None:
        return {
            "response": f"知识库为空，无法更新文档 {doc_id}",
            "logs": ["更新失败: 知识库为空"],
        }

    updates = {}
    if new_title:
        updates["title"] = new_title

    if updates:
        table.update(where=f"doc_id = '{doc_id}'", values=updates)

    print(f"  [update] 更新文档 {doc_id}")
    return {
        "response": f"文档 {doc_id} 更新成功！\n  更新字段: {', '.join(updates.keys())}",
        "logs": [f"更新文档: {doc_id}"],
    }


def delete_doc_node(state: KBState) -> dict:
    """删除文档"""
    doc_id = state["doc_id"]

    table = get_db_table()
    if table is None:
        return {
            "response": f"知识库为空，无法删除",
            "logs": ["删除失败: 知识库为空"],
        }

    before = table.count_rows()
    table.delete(f"doc_id = '{doc_id}'")
    after = get_db_table().count_rows()

    deleted = before - after
    print(f"  [delete] 删除文档 {doc_id}，共 {deleted} 条")
    return {
        "response": f"删除完成！\n  文档ID: {doc_id}\n  删除条数: {deleted}\n  剩余条目: {after}",
        "logs": [f"删除文档: {doc_id} ({deleted}条)"],
    }


def get_stats_node(state: KBState) -> dict:
    """统计信息"""
    table = get_db_table()

    if table is None or table.count_rows() == 0:
        stats = "知识库状态：空（尚未添加任何文档）"
    else:
        df = table.to_pandas()
        total = len(df)
        categories = df["category"].value_counts().to_dict()
        cat_lines = [f"    {cat}: {cnt} 条" for cat, cnt in categories.items()]
        stats = (
            f"知识库统计信息：\n"
            f"  总条目数: {total}\n"
            f"  向量维度: {VECTOR_DIM}\n"
            f"  分类分布:\n" + "\n".join(cat_lines)
        )

    print(f"  [stats] 生成统计")
    return {"response": stats, "logs": ["查看统计信息"]}


def format_output_node(state: KBState) -> dict:
    """格式化输出"""
    return {"logs": ["处理完毕"]}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part D: 构建 Graph
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

workflow = StateGraph(KBState)

workflow.add_node("router", intent_router)
workflow.add_node("add_doc", add_doc_node)
workflow.add_node("search_docs", search_docs_node)
workflow.add_node("generate_answer", generate_answer_node)
workflow.add_node("update_doc", update_doc_node)
workflow.add_node("delete_doc", delete_doc_node)
workflow.add_node("get_stats", get_stats_node)
workflow.add_node("format_output", format_output_node)

workflow.add_edge(START, "router")
workflow.add_conditional_edges("router", route_by_action)

# 搜索是两步流水线: 搜索 -> 生成回答
workflow.add_edge("search_docs", "generate_answer")

# 所有路径汇聚
workflow.add_edge("add_doc", "format_output")
workflow.add_edge("generate_answer", "format_output")
workflow.add_edge("update_doc", "format_output")
workflow.add_edge("delete_doc", "format_output")
workflow.add_edge("get_stats", "format_output")

workflow.add_edge("format_output", END)

app = workflow.compile()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part E: 实战演练
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def run_action(description, **kwargs):
    """辅助函数：执行操作并打印结果"""
    print(f"\n{'~'*60}")
    print(f"  操作: {description}")
    print(f"{'~'*60}")
    state = {"logs": [], **kwargs}
    result = app.invoke(state)
    print(f"\n  结果:\n{result['response']}")
    print(f"\n  日志: {' -> '.join(result['logs'])}")
    return result


if __name__ == "__main__":
    shutil.rmtree(DB_PATH, ignore_errors=True)

    print("=" * 60)
    print("Level 6: LangGraph + LanceDB 智能知识库管理系统")
    print("=" * 60)

    # -- 1. 批量添加知识 --
    knowledge_items = [
        ("Python 基础语法",
         "Python 使用缩进来定义代码块，支持动态类型。常用数据类型包括 int、float、str、list、dict、tuple、set。",
         "编程"),
        ("Python 函数定义",
         "使用 def 关键字定义函数，支持默认参数、可变参数 *args 和关键字参数 **kwargs。",
         "编程"),
        ("机器学习简介",
         "机器学习是人工智能的一个分支，通过数据训练模型来做预测。主要分为监督学习、无监督学习和强化学习。",
         "AI"),
        ("深度学习框架",
         "PyTorch 和 TensorFlow 是最流行的深度学习框架。PyTorch 以动态计算图著称，TensorFlow 拥有强大的生产部署能力。",
         "AI"),
        ("向量数据库原理",
         "向量数据库专门用于存储和检索高维向量数据。核心操作是相似度搜索，常用距离度量有 L2、余弦相似度等。",
         "数据库"),
        ("LanceDB 使用",
         "LanceDB 是一个嵌入式向量数据库，无需服务端，支持 CRUD 操作和混合搜索。基于 Lance 列式存储格式。",
         "数据库"),
        ("RESTful API 设计",
         "RESTful API 使用 HTTP 方法映射 CRUD 操作：GET 查询、POST 创建、PUT 更新、DELETE 删除。应保持无状态。",
         "后端"),
        ("Docker 容器化",
         "Docker 将应用及其依赖打包成容器，实现环境一致性。Dockerfile 定义镜像构建步骤，docker-compose 管理多容器。",
         "运维"),
    ]

    for title, content, category in knowledge_items:
        run_action(f"添加知识: {title}", action="add", query=content, title=title, category=category)

    # -- 2. 查看统计 --
    run_action("查看知识库统计", action="stats")

    # -- 3. 语义搜索 --
    run_action("搜索: Python 编程", action="search", query="Python 编程入门基础知识", top_k=3)
    run_action("搜索: 向量数据库", action="search", query="什么是向量数据库，怎么做语义搜索", top_k=3)
    run_action("搜索: AI 框架(限定分类)", action="search", query="深度学习用什么框架", top_k=2, category="AI")

    # -- 4. 更新文档 --
    docker_content = "Docker 将应用及其依赖打包成容器，实现环境一致性。Dockerfile 定义镜像构建步骤，docker-compose 管理多容器。"
    docker_id = f"doc_{hashlib.md5(docker_content.encode()).hexdigest()[:8]}"
    run_action("更新: Docker 文档标题", action="update", doc_id=docker_id, title="Docker 与 Kubernetes 容器化")

    # -- 5. 删除文档 --
    rest_content = "RESTful API 使用 HTTP 方法映射 CRUD 操作：GET 查询、POST 创建、PUT 更新、DELETE 删除。应保持无状态。"
    rest_id = f"doc_{hashlib.md5(rest_content.encode()).hexdigest()[:8]}"
    run_action("删除: RESTful API 文档", action="delete", doc_id=rest_id)

    # -- 6. 最终统计 --
    run_action("最终统计", action="stats")

    # -- 清理 --
    shutil.rmtree(DB_PATH, ignore_errors=True)

    print(f"\n{'=' * 60}")
    print("  恭喜！你已经完成了 LangGraph + LanceDB 综合实战！")
    print()
    print("本项目涵盖的知识点：")
    print()
    print("  [LangGraph Graph API]")
    print("    1. StateGraph + 复杂 State 定义")
    print("    2. 5 路条件分支 (add/search/update/delete/stats)")
    print("    3. 搜索的两步流水线 (search -> generate_answer)")
    print("    4. 多路径汇聚到统一输出节点")
    print("    5. Annotated[list, operator.add] 日志追加")
    print()
    print("  [LanceDB]")
    print("    1. connect() 连接 / create_table() 建表")
    print("    2. add() 添加数据")
    print("    3. search().limit().to_pandas() 向量搜索")
    print("    4. search().where() 混合搜索(向量+过滤)")
    print("    5. update() 更新 / delete() 删除")
    print("    6. to_pandas() 全量读取 / count_rows() 计数")
    print()
    print("  [架构设计]")
    print("    Graph API 做请求路由调度（复杂分支）")
    print("    各节点内部直接操作 LanceDB（具体逻辑）")
    print("    模拟 embedding 代替真实模型（无需 API Key）")
    print("=" * 60)
