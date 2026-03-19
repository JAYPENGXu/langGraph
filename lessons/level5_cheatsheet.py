"""
=============================================================
Level 5: 速查手册 —— Graph API vs Functional API 完整对比
=============================================================
运行这个文件可以看到完整的对比总结。
同时这个文件本身就是一份可运行的代码参考。
"""

from typing import TypedDict, Annotated, Literal
import operator
from langgraph.graph import StateGraph, START, END
from langgraph.func import entrypoint, task


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  同一个需求，分别用两种 API 实现，方便对比
#  需求：数据处理管道 → 清洗 → 转换 → 验证 → 输出
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


# ── 方式一：Graph API 实现 ────────────────────────────────

class PipelineState(TypedDict):
    raw_data: list[int]
    cleaned: list[int]
    transformed: list[int]
    is_valid: bool
    output: str

def graph_clean(state: PipelineState) -> dict:
    cleaned = [x for x in state["raw_data"] if x >= 0]
    return {"cleaned": cleaned}

def graph_transform(state: PipelineState) -> dict:
    transformed = [x * 2 for x in state["cleaned"]]
    return {"transformed": transformed}

def graph_validate(state: PipelineState) -> dict:
    is_valid = len(state["transformed"]) > 0
    return {"is_valid": is_valid}

def graph_output(state: PipelineState) -> dict:
    if state["is_valid"]:
        return {"output": f"处理成功: {state['transformed']}"}
    return {"output": "处理失败: 无有效数据"}

graph_pipeline = StateGraph(PipelineState)
graph_pipeline.add_node("clean", graph_clean)
graph_pipeline.add_node("transform", graph_transform)
graph_pipeline.add_node("validate", graph_validate)
graph_pipeline.add_node("output", graph_output)
graph_pipeline.add_edge(START, "clean")
graph_pipeline.add_edge("clean", "transform")
graph_pipeline.add_edge("transform", "validate")
graph_pipeline.add_edge("validate", "output")
graph_pipeline.add_edge("output", END)
graph_app = graph_pipeline.compile()


# ── 方式二：Functional API 实现 ───────────────────────────

@task
def func_clean(data: list[int]) -> list[int]:
    return [x for x in data if x >= 0]

@task
def func_transform(data: list[int]) -> list[int]:
    return [x * 2 for x in data]

@task
def func_validate(data: list[int]) -> bool:
    return len(data) > 0

@entrypoint()
def func_pipeline(raw_data: list[int]) -> str:
    cleaned = func_clean(raw_data).result()
    transformed = func_transform(cleaned).result()
    is_valid = func_validate(transformed).result()
    if is_valid:
        return f"处理成功: {transformed}"
    return "处理失败: 无有效数据"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    test_data = [3, -1, 7, -2, 5, 0]

    print("=" * 60)
    print("同一需求，两种 API 实现对比")
    print(f"输入数据: {test_data}")
    print("=" * 60)

    print("\n--- Graph API 结果 ---")
    r1 = graph_app.invoke({"raw_data": test_data})
    print(f"  {r1['output']}")

    print("\n--- Functional API 结果 ---")
    r2 = func_pipeline.invoke(test_data)
    print(f"  {r2}")

    print("\n" + "=" * 60)
    print("""
╔══════════════════════════════════════════════════════════╗
║           LangGraph 两种 API 速查对比表                   ║
╠══════════════════════════════════════════════════════════╣
║                                                          ║
║  ┌─────────────┬──────────────┬──────────────┐           ║
║  │    特性       │  Graph API   │ Functional   │           ║
║  ├─────────────┼──────────────┼──────────────┤           ║
║  │ 编程风格     │ 声明式(画图)  │ 命令式(写代码)│           ║
║  │ 状态管理     │ TypedDict共享 │ 函数参数传递  │           ║
║  │ 条件分支     │ conditional_ │ if/else      │           ║
║  │              │ edges()      │              │           ║
║  │ 并行执行     │ 多边同出      │ 手动管理     │           ║
║  │ 代码量       │ 较多          │ 较少         │           ║
║  │ 可视化       │ 天然支持      │ 不直接支持   │           ║
║  │ 学习曲线     │ 中等          │ 低           │           ║
║  │ 适合场景     │ 复杂多分支    │ 简单线性     │           ║
║  └─────────────┴──────────────┴──────────────┘           ║
║                                                          ║
║  核心组件速查：                                            ║
║                                                          ║
║  【Graph API】                                            ║
║    StateGraph(MyState)         创建图                     ║
║    .add_node("name", func)     添加节点                   ║
║    .add_edge(A, B)             添加边                     ║
║    .add_conditional_edges()    条件分支                    ║
║    .compile()                  编译为可执行                ║
║    app.invoke(initial_state)   运行                       ║
║                                                          ║
║  【Functional API】                                       ║
║    @task                       定义任务                    ║
║    @entrypoint()               定义入口                    ║
║    task_func(arg).result()     调用并获取结果              ║
║    workflow.invoke(input)      运行                       ║
║                                                          ║
║  【混合使用】                                              ║
║    Graph 节点中:                                          ║
║      result = func_workflow.invoke(data)                 ║
║    Functional 中调用 Graph:                               ║
║      result = graph_app.invoke(state)                    ║
║                                                          ║
║  【选择指南】                                              ║
║    问自己：                                               ║
║    1. 有多个条件分支？        → Graph API                 ║
║    2. 需要并行+汇聚？        → Graph API                 ║
║    3. 团队协作要可视化？      → Graph API                 ║
║    4. 流程简单线性？          → Functional API            ║
║    5. 快速原型验证？          → Functional API            ║
║    6. 改造现有代码？          → Functional API            ║
║    7. 既有复杂又有简单？      → 混合使用！                ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
""")

    print("=" * 60)
    print("🎓 学习路径回顾")
    print("=" * 60)
    print("""
  Level 1 ─ Graph API 基础
    ✅ StateGraph, Node, Edge, START/END, compile, invoke

  Level 2 ─ Functional API 基础
    ✅ @task, @entrypoint, .result(), 普通控制流

  Level 3 ─ Graph API 进阶
    ✅ conditional_edges, Annotated+operator.add, 条件路由

  Level 4 ─ 混合实战
    ✅ Graph 做主控 + Functional 做子任务，两者协同

  Level 5 ─ 速查手册（本文件）
    ✅ 同一需求双实现对比 + 完整速查表

  📚 下一步学习建议：
    - 持久化 (Checkpointer): 让工作流可暂停/恢复
    - 人工审核 (Human-in-the-loop): interrupt() 暂停等人确认
    - 流式输出 (Streaming): .stream() 逐步获取结果
    - LangGraph Platform: 部署为 API 服务
""")
