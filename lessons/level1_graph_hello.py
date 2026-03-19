"""
=============================================================
Level 1: Graph API 基础 —— 你的第一个图工作流
=============================================================

核心概念：
  1. StateGraph  —— 用来构建"图"的工厂
  2. State       —— 图中所有节点共享的数据字典（TypedDict）
  3. Node        —— 图中的处理节点（一个普通函数）
  4. Edge        —— 节点之间的连线（数据流向）
  5. START / END —— 图的入口和出口

类比理解：
  把 Graph API 想象成一条流水线：
  ┌───────┐     ┌──────────┐     ┌──────────┐
  │ START  │──→ │ 节点A     │──→ │ 节点B     │──→ END
  └───────┘     │(处理数据) │     │(处理数据) │
                └──────────┘     └──────────┘
  State 就是流水线上的"托盘"，每个节点拿到托盘、加工数据、放回去。
"""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# ── Step 1: 定义 State（共享数据结构）──────────────────────
# 所有节点都能读写这个字典
class GreetingState(TypedDict):
    name: str           # 用户名
    greeting: str       # 最终生成的问候语
    is_vip: bool        # 是否 VIP 用户


# ── Step 2: 定义节点函数 ──────────────────────────────────
# 每个节点接收完整 state，返回需要更新的字段

def welcome_node(state: GreetingState) -> dict:
    """节点 A：生成欢迎词"""
    name = state["name"]
    prefix = "尊贵的" if state.get("is_vip") else ""
    greeting = f"你好，{prefix}{name}！欢迎来到 LangGraph 的世界！"
    print(f"  [welcome_node] 生成问候: {greeting}")
    return {"greeting": greeting}


def enhance_node(state: GreetingState) -> dict:
    """节点 B：增强问候语"""
    enhanced = state["greeting"] + " 🎉 祝你学习愉快！"
    print(f"  [enhance_node] 增强问候: {enhanced}")
    return {"greeting": enhanced}


# ── Step 3: 构建图 ────────────────────────────────────────

workflow = StateGraph(GreetingState)

# 添加节点（名字 → 函数）
workflow.add_node("welcome", welcome_node)
workflow.add_node("enhance", enhance_node)

# 添加边（定义执行顺序）
workflow.add_edge(START, "welcome")      # 入口 → welcome
workflow.add_edge("welcome", "enhance")  # welcome → enhance
workflow.add_edge("enhance", END)        # enhance → 出口

# 编译成可执行的 app
app = workflow.compile()


# ── Step 4: 运行！ ────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Level 1: Graph API 基础 —— Hello World")
    print("=" * 60)

    # 示例 1：普通用户
    print("\n--- 示例 1: 普通用户 ---")
    result = app.invoke({"name": "小明", "is_vip": False})
    print(f"  最终结果: {result['greeting']}")

    # 示例 2：VIP 用户
    print("\n--- 示例 2: VIP 用户 ---")
    result = app.invoke({"name": "张总", "is_vip": True})
    print(f"  最终结果: {result['greeting']}")

    print("\n" + "=" * 60)
    print("✅ 恭喜！你已经掌握了 Graph API 的基本用法！")
    print()
    print("知识点回顾：")
    print("  1. TypedDict 定义 State（共享数据）")
    print("  2. 普通函数作为 Node（接收 state，返回更新）")
    print("  3. add_node() 注册节点")
    print("  4. add_edge() 连接节点")
    print("  5. compile() 编译，invoke() 运行")
    print("=" * 60)
