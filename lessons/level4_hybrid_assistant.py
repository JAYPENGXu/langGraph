"""
=============================================================
Level 4: 综合实战 —— 混合 Graph API + Functional API
=============================================================

实战场景：智能客服工单系统
  ┌─────────────────────────────────────────────┐
  │  Graph API（主控调度）                         │
  │                                              │
  │  接收工单 → 分类(条件分支) ─┬→ 技术问题        │
  │                             ├→ 退款请求        │
  │                             └→ 一般咨询        │
  │        ↓                                     │
  │  各处理节点内部调用 Functional API 做具体逻辑    │
  │        ↓                                     │
  │  汇总回复                                     │
  └─────────────────────────────────────────────┘

核心学习点：
  1. Graph API 做主控（复杂分支调度）
  2. Functional API 做子任务（简单线性逻辑）
  3. 两者混合使用的最佳实践
"""

import operator
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.func import entrypoint, task


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part A: Functional API —— 定义各类子任务
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@task
def extract_keywords(text: str) -> list[str]:
    """从文本中提取关键词"""
    keyword_map = {
        "崩溃": "crash", "报错": "error", "无法登录": "auth",
        "退款": "refund", "退货": "return", "费用": "billing",
        "怎么": "howto", "如何": "howto", "在哪": "where",
    }
    found = []
    for cn, en in keyword_map.items():
        if cn in text:
            found.append(en)
    return found if found else ["general"]


@task
def classify_ticket(keywords: list[str]) -> str:
    """根据关键词分类工单"""
    tech_kw = {"crash", "error", "auth"}
    refund_kw = {"refund", "return", "billing"}
    if tech_kw & set(keywords):
        return "tech"
    elif refund_kw & set(keywords):
        return "refund"
    return "general"


@task
def generate_tech_reply(description: str) -> str:
    """生成技术问题回复"""
    return (
        f"🔧 技术支持回复：\n"
        f"   我们已收到您的技术问题反馈。\n"
        f"   问题描述: {description[:50]}...\n"
        f"   建议步骤:\n"
        f"   1. 请清除缓存并重启应用\n"
        f"   2. 确认系统版本为最新\n"
        f"   3. 如仍有问题，我们将安排工程师跟进"
    )


@task
def generate_refund_reply(description: str) -> str:
    """生成退款处理回复"""
    return (
        f"💰 退款处理回复：\n"
        f"   我们已收到您的退款申请。\n"
        f"   相关描述: {description[:50]}...\n"
        f"   处理方案:\n"
        f"   1. 退款将在 3-5 个工作日内原路返回\n"
        f"   2. 您会收到退款确认邮件\n"
        f"   3. 如有疑问请联系 400-xxx-xxxx"
    )


@task
def generate_general_reply(description: str) -> str:
    """生成一般咨询回复"""
    return (
        f"💬 客服回复：\n"
        f"   感谢您的咨询！\n"
        f"   您的问题: {description[:50]}...\n"
        f"   我们的客服专员将在 24 小时内为您详细解答。\n"
        f"   您也可以查看帮助中心: help.example.com"
    )


# Functional API 子工作流：分类引擎
@entrypoint()
def classification_engine(description: str) -> dict:
    """用 Functional API 做工单分类（线性流程很适合）"""
    keywords = extract_keywords(description).result()
    category = classify_ticket(keywords).result()
    return {"keywords": keywords, "category": category}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part B: Graph API —— 主控调度图
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TicketState(TypedDict):
    ticket_id: str
    customer_name: str
    description: str
    category: str
    keywords: list[str]
    reply: str
    logs: Annotated[list[str], operator.add]


def intake_node(state: TicketState) -> dict:
    """接收工单 + 调用 Functional API 做分类"""
    print(f"  [intake] 接收工单 {state['ticket_id']} from {state['customer_name']}")

    # 在 Graph 节点中调用 Functional API！
    result = classification_engine.invoke(state["description"])

    print(f"  [intake] 分类结果: {result['category']}，关键词: {result['keywords']}")
    return {
        "category": result["category"],
        "keywords": result["keywords"],
        "logs": [f"工单接收，分类为: {result['category']}"],
    }


def route_by_category(state: TicketState) -> Literal["tech_handler", "refund_handler", "general_handler"]:
    """根据分类路由到不同处理器"""
    mapping = {
        "tech": "tech_handler",
        "refund": "refund_handler",
        "general": "general_handler",
    }
    return mapping.get(state["category"], "general_handler")


def tech_handler_node(state: TicketState) -> dict:
    """技术问题处理节点"""
    print(f"  [tech_handler] 处理技术工单")
    reply = generate_tech_reply(state["description"]).result()
    return {"reply": reply, "logs": ["技术问题处理完成"]}


def refund_handler_node(state: TicketState) -> dict:
    """退款处理节点"""
    print(f"  [refund_handler] 处理退款工单")
    reply = generate_refund_reply(state["description"]).result()
    return {"reply": reply, "logs": ["退款申请处理完成"]}


def general_handler_node(state: TicketState) -> dict:
    """一般咨询处理节点"""
    print(f"  [general_handler] 处理一般咨询工单")
    reply = generate_general_reply(state["description"]).result()
    return {"reply": reply, "logs": ["一般咨询回复完成"]}


def summary_node(state: TicketState) -> dict:
    """汇总节点"""
    print(f"  [summary] 汇总工单处理结果")
    return {"logs": [f"工单 {state['ticket_id']} 处理完毕 ✅"]}


# ── 构建图 ────────────────────────────────────────────────

workflow = StateGraph(TicketState)

workflow.add_node("intake", intake_node)
workflow.add_node("tech_handler", tech_handler_node)
workflow.add_node("refund_handler", refund_handler_node)
workflow.add_node("general_handler", general_handler_node)
workflow.add_node("summary", summary_node)

workflow.add_edge(START, "intake")
workflow.add_conditional_edges("intake", route_by_category)
workflow.add_edge("tech_handler", "summary")
workflow.add_edge("refund_handler", "summary")
workflow.add_edge("general_handler", "summary")
workflow.add_edge("summary", END)

app = workflow.compile()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part C: 运行！
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    print("=" * 60)
    print("Level 4: 综合实战 —— 智能客服工单系统")
    print("=" * 60)

    test_tickets = [
        {
            "ticket_id": "TK-1001",
            "customer_name": "王先生",
            "description": "应用崩溃了，打开就报错，无法登录账号",
            "logs": [],
        },
        {
            "ticket_id": "TK-1002",
            "customer_name": "李女士",
            "description": "我要退款，上周买的商品有质量问题想退货",
            "logs": [],
        },
        {
            "ticket_id": "TK-1003",
            "customer_name": "张同学",
            "description": "请问怎么修改收货地址？在哪里设置？",
            "logs": [],
        },
    ]

    for ticket in test_tickets:
        print(f"\n{'─' * 60}")
        print(f"📋 处理工单: {ticket['ticket_id']} ({ticket['customer_name']})")
        print(f"   描述: {ticket['description']}")
        print(f"{'─' * 60}")

        result = app.invoke(ticket)

        print(f"\n{result['reply']}")
        print(f"\n   📝 处理日志: {' → '.join(result['logs'])}")

    print(f"\n{'=' * 60}")
    print("✅ 恭喜！你已经掌握了 Graph + Functional 混合使用！")
    print()
    print("核心要点：")
    print("  1. Graph API 负责主控调度（条件分支、并行、汇聚）")
    print("  2. Functional API 负责子逻辑（线性流程、快速实现）")
    print("  3. Graph 节点中可以 .invoke() 调用 Functional 工作流")
    print("  4. 各取所长：复杂调度用 Graph，简单逻辑用 Functional")
    print("=" * 60)
