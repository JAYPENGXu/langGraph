"""
=============================================================
Level 3: Graph API 进阶 —— 条件分支 + 并行执行 + 状态管理
=============================================================

实战场景：订单处理系统
  用户下单 → 验证订单 → 根据类型分流:
    - 数码产品 → 检查库存
    - 食品     → 检查保质期
    - 所有类型 → 同时计算运费
  最后 → 汇总生成订单确认

新概念：
  1. add_conditional_edges()  —— 条件分支（根据状态决定下一步）
  2. 并行执行                  —— 多条边从同一节点出发
  3. Annotated + operator.add —— 状态合并策略（列表追加而非覆盖）
"""

import operator
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END


# ── Step 1: 定义复杂 State ────────────────────────────────
class OrderState(TypedDict):
    order_id: str
    product_name: str
    product_type: str                                  # "digital" | "food"
    quantity: int
    price: float
    is_valid: bool
    # Annotated + operator.add：多个节点返回 logs 时会"追加"而不是"覆盖"
    logs: Annotated[list[str], operator.add]
    stock_status: str
    freshness_status: str
    shipping_fee: float
    final_summary: str


# ── Step 2: 定义各个节点 ──────────────────────────────────

def validate_order(state: OrderState) -> dict:
    """验证订单是否合法"""
    is_valid = state["quantity"] > 0 and state["price"] > 0
    status = "通过" if is_valid else "失败"
    print(f"  [validate] 订单 {state['order_id']} 验证{status}")
    return {
        "is_valid": is_valid,
        "logs": [f"订单验证: {status}"]
    }


def check_stock(state: OrderState) -> dict:
    """检查数码产品库存"""
    in_stock = state["quantity"] <= 100
    status = "有货" if in_stock else "缺货"
    print(f"  [check_stock] {state['product_name']} 库存: {status}")
    return {
        "stock_status": status,
        "logs": [f"库存检查: {status}"]
    }


def check_freshness(state: OrderState) -> dict:
    """检查食品保质期"""
    is_fresh = True  # 模拟检查
    status = "新鲜" if is_fresh else "过期"
    print(f"  [check_freshness] {state['product_name']} 保质期: {status}")
    return {
        "freshness_status": status,
        "logs": [f"保质期检查: {status}"]
    }


def calculate_shipping(state: OrderState) -> dict:
    """计算运费（所有类型都需要）"""
    base_fee = 10.0 if state["product_type"] == "digital" else 15.0
    fee = base_fee + state["quantity"] * 0.5
    print(f"  [shipping] 运费: ¥{fee}")
    return {
        "shipping_fee": fee,
        "logs": [f"运费计算: ¥{fee}"]
    }


def generate_confirmation(state: OrderState) -> dict:
    """汇总生成订单确认"""
    total = state["price"] * state["quantity"] + state["shipping_fee"]
    summary = (
        f"📦 订单确认 [{state['order_id']}]\n"
        f"   商品: {state['product_name']} x{state['quantity']}\n"
        f"   小计: ¥{state['price'] * state['quantity']:.2f}\n"
        f"   运费: ¥{state['shipping_fee']:.2f}\n"
        f"   总计: ¥{total:.2f}\n"
        f"   处理日志: {' → '.join(state['logs'])}"
    )
    print(f"  [confirmation] 生成订单确认")
    return {
        "final_summary": summary,
        "logs": [f"订单确认生成"]
    }


def reject_order(state: OrderState) -> dict:
    """拒绝无效订单"""
    print(f"  [reject] 订单 {state['order_id']} 被拒绝")
    return {
        "final_summary": f"❌ 订单 {state['order_id']} 验证失败，已拒绝",
        "logs": ["订单被拒绝"]
    }


# ── Step 3: 条件路由函数 ──────────────────────────────────

def route_after_validate(state: OrderState) -> Literal["reject", "check_stock", "check_freshness"]:
    """验证后的路由：无效 → 拒绝，有效 → 按类型分流"""
    if not state["is_valid"]:
        return "reject"
    if state["product_type"] == "digital":
        return "check_stock"
    else:
        return "check_freshness"


# ── Step 4: 构建图 ────────────────────────────────────────

workflow = StateGraph(OrderState)

# 注册所有节点
workflow.add_node("validate", validate_order)
workflow.add_node("check_stock", check_stock)
workflow.add_node("check_freshness", check_freshness)
workflow.add_node("shipping", calculate_shipping)
workflow.add_node("confirm", generate_confirmation)
workflow.add_node("reject", reject_order)

# 入口 → 验证
workflow.add_edge(START, "validate")

# 验证后条件分支
workflow.add_conditional_edges("validate", route_after_validate)

# 数码产品: check_stock → shipping（串行后计算运费）
workflow.add_edge("check_stock", "shipping")
# 食品: check_freshness → shipping
workflow.add_edge("check_freshness", "shipping")

# 运费 → 确认
workflow.add_edge("shipping", "confirm")

# 终点
workflow.add_edge("confirm", END)
workflow.add_edge("reject", END)

app = workflow.compile()


# ── Step 5: 运行实战！ ────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Level 3: Graph API 进阶 —— 订单处理系统")
    print("=" * 60)

    # 示例 1：数码产品订单
    print("\n--- 示例 1: 数码产品订单 ---")
    result = app.invoke({
        "order_id": "ORD-001",
        "product_name": "机械键盘",
        "product_type": "digital",
        "quantity": 2,
        "price": 299.0,
        "logs": [],
    })
    print(f"\n{result['final_summary']}")

    # 示例 2：食品订单
    print("\n--- 示例 2: 食品订单 ---")
    result = app.invoke({
        "order_id": "ORD-002",
        "product_name": "有机蓝莓",
        "product_type": "food",
        "quantity": 5,
        "price": 39.9,
        "logs": [],
    })
    print(f"\n{result['final_summary']}")

    # 示例 3：无效订单（数量为0）
    print("\n--- 示例 3: 无效订单 ---")
    result = app.invoke({
        "order_id": "ORD-003",
        "product_name": "测试商品",
        "product_type": "digital",
        "quantity": 0,
        "price": 100.0,
        "logs": [],
    })
    print(f"\n{result['final_summary']}")

    print("\n" + "=" * 60)
    print("✅ 恭喜！你已经掌握了 Graph API 的进阶用法！")
    print()
    print("新知识点回顾：")
    print("  1. add_conditional_edges() —— 根据状态决定走哪条路")
    print("  2. Annotated[list, operator.add] —— 列表追加合并策略")
    print("  3. Literal 类型提示 —— 明确路由返回值")
    print("  4. 多节点汇聚 —— 多条路径最终汇入同一节点")
    print("=" * 60)
