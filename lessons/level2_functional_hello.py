"""
=============================================================
Level 2: Functional API 基础 —— 用函数式写工作流
=============================================================

核心概念：
  1. @task        —— 把普通函数变成一个可追踪的"任务"
  2. @entrypoint  —— 定义工作流入口（类似 main 函数）
  3. .result()    —— 获取 task 的执行结果

类比理解：
  如果 Graph API 是"画流程图再执行"，
  那 Functional API 就是"直接写 Python 代码，LangGraph 帮你加上超能力"。

  Graph API:     画图 → 编译 → 运行
  Functional API: 写函数 → 直接运行（像普通 Python 一样）

什么时候用 Functional API？
  - 流程比较简单、线性
  - 想快速原型验证
  - 已有现成代码，想最小改动接入 LangGraph
"""

from langgraph.func import entrypoint, task

# ── Step 1: 用 @task 定义任务 ─────────────────────────────
# @task 装饰的函数会被 LangGraph 追踪和管理

@task
def clean_text(raw_text: str) -> str:
    """任务1：清洗文本"""
    cleaned = raw_text.strip().lower()
    print(f"  [clean_text] '{raw_text}' → '{cleaned}'")
    return cleaned


@task
def count_words(text: str) -> int:
    """任务2：统计词数"""
    count = len(text.split())
    print(f"  [count_words] 词数: {count}")
    return count


@task
def generate_summary(text: str, word_count: int) -> str:
    """任务3：生成摘要信息"""
    if word_count <= 3:
        level = "短文本"
    elif word_count <= 10:
        level = "中等文本"
    else:
        level = "长文本"
    summary = f"文本分析结果：内容='{text}'，词数={word_count}，类型={level}"
    print(f"  [generate_summary] {summary}")
    return summary


# ── Step 2: 用 @entrypoint 定义工作流入口 ──────────────────
# 这就是你的"主函数"，里面用普通 Python 控制流

@entrypoint()
def text_analyzer(raw_text: str) -> dict:
    """文本分析工作流：清洗 → 计数 → 摘要"""

    # 调用 task，用 .result() 获取结果
    cleaned = clean_text(raw_text).result()
    word_count = count_words(cleaned).result()

    # 普通的 if/else，就像写 Python 一样！
    if word_count == 0:
        return {"summary": "空文本，无需分析", "word_count": 0}

    summary = generate_summary(cleaned, word_count).result()
    return {"summary": summary, "word_count": word_count}


# ── Step 3: 运行！ ────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Level 2: Functional API 基础 —— 函数式工作流")
    print("=" * 60)

    # 示例 1：正常文本
    print("\n--- 示例 1: 正常文本 ---")
    result = text_analyzer.invoke("  Hello World from LangGraph  ")
    print(f"  最终结果: {result}")

    # 示例 2：长文本
    print("\n--- 示例 2: 长一点的文本 ---")
    result = text_analyzer.invoke("LangGraph provides two different APIs to build agent workflows for various use cases")
    print(f"  最终结果: {result}")

    # 示例 3：空文本（触发 if 分支）
    print("\n--- 示例 3: 空文本 ---")
    result = text_analyzer.invoke("   ")
    print(f"  最终结果: {result}")

    print("\n" + "=" * 60)
    print("✅ 恭喜！你已经掌握了 Functional API 的基本用法！")
    print()
    print("知识点回顾：")
    print("  1. @task 装饰器：把函数变成可追踪的任务")
    print("  2. @entrypoint() 装饰器：定义工作流入口")
    print("  3. .result() 获取 task 的返回值")
    print("  4. 直接用 if/else/for 等 Python 语法控制流程")
    print("  5. .invoke() 调用工作流")
    print()
    print("对比 Level 1 (Graph API)：")
    print("  Graph API   → 需要定义 State、add_node、add_edge、compile")
    print("  Functional  → 直接写函数、调用 .result()，像普通 Python")
    print("=" * 60)
