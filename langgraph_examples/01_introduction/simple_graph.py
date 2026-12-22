# =============================================================================
# 最简图 — 两个节点的顺序执行
# =============================================================================
#
# 学完本文件你将能够：
#   ✅ 理解 StateGraph / Node / Edge / State 四个核心概念
#   ✅ 用 add_node + add_edge 构建最简单的图
#   ✅ 用 invoke() 执行图并获取结果
#
# 运行前检查：
# 1. 已安装依赖：pip install langgraph langchain-core
# 2. 无需 API Key（本示例不调用模型，纯本地执行）
# =============================================================================

import sys
import io

from langgraph_examples.utils import save_graph_png

if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


# =============================================================================
# 核心概念：StateGraph 的四个基本元素
# =============================================================================
"""
LangGraph 最核心的四个概念（记住就能上手）：

┌──────────────────────────────────────────────────────────────┐
│  元素          │  比喻          │  代码                        │
├──────────────────────────────────────────────────────────────┤
│  StateGraph    │  整张地铁图    │  StateGraph(MyState)         │
│  Node（节点）  │  地铁站        │  .add_node("站名", 函数)     │
│  Edge（边）    │  轨道          │  .add_edge("站A", "站B")    │
│  State（状态） │  乘客（数据）  │  TypedDict 定义              │
│  START / END   │  起点站/终点站 │  常量，无需定义              │
│  compile()     │  开通运营      │  graph.compile()             │
└──────────────────────────────────────────────────────────────┘

生活化比喻：
  把 LangGraph 想象成"地铁线路图"
  - 站点（Node）= 每个处理步骤
  - 线路（Edge）= 站点间的连接
  - 乘客（State）= 在图中传递的数据
  - 换乘站（Conditional Edge）= 根据条件选择不同线路
"""


# =============================================================================
# 示例: 两个节点的顺序执行
# =============================================================================

def simple_two_node_graph():
    """
    最简单的 LangGraph：两个节点顺序执行。

    START → 问候 → 回应 → END

    关键点：
      - ⚠️ 节点函数返回的是"状态更新"，不是"替换"——只会更新你返回的字段
      - add_edge 添加的是固定边（无条件，一定执行）
      - invoke() 的参数是初始状态
    """
    print(f"\n-- 示例: 最简图 — 两个节点顺序执行")

    from typing import TypedDict
    from langgraph.graph import StateGraph, START, END

    # 1. 定义状态：图中传递的数据结构
    #    TypedDict 是 Python 的类型提示，LangGraph 用它定义"贯穿整张图的状态"
    class GraphState(TypedDict):
        """
            GraphState: 图中各个节点之间进行数据传输的结构，完全可以自己定义
            跟langchain中的AgentState类似, 不一样
            图的状态：存储消息和步骤计数
            messages: 消息列表
            step_count: 步骤计数
            属性完全可以自己定义，只要符合 TypedDict 的格式
        """
        messages: list[str]
        step_count: int

    # 2. 定义节点函数：每个节点接收 State，返回部分更新的 State
    def greet(state: GraphState):
        """节点 1：添加问候消息"""
        print("  [节点: greet] 添加问候语")
        return {
            "messages": ["你好！我是greet节点！！"],
            "step_count": 1
        }

    def respond(state: GraphState):
        """节点 2：添加回应消息，读取上一步的 step_count 并 +1"""
        print("  [节点: respond] 添加回应")
        return {
            "messages": state["messages"] + ["你好！我是respond节点，见到你我也很高兴！"],
            "step_count": state["step_count"] + 2
        }

    # 3. 构建图：连接节点
    '''
        相当于：
        graph = StateGraph(GraphState)
        graph.add_node("n1", greet)
        graph.add_node("n2", respond)
        graph.add_edge(START, "n1")
        graph.add_edge("n1", "n2")
        graph.add_edge("n2", END)
        graph.compile()
    
    '''
    graph = (
        StateGraph(GraphState)
        # 添加节点， 第一个参数是节点的名称，第二个参数是这个节点对应的函数
        .add_node("greet", greet)
        .add_node("respond", respond)
        # 添加边
        .add_edge(START, "greet")       # 起点 → greet
        .add_edge("greet", "respond")   # greet → respond
        .add_edge("respond", END)       # respond → 终点
        .compile()
    )

    save_graph_png(graph, "simple_two_node_graph.png")
    # 4. 执行图
    result = graph.invoke({"messages": [], "step_count": 0})
    print(f"  最终消息: {result['messages']}")
    print(f"  总步骤数: {result['step_count']}")
    print()


if __name__ == '__main__':

    simple_two_node_graph()
