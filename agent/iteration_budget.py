"""Per-agent iteration budget — thread-safe consume/refund counter.

Extracted from ``run_agent.py``.  Each ``AIAgent`` instance (parent or
subagent) holds an :class:`IterationBudget`; the parent's cap comes from
``max_iterations`` (default 90), each subagent's cap comes from
``delegation.max_iterations`` (default 50).

``run_agent`` re-exports ``IterationBudget`` so existing
``from run_agent import IterationBudget`` imports keep working unchanged.
"""

from __future__ import annotations

# 引入标准库 threading：consume/refund/属性读取都要用锁保护，保证多线程安全
import threading


# 每个 agent 实例（父 agent 或子 agent）独占一个迭代预算计数器
class IterationBudget:
    """Thread-safe iteration counter for an agent.

    Each agent (parent or subagent) gets its own ``IterationBudget``.
    The parent's budget is capped at ``max_iterations`` (default 90).
    Each subagent gets an independent budget capped at
    ``delegation.max_iterations`` (default 50) — this means total
    iterations across parent + subagents can exceed the parent's cap.
    Users control the per-subagent limit via ``delegation.max_iterations``
    in config.yaml.

    ``execute_code`` (programmatic tool calling) iterations are refunded via
    :meth:`refund` so they don't eat into the budget.
    """

    # 构造函数：传入该 agent 的迭代上限（父 agent=max_iterations 默认 90，子 agent=delegation.max_iterations 默认 50）
    def __init__(self, max_total: int):
        # 保存上限值，作为可消费迭代数的封顶
        self.max_total = max_total
        # 已用迭代计数，初始为 0；私有字段，外部只能通过 used 属性读取
        self._used = 0
        # 互斥锁：所有读写 _used 的操作都在锁内进行，避免并发竞态
        self._lock = threading.Lock()

    # 尝试消费一次迭代：返回 True 表示在预算内、允许继续；返回 False 表示已耗尽预算
    def consume(self) -> bool:
        """Try to consume one iteration.  Returns True if allowed."""
        # 持锁进行检查与自增，保证"判断+计数"是原子操作
        with self._lock:
            # 已用达到或超过上限：预算用尽，拒绝本次迭代
            if self._used >= self.max_total:
                return False
            # 尚有余额：计数加一并允许本次迭代
            self._used += 1
            return True

    # 退还一次迭代：execute_code 编程式工具调用产生的迭代不应计入预算，故消费后再退还
    def refund(self) -> None:
        """Give back one iteration (e.g. for execute_code turns)."""
        # 持锁修改计数，避免与 consume 并发冲突
        with self._lock:
            # 仅在已用计数大于 0 时递减，防止把计数退成负数
            if self._used > 0:
                self._used -= 1

    # 只读属性：返回当前已用迭代数（对外暴露的安全读取入口）
    @property
    def used(self) -> int:
        # 持锁读取，确保读到的是一致的快照值
        with self._lock:
            return self._used

    # 只读属性：返回剩余可用迭代数
    @property
    def remaining(self) -> int:
        # 持锁读取并计算剩余量；用 max(0, ...) 兜底，保证不会返回负数
        with self._lock:
            return max(0, self.max_total - self._used)


__all__ = ["IterationBudget"]
