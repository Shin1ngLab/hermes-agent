"""Per-turn setup for ``run_conversation`` (the turn prologue).

``run_conversation`` opened with ~470 lines of straight-line setup before the
tool-calling loop ever started: stdio guarding, runtime-main wiring, retry-counter
resets, user-message sanitization, todo/nudge-counter hydration, system-prompt
restore-or-build, crash-resilience persistence, preflight context compression, the
``pre_llm_call`` plugin hook, and external-memory prefetch.

All of that is *prologue* — it runs once per turn, has no back-references into the
loop, and produces a fixed set of values the loop then consumes. ``TurnContext``
captures those produced values; ``build_turn_context`` performs the setup work and
returns one. ``run_conversation`` is left to unpack the context and run the loop,
shrinking the orchestrator by the full prologue.

The builder still mutates ``agent`` heavily (counters, thread id, cached prompt,
session DB) exactly as the inline code did — those side effects are the point. The
``TurnContext`` it returns carries only the *locals* the loop reads back.

Behavior is identical to the original inline prologue; this is a pure
move-and-name refactor with no semantic change.
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

# 迭代预算：限制单轮对话内主循环可以进行多少次工具调用迭代，防止无限循环
from agent.iteration_budget import IterationBudget
# 粗略估算一次请求的 token 数（消息 + 系统提示 + 工具定义），用于预检压缩判断
from agent.model_metadata import estimate_request_tokens_rough

# 模块级日志器，所有调试/观测日志都走这里
logger = logging.getLogger(__name__)


# 判断一次压缩是否"有实质进展"：要么消息条数变少，要么 token 数显著下降
def _compression_made_progress(
    orig_len: int, new_len: int, orig_tokens: int, new_tokens: int
) -> bool:
    """Return ``True`` if a compression pass materially reduced the request.

    Compression can succeed by summarising message contents — reducing the
    estimated request token count — without reducing the message row
    count.  Treating row count as the sole progress signal false-positives
    on size-only wins and surfaces a misleading "Cannot compress further"
    failure even when post-compression tokens are well below the model
    context window.  See issue #39548 for an observed case: 220 → 220
    messages, ~288k → ~183k tokens on a 1M-context model still triggered
    auto-reset.

    The token reduction must be *material* (>5%) to count as progress — the
    same floor the overflow-handler retry path uses (conversation_loop.py,
    #39550) — so a sub-5% wobble doesn't keep the multi-pass loop spinning.
    """
    # 只要消息条数减少了，就算有进展（行数压缩）
    if new_len < orig_len:
        return True
    # 否则看 token 是否显著下降：必须原始 token 为正，且新 token 降到原来的 95% 以下
    # （即至少降了 5%），这样纯"内容摘要型"压缩（条数不变但 token 变少）也算进展
    return orig_tokens > 0 and new_tokens < orig_tokens * 0.95


# 用 dataclass 承载"前奏"阶段产出、供主循环消费的局部变量集合
@dataclass
class TurnContext:
    """Values produced by the turn prologue and consumed by the turn loop."""

    # Sanitized inbound message (surrogates stripped).
    # 已消毒（去掉代理字符 surrogate）的入站用户消息
    user_message: str
    # Clean message preserved for transcripts / memory queries (no nudge injection).
    # 保留的原始用户消息，用于记录/记忆查询，不含 nudge 注入内容
    original_user_message: Any
    # Working message list for this turn (loop appends to it).
    # 本轮的工作消息列表，主循环会往里追加（assistant/tool 消息）
    messages: List[Dict[str, Any]]
    # May be reset to None by preflight compression (new session created).
    # 历史对话；预检压缩若创建了新会话会把它重置为 None
    conversation_history: Optional[List[Dict[str, Any]]]
    # Cached system prompt active for this turn (may be rebuilt by compression).
    # 本轮生效的系统提示词（可能被压缩流程重建）
    active_system_prompt: Optional[str]
    # Task / turn identifiers.
    # 任务 ID 与本轮 turn ID（用于隔离与追踪）
    effective_task_id: str
    turn_id: str
    # Index of the current user turn within ``messages``.
    # 当前用户消息在 messages 列表中的下标
    current_turn_user_idx: int
    # Whether the post-turn memory review should fire.
    # 本轮结束后是否要触发记忆复盘（周期性 nudge）
    should_review_memory: bool = False
    # Context contributed by ``pre_llm_call`` plugins (appended to user message).
    # pre_llm_call 插件追加到用户消息的上下文文本
    plugin_user_context: str = ""
    # External-memory prefetch result, reused across loop iterations.
    # 外部记忆预取结果，整轮循环复用，避免重复查询
    ext_prefetch_cache: str = ""


def build_turn_context(
    agent,
    user_message: str,
    system_message: Optional[str],
    conversation_history: Optional[List[Dict[str, Any]]],
    task_id: Optional[str],
    stream_callback,
    persist_user_message: Optional[str],
    persist_user_timestamp: Optional[float] = None,
    *,
    restore_or_build_system_prompt,
    install_safe_stdio,
    sanitize_surrogates,
    summarize_user_message_for_log,
    set_session_context,
    set_current_write_origin,
    ra,
) -> TurnContext:
    """Run the once-per-turn setup and return the loop's input context.

    The callables/helpers the original prologue referenced from the
    ``conversation_loop`` module are passed in explicitly to keep this module
    free of an import cycle with ``agent.conversation_loop``.
    """
    # Guard stdio against OSError from broken pipes (systemd/headless/daemon).
    # 包裹 stdout/stderr，避免在 systemd/无头/守护进程环境下管道断裂导致 OSError 崩溃
    install_safe_stdio()

    # 确保会话对应的数据库连接/会话行已建立，后续持久化才有落脚点
    agent._ensure_db_session()

    # Tell auxiliary_client what the live main provider/model are for this turn.
    # 把当前主 provider/model 等运行时信息告知 auxiliary_client，让辅助调用走同一套配置
    try:
        # 延迟导入，避免模块级循环依赖
        from agent.auxiliary_client import set_runtime_main
        set_runtime_main(
            getattr(agent, "provider", "") or "",
            getattr(agent, "model", "") or "",
            base_url=getattr(agent, "base_url", "") or "",
            api_key=getattr(agent, "api_key", "") or "",
            api_mode=getattr(agent, "api_mode", "") or "",
        )
    # 辅助客户端配置失败不应阻断主流程，静默吞掉
    except Exception:
        pass

    # Tag log records on this thread with the session ID for ``hermes logs``.
    # 给当前线程的日志打上 session ID 标签，便于 `hermes logs` 按会话过滤
    set_session_context(agent.session_id)

    # Bind the skill write-origin ContextVar for this thread.
    # 绑定本线程的"记忆写入来源" ContextVar，标记后续写入是来自助手工具还是别处
    set_current_write_origin(getattr(agent, "_memory_write_origin", "assistant_tool"))

    # Restore the primary runtime if the previous turn activated fallback.
    # 若上一轮触发了 fallback（备用模型），这里恢复主运行时
    agent._restore_primary_runtime()

    # Between-turns MCP refresh: an MCP server that finished connecting since
    # the previous turn (slow HTTP/OAuth servers routinely take 2-6s on a cold
    # connect, missing the bounded startup wait) lands in THIS turn's tool
    # snapshot.  This is cache-safe by construction: it runs in the per-turn
    # prologue, before this turn's first API call assembles ``tools=``, so it
    # only ever extends a fresh request prefix — it never mutates the cached
    # prefix of an in-flight turn.  No-op when no MCP servers are registered
    # (the common case, gated by the cheap ``has_registered_mcp_tools`` check)
    # or when the tool set is unchanged (``refresh_agent_mcp_tools`` diffs by
    # name and leaves the snapshot untouched on no-change).
    try:
        # 仅在未显式跳过 MCP 刷新时执行
        if not getattr(agent, "_skip_mcp_refresh", False):
            # 延迟导入 MCP 工具辅助函数，避免循环依赖
            from tools.mcp_tool import has_registered_mcp_tools, refresh_agent_mcp_tools
            # 廉价前置检查：只有确实注册了 MCP 工具时才刷新（无 MCP 时直接跳过）
            if has_registered_mcp_tools():
                # 刷新 agent 的 MCP 工具快照；按名称 diff，无变化则不动快照（缓存安全）
                refresh_agent_mcp_tools(agent, quiet_mode=True)
    # 刷新失败仅记 debug 日志，不影响本轮对话
    except Exception:
        logger.debug("between-turns MCP tool refresh skipped", exc_info=True)

    # Sanitize surrogate characters from user input.
    # 消毒用户输入中的孤立代理字符（surrogate），否则编码/序列化时会抛错
    if isinstance(user_message, str):
        user_message = sanitize_surrogates(user_message)
    # 对要持久化的用户消息做同样的消毒
    if isinstance(persist_user_message, str):
        persist_user_message = sanitize_surrogates(persist_user_message)

    # Store stream callback for _interruptible_api_call to pick up.
    # 把流式回调挂到 agent 上，供 _interruptible_api_call 取用
    agent._stream_callback = stream_callback
    # 先把"用户消息持久化下标"清空，稍后追加消息后再赋值
    agent._persist_user_message_idx = None
    # 记录持久化时要用的消息覆盖值（可能与展示用的 user_message 不同）
    agent._persist_user_message_override = persist_user_message
    # 记录持久化时要用的时间戳
    agent._persist_user_message_timestamp = persist_user_timestamp
    # Generate unique task_id if not provided to isolate VMs between tasks.
    # 未传 task_id 时生成一个 UUID，用于在不同任务间隔离 VM/资源
    effective_task_id = task_id or str(uuid.uuid4())
    # 把生效的 task_id 记到 agent 上
    agent._current_task_id = effective_task_id
    # 组合出本轮唯一 turn_id：会话 + 任务 + 8 位随机后缀，便于日志关联追踪
    turn_id = f"{agent.session_id or 'session'}:{effective_task_id}:{uuid.uuid4().hex[:8]}"
    # 记下当前 turn_id
    agent._current_turn_id = turn_id
    # 清空当前 API 请求 ID（每次实际发请求时再赋值）
    agent._current_api_request_id = ""

    # Reset retry counters and iteration budget at the start of each turn.
    # 每轮开始时把所有重试计数器与状态标志清零，避免上一轮的状态污染本轮
    # 无效工具调用重试次数
    agent._invalid_tool_retries = 0
    # 无效 JSON（工具参数解析失败）重试次数
    agent._invalid_json_retries = 0
    # 空内容响应重试次数
    agent._empty_content_retries = 0
    # scratchpad（草稿区）不完整重试次数
    agent._incomplete_scratchpad_retries = 0
    # codex 风格输出不完整重试次数
    agent._codex_incomplete_retries = 0
    # thinking 预填（prefill）重试次数
    agent._thinking_prefill_retries = 0
    # 工具后空响应是否已重试过的标志
    agent._post_tool_empty_retried = False
    # 上一条"带工具调用的内容"缓存，清空
    agent._last_content_with_tools = None
    # 上一条内容的工具是否全是 housekeeping（内务）类，重置为 False
    agent._last_content_tools_all_housekeeping = False
    # 是否静音本轮的后置响应，重置为 False
    agent._mute_post_response = False
    # Unicode 消毒已执行的轮数，清零
    agent._unicode_sanitization_passes = 0
    # 重置工具护栏（guardrails）的每轮状态
    agent._tool_guardrails.reset_for_turn()
    # 清空工具护栏的"是否中止"决定
    agent._tool_guardrail_halt_decision = None
    # 默认假设支持视觉（vision），后续若发现不支持再置 False
    agent._vision_supported = True

    # Pre-turn connection health check: clean up dead TCP connections.
    # 轮前连接健康检查：清理上一个 provider 遗留的死连接（anthropic_messages 模式除外）
    if agent.api_mode != "anthropic_messages":
        try:
            # 若确实清理掉了陈旧连接，向用户发一条状态提示
            if agent._cleanup_dead_connections():
                agent._emit_status(
                    "🔌 Detected stale connections from a previous provider "
                    "issue — cleaned up automatically. Proceeding with fresh "
                    "connection."
                )
        # 清理失败不影响主流程
        except Exception:
            pass
    # Replay compression warning through status_callback for gateway platforms.
    # 若上一轮缓存了压缩警告，通过 status_callback 重放给网关型平台
    if agent._compression_warning:
        agent._replay_compression_warning()
        agent._compression_warning = None  # send once
        # 置空确保只发一次

    # NOTE: _turns_since_memory and _iters_since_skill are NOT reset here.
    # 注意：_turns_since_memory 和 _iters_since_skill 是跨轮累计的，这里故意不重置
    # 用最大迭代数新建本轮的迭代预算
    agent.iteration_budget = IterationBudget(agent.max_iterations)

    # Log conversation turn start for debugging/observability.
    # 记录"对话轮开始"日志，便于调试与观测
    # 先把用户消息汇总成适合日志的预览文本
    _preview_text = summarize_user_message_for_log(user_message)
    # 截断到 80 字符，超长加省略号
    _msg_preview = (_preview_text[:80] + "...") if len(_preview_text) > 80 else _preview_text
    # 把换行替换为空格，保证日志单行
    _msg_preview = _msg_preview.replace("\n", " ")
    logger.info(
        "conversation turn: session=%s model=%s provider=%s platform=%s history=%d msg=%r",
        agent.session_id or "none", agent.model, agent.provider or "unknown",
        agent.platform or "unknown", len(conversation_history or []),
        _msg_preview,
    )

    # Initialize conversation (copy to avoid mutating the caller's list).
    # 初始化本轮消息列表：复制一份历史，避免就地修改调用方传入的列表
    messages = list(conversation_history) if conversation_history else []

    # Hydrate todo store from conversation history.
    # 从历史对话中"注水"todo 仓库：仅在历史存在且 todo 仓库当前为空时重建
    if conversation_history and not agent._todo_store.has_items():
        agent._hydrate_todo_store(conversation_history)

    # Hydrate per-session nudge counters from persisted history (issue #22357).
    # 从持久化历史中恢复每会话的 nudge 计数器（仅当本进程内还没数过用户轮次时）
    if conversation_history and agent._user_turn_count == 0:
        # 统计历史里已有多少条用户消息（= 之前进行过的用户轮次数）
        prior_user_turns = sum(
            1 for m in conversation_history if m.get("role") == "user"
        )
        # 若历史中确有用户轮次，则据此恢复计数器
        if prior_user_turns > 0:
            # 把用户轮次计数恢复到历史中的真实值
            agent._user_turn_count = prior_user_turns
            # 若启用了记忆 nudge 且本进程内还没累计，则用取模对齐到正确的周期相位
            if agent._memory_nudge_interval > 0 and agent._turns_since_memory == 0:
                agent._turns_since_memory = prior_user_turns % agent._memory_nudge_interval

    # Track user turns for memory flush and periodic nudge logic.
    # 本轮用户轮次 +1，用于记忆刷新与周期性 nudge 判断
    agent._user_turn_count += 1

    # Reset the streaming context scrubber at the top of each turn.
    # 每轮开头重置流式上下文清洗器（scrubber），避免上一轮残留状态
    scrubber = getattr(agent, "_stream_context_scrubber", None)
    # 仅当 scrubber 存在时才 reset
    if scrubber is not None:
        scrubber.reset()
    # Reset the think scrubber for the same reason.
    # 出于同样原因，重置 think（思考内容）清洗器
    think_scrubber = getattr(agent, "_stream_think_scrubber", None)
    # 仅当存在时才 reset
    if think_scrubber is not None:
        think_scrubber.reset()

    # Preserve the original user message (no nudge injection).
    # 保留原始用户消息：优先用 persist 覆盖值，否则用展示用的 user_message（不含 nudge 注入）
    original_user_message = persist_user_message if persist_user_message is not None else user_message

    # Track memory nudge trigger (turn-based, checked here).
    # 计算是否触发记忆复盘 nudge（按轮次计数，在此判定）
    should_review_memory = False
    # 三个前提：启用了 nudge 间隔、memory 工具可用、且存在记忆存储
    if (agent._memory_nudge_interval > 0
            and "memory" in agent.valid_tool_names
            and agent._memory_store):
        # 距上次记忆复盘的轮数 +1
        agent._turns_since_memory += 1
        # 达到设定间隔则触发本轮复盘，并把计数器清零重新计周期
        if agent._turns_since_memory >= agent._memory_nudge_interval:
            should_review_memory = True
            agent._turns_since_memory = 0

    # Add user message.
    # 把本轮用户消息构造成标准消息字典
    user_msg = {"role": "user", "content": user_message}
    # 追加到工作消息列表
    messages.append(user_msg)
    # 记下该用户消息在列表中的下标
    current_turn_user_idx = len(messages) - 1
    # 同步到 agent，供持久化逻辑定位该用户消息行
    agent._persist_user_message_idx = current_turn_user_idx

    # 非静默模式下，向控制台打印一条"开始对话"的提示
    if not agent.quiet_mode:
        # 生成预览文本
        _print_preview = summarize_user_message_for_log(user_message)
        agent._safe_print(
            f"💬 Starting conversation: '{_print_preview[:60]}"
            f"{'...' if len(_print_preview) > 60 else ''}'"
        )

    # ── System prompt (cached per session for prefix caching) ──
    # 系统提示词：按会话缓存以利用前缀缓存（prefix caching）
    # 仅当缓存为空时才"恢复或重建"，从而保持缓存命中、避免破坏前缀
    if agent._cached_system_prompt is None:
        restore_or_build_system_prompt(agent, system_message, conversation_history)

    # 读取缓存的系统提示词作为本轮生效值
    active_system_prompt = agent._cached_system_prompt

    # Crash-resilience: persist the inbound user turn as soon as the session row exists.
    # 崩溃韧性：会话行一旦存在就尽早把入站用户轮持久化，避免崩溃丢失这条用户输入
    try:
        agent._persist_session(messages, conversation_history)
    # 早期持久化失败只记 warning，不阻断对话（后续仍会再次持久化）
    except Exception:
        logger.warning(
            "Early turn-start session persistence failed for session=%s",
            agent.session_id or "none",
            exc_info=True,
        )

    # ── Preflight context compression ──
    # 预检上下文压缩：在首次 API 调用前，若消息已超出"保护区"就先压缩
    # 仅当启用了压缩，且消息条数超过 受保护的前 N 条 + 后 N 条 + 1 时才进入
    if (
        agent.compression_enabled
        and len(messages) > agent.context_compressor.protect_first_n
                            + agent.context_compressor.protect_last_n + 1
    ):
        # 粗略估算本次请求的 token 数（消息 + 系统提示 + 工具定义）
        _preflight_tokens = estimate_request_tokens_rough(
            messages,
            system_prompt=active_system_prompt or "",
            tools=agent.tools or None,
        )
        # 取压缩器引用，下面多处复用
        _compressor = agent.context_compressor
        # 取"是否把预检压缩推迟到真实用量再做"的判断方法；不存在则默认不推迟
        _defer_preflight = getattr(
            _compressor,
            "should_defer_preflight_to_real_usage",
            lambda _tokens: False,
        )
        # 计算是否推迟本次预检压缩
        _preflight_deferred = _defer_preflight(_preflight_tokens)

        # 未推迟时，尝试更新压缩器记录的"上次 prompt token 数"
        if not _preflight_deferred:
            _last = _compressor.last_prompt_tokens
            # Do NOT overwrite the -1 sentinel (#36718).
            # 不能覆盖 -1 这个哨兵值；仅当已有有效值且本次估算更大时才上调
            if _last >= 0 and _preflight_tokens > _last:
                _compressor.last_prompt_tokens = _preflight_tokens

        # 分支一：决定推迟——粗估虽超阈值，但上次真实 provider prompt 在压缩后已达标，记日志跳过
        if _preflight_deferred:
            logger.info(
                "Skipping preflight compression: rough estimate ~%s >= %s, "
                "but last real provider prompt was %s after compression",
                f"{_preflight_tokens:,}",
                f"{_compressor.threshold_tokens:,}",
                f"{_compressor.last_real_prompt_tokens:,}",
            )
        # 分支二：未推迟且确实需要压缩，则进入压缩流程
        elif _compressor.should_compress(_preflight_tokens):
            logger.info(
                "Preflight compression: ~%s tokens >= %s threshold (model %s, ctx %s)",
                f"{_preflight_tokens:,}",
                f"{_compressor.threshold_tokens:,}",
                agent.model,
                f"{_compressor.context_length:,}",
            )
            # 向用户发状态提示：即将压缩，可能需要一点时间
            agent._emit_status(
                f"📦 Preflight compression: ~{_preflight_tokens:,} tokens "
                f">= {_compressor.threshold_tokens:,} threshold. "
                "This may take a moment."
            )
            # 最多压缩 3 趟（多趟可逐步把超大上下文压到阈值以下）
            for _pass in range(3):
                # 记录本趟压缩前的消息条数
                _orig_len = len(messages)
                # 记录本趟压缩前的 token 估算值
                _orig_tokens = _preflight_tokens
                # 执行一趟压缩，返回压缩后的消息列表与（可能重建的）系统提示
                messages, active_system_prompt = agent._compress_context(
                    messages, system_message, approx_tokens=_preflight_tokens,
                    task_id=effective_task_id,
                )
                # Re-estimate now so size-only compression (same row count,
                # lower token count — e.g. summarising tool outputs) is
                # recognised as progress instead of being misread as
                # "Cannot compress further". Fixes #39548.
                # 压缩后重新估算 token，使"内容摘要型"压缩（条数不变但 token 降）也能被识别为进展
                _preflight_tokens = estimate_request_tokens_rough(
                    messages,
                    system_prompt=active_system_prompt or "",
                    tools=agent.tools or None,
                )
                # 若本趟既没减少条数也没显著降低 token，说明已无法继续压缩，跳出
                if not _compression_made_progress(
                    _orig_len, len(messages), _orig_tokens, _preflight_tokens
                ):
                    break  # Cannot compress further: neither rows nor tokens moved
                # 压缩成功改写了消息：原历史已失效，置空（实际相当于开了新会话快照）
                conversation_history = None
                # 压缩改变了消息结构，把相关重试计数器/状态一并清零，避免与旧消息错配
                agent._empty_content_retries = 0
                agent._thinking_prefill_retries = 0
                agent._last_content_with_tools = None
                agent._last_content_tools_all_housekeeping = False
                agent._mute_post_response = False
                # 若已压到阈值以下，无需再压，跳出
                if not _compressor.should_compress(_preflight_tokens):
                    break

    # Plugin hook: pre_llm_call (context injected into user message, not system prompt).
    # 插件 hook：pre_llm_call —— 插件返回的上下文会注入到用户消息（而非系统提示，以免破坏前缀缓存）
    plugin_user_context = ""
    try:
        # 延迟导入插件 hook 调度器，避免循环依赖
        from hermes_cli.plugins import invoke_hook as _invoke_hook
        # 触发所有注册的 pre_llm_call 插件，传入本轮的会话/任务/消息等上下文
        _pre_results = _invoke_hook(
            "pre_llm_call",
            session_id=agent.session_id,
            task_id=effective_task_id,
            turn_id=turn_id,
            user_message=original_user_message,
            conversation_history=list(messages),
            is_first_turn=(not bool(conversation_history)),
            model=agent.model,
            platform=getattr(agent, "platform", None) or "",
            sender_id=getattr(agent, "_user_id", None) or "",
        )
        # 收集各插件返回的上下文片段
        _ctx_parts: list[str] = []
        # 遍历每个插件的返回值
        for r in _pre_results:
            # 形式一：dict 且带非空 context 字段，取其 context
            if isinstance(r, dict) and r.get("context"):
                _ctx_parts.append(str(r["context"]))
            # 形式二：非空字符串，直接采用
            elif isinstance(r, str) and r.strip():
                _ctx_parts.append(r)
        # 若有片段，用空行拼接成最终的插件上下文
        if _ctx_parts:
            plugin_user_context = "\n\n".join(_ctx_parts)
    # 插件 hook 失败只记 warning，不影响主流程
    except Exception as exc:
        logger.warning("pre_llm_call hook failed: %s", exc)

    # Per-turn file-mutation verifier state.
    # 每轮的文件变更校验器状态：清空"本轮失败的文件改动"记录
    agent._turn_failed_file_mutations = {}

    # Record the execution thread so interrupt()/clear_interrupt() can scope
    # the tool-level interrupt signal to THIS agent's thread only.
    # 记录执行线程 ID，使 interrupt()/clear_interrupt() 的工具级中断信号只作用于本 agent 的线程
    agent._execution_thread_id = threading.current_thread().ident

    # Clear stale per-thread interrupt state, preserving a pending interrupt.
    # 清理本线程的陈旧中断状态，但要保留"待处理的中断请求"
    # 先把本线程的中断标志清为 False
    ra()._set_interrupt(False, agent._execution_thread_id)
    # 若存在待处理的中断请求，则重新置为 True（保留它）
    if agent._interrupt_requested:
        ra()._set_interrupt(True, agent._execution_thread_id)
        # 已落到线程标志上，清掉"信号待挂起"标记
        agent._interrupt_thread_signal_pending = False
    # 否则没有待处理中断，清空中断消息与待挂起标记
    else:
        agent._interrupt_message = None
        agent._interrupt_thread_signal_pending = False

    # Notify memory providers of the new turn (BEFORE prefetch_all).
    # 通知记忆 provider 新一轮开始（必须在 prefetch_all 之前调用）
    if agent._memory_manager:
        try:
            # 只有原始消息是字符串时才作为本轮文本传入，否则用空串
            _turn_msg = original_user_message if isinstance(original_user_message, str) else ""
            # 触发 on_turn_start 回调，告知当前轮次与消息
            agent._memory_manager.on_turn_start(agent._user_turn_count, _turn_msg)
        # 通知失败不影响主流程
        except Exception:
            pass

    # External memory provider: prefetch once before the tool loop.
    # 外部记忆 provider：在工具循环开始前预取一次，结果整轮复用
    ext_prefetch_cache = ""
    if agent._memory_manager:
        try:
            # 同样只在原始消息为字符串时作为查询，否则用空串
            _query = original_user_message if isinstance(original_user_message, str) else ""
            # 预取相关记忆，None 时回退为空串
            ext_prefetch_cache = agent._memory_manager.prefetch_all(_query) or ""
        # 预取失败不影响主流程
        except Exception:
            pass

    # 把前奏阶段产出的全部局部变量打包进 TurnContext，交还给主循环消费
    return TurnContext(
        user_message=user_message,
        original_user_message=original_user_message,
        messages=messages,
        conversation_history=conversation_history,
        active_system_prompt=active_system_prompt,
        effective_task_id=effective_task_id,
        turn_id=turn_id,
        current_turn_user_idx=current_turn_user_idx,
        should_review_memory=should_review_memory,
        plugin_user_context=plugin_user_context,
        ext_prefetch_cache=ext_prefetch_cache,
    )
