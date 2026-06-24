"""The agent conversation loop — extracted from ``run_agent.AIAgent``.

This is the biggest single chunk pulled out of ``run_agent.py``: the
roughly 3,900-line :func:`run_conversation` body that drives one user
turn through the agent (model call, tool dispatch, retries, fallbacks,
compression, post-turn hooks, background memory/skill review nudges).

The function takes the parent ``AIAgent`` instance as its first
argument (``agent``) and accesses its state via attribute lookup.
``_ra().AIAgent.run_conversation`` is now a thin forwarder.

Symbols that production code or tests patch on ``run_agent`` directly
(``handle_function_call``, ``_set_interrupt``, ``OpenAI``, ...) are
resolved through :func:`_ra` so those patches keep working.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import ssl
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from agent.codex_responses_adapter import _summarize_user_message_for_log
from agent.display import KawaiiSpinner
from agent.error_classifier import FailoverReason, classify_api_error
from agent.iteration_budget import IterationBudget
from agent.turn_context import build_turn_context
from agent.turn_retry_state import TurnRetryState
from agent.memory_manager import build_memory_context_block
from agent.message_sanitization import (
    _repair_tool_call_arguments,
    _sanitize_messages_non_ascii,
    _sanitize_messages_surrogates,
    _sanitize_structure_non_ascii,
    _sanitize_structure_surrogates,
    _sanitize_surrogates,
    _sanitize_tools_non_ascii,
    _strip_images_from_messages,
    _strip_non_ascii,
)
from agent.model_metadata import (
    MINIMUM_CONTEXT_LENGTH,
    estimate_messages_tokens_rough,
    estimate_request_tokens_rough,
    get_context_length_from_provider_error,
    parse_available_output_tokens_from_error,
    save_context_length,
)
from agent.process_bootstrap import _install_safe_stdio
from agent.prompt_caching import apply_anthropic_cache_control
from agent.retry_utils import jittered_backoff
from agent.trajectory import has_incomplete_scratchpad
from agent.usage_pricing import estimate_usage_cost, normalize_usage
from hermes_constants import PARTIAL_STREAM_STUB_ID
from hermes_logging import set_session_context
from tools.skill_provenance import set_current_write_origin
from utils import base_url_host_matches, env_var_enabled

logger = logging.getLogger(__name__)

# Stable prefix of the local interrupt status string emitted when a turn is
# cancelled while waiting on the provider. Surfaces (ACP, TUI) match on this
# to treat it as cancellation metadata rather than assistant prose.
INTERRUPT_WAITING_FOR_MODEL_PREFIX = "Operation interrupted: waiting for model response ("


# 从 provider 返回的图片报错里提取“最大允许尺寸（像素）”，用于后续自动缩图重试
def _image_error_max_dimension(error: Exception) -> Optional[int]:
    """Extract a provider-reported image dimension ceiling, if present."""
    # 收集异常对象本身及其 message/body 三处可能携带错误文本的字段
    parts = []
    for value in (
        error,
        getattr(error, "message", None),
        getattr(error, "body", None),
    ):
        # 只要该字段非空，就尝试转成字符串收集起来
        if value:
            try:
                parts.append(str(value))
            except Exception:
                # 转字符串失败则忽略该字段，保持容错
                pass
    # 把所有片段拼成一段小写文本，便于关键字匹配
    text = " ".join(parts).lower()
    # 若文本不同时包含图片/尺寸/最大允许尺寸三个关键词，说明不是图片尺寸超限错误，直接返回
    if "image" not in text or "dimension" not in text or "max allowed size" not in text:
        return None

    # 用正则抓取“max allowed size: N pixels”里的数字 N（3~5 位）
    match = re.search(r"max allowed size(?:\s+for [^:]+)?:\s*(\d{3,5})\s*pixels?", text)
    # 没匹配到具体数字则无法得知上限，返回 None
    if not match:
        return None
    # 把捕获到的数字串转成整数
    try:
        max_dimension = int(match.group(1))
    except ValueError:
        # 解析失败说明不是合法整数，放弃
        return None
    # 只接受合理范围内（512~8000）的上限，避免把异常数字误当成尺寸限制
    if 512 <= max_dimension <= 8000:
        return max_dimension
    return None


# 当 Ollama 加载模型时分配的运行时上下文太小、不足以支撑 Hermes 的工具调用时，返回一段面向用户的提示
def _ollama_context_limit_error(agent: Any, request_tokens: int) -> Optional[str]:
    """Return a user-facing error when Ollama is loaded with too little context."""
    # 没有工具就不存在“上下文不够放工具”的问题，直接返回
    if not getattr(agent, "tools", None):
        return None

    # 读取 Ollama 实际加载的运行时上下文长度
    runtime_ctx = getattr(agent, "_ollama_num_ctx", None)
    # 拿不到或非正整数则无法判断，跳过
    if not isinstance(runtime_ctx, int) or runtime_ctx <= 0:
        return None
    # 若运行时上下文已达到 Hermes 要求的最小值，说明没问题
    if runtime_ctx >= MINIMUM_CONTEXT_LENGTH:
        return None

    # 准备日志/提示用到的各项标识（模型、base_url、provider、工具数）
    model = getattr(agent, "model", "") or "the selected model"
    base_url = getattr(agent, "base_url", "") or "unknown base URL"
    provider = getattr(agent, "provider", "") or "unknown"
    tool_count = len(getattr(agent, "tools", None) or [])

    # 记一条 warning，把上下文不足的关键参数都打出来，便于排查
    logger.warning(
        "Ollama runtime context too small for Hermes tool use: "
        "model=%s provider=%s base_url=%s runtime_context=%d "
        "minimum_context=%d estimated_request_tokens=%d tool_count=%d "
        "session=%s",
        model,
        provider,
        base_url,
        runtime_ctx,
        MINIMUM_CONTEXT_LENGTH,
        request_tokens,
        tool_count,
        getattr(agent, "session_id", None) or "none",
    )

    # 返回带具体调参建议（num_ctx 65536 等）的人类可读错误文本
    return (
        f"Ollama loaded `{model}` with only {runtime_ctx:,} tokens of runtime "
        f"context, but Hermes needs at least {MINIMUM_CONTEXT_LENGTH:,} tokens "
        "for reliable tool use.\n\n"
        "Increase the Ollama context for this model and restart/reload the "
        "model before trying again. A known-good starting point is 65,536 "
        "tokens. In Hermes config, set `model.ollama_num_ctx: 65536` "
        "(and `model.context_length: 65536` if you also override the displayed "
        "model context). If you manage the model through an Ollama Modelfile, "
        "set `PARAMETER num_ctx 65536` there instead."
    )


# 延迟导入 run_agent 模块：这样测试/调用方对 run_agent 上符号的 monkeypatch 能传导到本文件代码路径
def _ra():
    """Lazy reference to ``run_agent`` so callers can patch
    ``run_agent.handle_function_call`` / ``run_agent._set_interrupt`` /
    ``run_agent.OpenAI`` and have those patches reach this code path.
    """
    # 仅在调用时才真正 import，避免循环导入并保留可被 patch 的间接寻址
    import run_agent
    return run_agent


# 生成一段 Nous 账户权益（entitlement）提示文本，告诉用户某能力是否可用/需开通
def _nous_entitlement_message(capability: str) -> str:
    try:
        # 从 Nous 账户模块导入查询与格式化函数
        from hermes_cli.nous_account import (
            format_nous_portal_entitlement_message,
            get_nous_portal_account_info,
        )

        # 强制拉取最新账户信息（force_fresh=True，绕过缓存）
        account_info = get_nous_portal_account_info(force_fresh=True)
        # 按指定能力格式化出一段面向用户的权益说明
        message = format_nous_portal_entitlement_message(
            account_info,
            capability=capability,
        )
        # 返回消息（None 时归一化为空串）
        return message or ""
    except Exception:
        # 任何失败都 fail-open 返回空串，不阻断主流程
        return ""


# 把上面的权益提示逐行打印给用户；有内容返回 True，否则 False
def _print_nous_entitlement_guidance(agent, capability: str) -> bool:
    # 先取得权益提示文本
    message = _nous_entitlement_message(capability)
    # 没有提示则直接返回 False（调用方据此决定是否走别的提示分支）
    if not message:
        return False
    # 逐行带 💡 前缀强制打印（force=True 即使非 verbose 也输出）
    for line in message.splitlines():
        agent._vprint(f"{agent.log_prefix}   💡 {line}", force=True)
    return True


# 判断当前 provider/base_url 是否指向 Nous 自家的推理服务
def _is_nous_inference_route(provider: str, base_url: str) -> bool:
    # provider 名规范化为小写后直接命中 "nous"
    provider = (provider or "").strip().lower()
    if provider == "nous":
        return True
    # 否则按 base_url 的主机名匹配 Nous 推理域名
    base = str(base_url or "")
    return (
        base_url_host_matches(base, "inference-api.nousresearch.com")
        or base_url_host_matches(base, "inference.nousresearch.com")
    )


# 生成“计费/额度/权益耗尽”的统一提示：Nous 路由走权益提示，其它 provider 给通用充值指引
def _billing_or_entitlement_message(
    *,
    capability: str,
    provider: str,
    base_url: str,
    model: str,
) -> str:
    # 若是 Nous 推理路由，复用 Nous 专用权益提示
    if _is_nous_inference_route(provider, base_url):
        return _nous_entitlement_message(capability)

    # 非 Nous：准备 provider/model 的显示名（缺省占位）
    provider_label = (provider or "").strip() or "the selected provider"
    model_label = (model or "").strip() or "the selected model"
    # 组装通用提示：说明额度耗尽 + 建议充值后重试
    lines = [
        (
            f"{provider_label} reported that billing, credits, or account "
            f"entitlement is exhausted for {model_label}."
        ),
        "Add credits or update billing with that provider, then retry.",
    ]
    # 若是 OpenRouter，额外附上其充值页面链接
    if base_url_host_matches(str(base_url or ""), "openrouter.ai"):
        lines.append("OpenRouter credits: https://openrouter.ai/settings/credits")
    # 通用建议：可临时用 /model 切换到别的 provider
    lines.append("You can switch providers temporarily with /model <model> --provider <provider>.")
    return "\n".join(lines)


# 把“计费/权益耗尽”提示逐行打印给用户
def _print_billing_or_entitlement_guidance(
    agent,
    *,
    capability: str,
    provider: str,
    base_url: str,
    model: str,
) -> bool:
    # 先按 provider/base_url 取得对应提示文本
    message = _billing_or_entitlement_message(
        capability=capability,
        provider=provider,
        base_url=base_url,
        model=model,
    )
    # 无提示返回 False
    if not message:
        return False
    # 逐行强制打印
    for line in message.splitlines():
        agent._vprint(f"{agent.log_prefix}   💡 {line}", force=True)
    return True


# 在重新核验“付费权益”后尝试刷新 Nous 运行时凭证（用于额度恢复后自动续上）
def _try_refresh_nous_paid_entitlement_credentials(agent) -> bool:
    """Refresh Nous runtime credentials after a fresh paid-entitlement check."""
    try:
        from hermes_cli.nous_account import get_nous_portal_account_info

        # 强制拉取最新账户信息
        account_info = get_nous_portal_account_info(force_fresh=True)
        # 若仍未获得付费服务访问权，不刷新凭证
        if account_info.paid_service_access is not True:
            return False
        # 已确认有付费权益，强制刷新 Nous 客户端凭证
        return agent._try_refresh_nous_client_credentials(
            force=True,
        )
    except Exception:
        # 任意异常都 fail-open 返回 False
        return False


# 恢复或重建系统提示词：优先从会话 DB 复用上轮 system prompt（让 Anthropic 前缀缓存命中），否则重新构建并落库
def _restore_or_build_system_prompt(agent, system_message, conversation_history):
    """Restore the cached system prompt from the session DB or build it fresh.

    Mutates ``agent._cached_system_prompt`` and persists a freshly-built
    prompt back to the session DB on first build.  Extracted from
    ``run_conversation`` so the prefix-cache restore path can be tested in
    isolation.

    Three-way state distinction for the stored row, surfaced via logs so
    silent prefix-cache misses are visible in ``agent.log``:

      * ``missing`` — no session row yet (legitimate first turn).
      * ``null``   — row exists, ``system_prompt`` column is NULL.
        Legacy session predating system-prompt persistence, or a migration
        leftover.  Warns when ``conversation_history`` is non-empty.
      * ``empty``  — row exists, ``system_prompt`` column is the empty
        string.  Indicates a previous-turn write that ran but stored
        nothing (silent persistence bug).  Always warns.
      * ``present`` — row exists with a usable prompt → reused verbatim.

    Read or write failures against the session DB log at WARNING (not
    DEBUG) so persistent issues (disk full, schema drift, lock contention)
    surface without needing verbose mode.  This used to be a debug-level
    log that silently broke prefix-cache reuse on the gateway path
    (which constructs a fresh ``AIAgent`` per turn and depends on this
    DB roundtrip).
    """
    # 初始化：尚未读到存储的 prompt，状态默认为 missing（首轮无会话行）
    stored_prompt = None
    stored_state = "missing"
    # 仅当是续写会话（有历史）且存在会话 DB 时，才尝试从库里恢复
    if conversation_history and agent._session_db:
        try:
            # 按 session_id 取回会话行
            session_row = agent._session_db.get_session(agent.session_id)
            if session_row is not None:
                # 读取存储的 system_prompt 列，区分 null/空串/有值三种状态
                raw_prompt = session_row.get("system_prompt")
                if raw_prompt is None:
                    # 列为 NULL：旧会话或迁移遗留
                    stored_state = "null"
                elif raw_prompt == "":
                    # 列为空串：上轮写入跑了但没存进东西（疑似静默 bug）
                    stored_state = "empty"
                else:
                    # 有可用 prompt，记为 present 并保存
                    stored_prompt = raw_prompt
                    stored_state = "present"
        except Exception as exc:
            # 读库失败用 warning 级别暴露（磁盘满/锁竞争等），并退化为重建
            logger.warning(
                "Session DB get_session failed for system-prompt restore "
                "(session=%s): %s. Falling back to fresh build — prefix "
                "cache will miss for this turn.",
                agent.session_id, exc,
            )

    # 存储的 prompt 存在且其 Model/Provider 身份与当前运行时一致：可原样复用
    if stored_prompt and _stored_prompt_matches_runtime(agent, stored_prompt):
        # Continuing session — reuse the exact system prompt from the
        # previous turn so the Anthropic cache prefix matches.
        # 直接复用上轮 prompt，使 Anthropic 缓存前缀完全匹配，命中缓存
        agent._cached_system_prompt = stored_prompt
        return
    # 存储的 prompt 存在但身份已变（切了模型/provider）：标记为 stale 并重建
    if stored_prompt:
        stored_state = "stale_runtime"
        logger.info(
            "Stored system prompt for session %s has stale runtime identity; "
            "rebuilding for model=%s provider=%s.",
            agent.session_id,
            getattr(agent, "model", "") or "",
            getattr(agent, "provider", "") or "",
        )

    # 续写会话但存储的 prompt 不可用（null/empty）：警告上轮写入路径可能有问题
    if conversation_history and stored_state in ("null", "empty"):
        # Continuing session whose stored prompt is unusable.  The
        # previous turn's write either never happened or wrote an empty
        # string — either way every turn now rebuilds and the prefix
        # cache misses every time.
        logger.warning(
            "Stored system prompt for session %s is %s; rebuilding "
            "from scratch this turn. Prefix cache will miss until "
            "the rebuild persists. Investigate the previous turn's "
            "update_system_prompt write path.",
            agent.session_id, stored_state,
        )

    # First turn of a new session (or recovering from a broken stored
    # prompt) — build from scratch.
    # 新会话首轮（或从损坏存储恢复）：从头构建系统提示并缓存
    agent._cached_system_prompt = agent._build_system_prompt(system_message)

    # Plugin hook: on_session_start — fired once when a brand-new
    # session is created (not on continuation).  Plugins can use this
    # to initialise session-scoped state (e.g. warm a memory cache).
    # 插件 hook：on_session_start（仅新会话触发一次），供插件初始化会话级状态
    try:
        from hermes_cli.plugins import invoke_hook as _invoke_hook
        _invoke_hook(
            "on_session_start",
            session_id=agent.session_id,
            model=agent.model,
            platform=getattr(agent, "platform", None) or "",
        )
    except Exception as exc:
        # hook 失败仅告警，不影响主流程
        logger.warning("on_session_start hook failed: %s", exc)

    # Cold-start credits seed (L3) — fallback for the first-turn path. The TUI/
    # 冷启动额度播种（L3）：首轮兜底，从账户接口预热 credits 状态以便后续触发额度告警
    # desktop build seeds at session OPEN (see seed_credits_at_session_start in
    # tui_gateway), so this call is usually a no-op there (idempotent: skips when
    # _credits_state already exists). For the plain CLI / any path that didn't seed
    # at build, it primes credits state from /api/oauth/account (or a fixture) on the
    # first turn so depletion / usage-band warnings fire. Fail-open inside the helper.
    try:
        from agent.credits_tracker import seed_credits_at_session_start

        # 幂等播种：若 _credits_state 已存在则内部跳过
        seed_credits_at_session_start(agent)
    except Exception:
        # 播种失败 fail-open，仅 debug 记录
        logger.debug("cold-start credits seed failed (fail-open)", exc_info=True)

    # Persist the system prompt snapshot in SQLite.  Failure here used
    # to log at DEBUG, which silently broke prefix-cache reuse on the
    # gateway path (fresh AIAgent per turn → reads from this row every
    # subsequent turn).
    # 把刚构建的系统提示落库 SQLite，供后续轮次（尤其每轮新建 AIAgent 的网关路径）复用以命中前缀缓存
    if agent._session_db:
        try:
            # 写入 system_prompt 列
            agent._session_db.update_system_prompt(agent.session_id, agent._cached_system_prompt)
        except Exception as exc:
            # 写库失败用 warning 暴露，否则后续轮会一直重建、缓存一直 miss
            logger.warning(
                "Session DB update_system_prompt failed for session %s: "
                "%s. Subsequent turns will rebuild the system prompt and "
                "miss the prefix cache.",
                agent.session_id, exc,
            )


# 判断已存储 prompt 里的 Model/Provider 行是否与当前运行时一致（不一致说明已过期，需重建）
def _stored_prompt_matches_runtime(agent, prompt: str) -> bool:
    """Return False when the persisted Model/Provider lines are stale."""

    # 从 prompt 文本里抽取形如 "Label: value" 的某一行的值（取最后一处匹配）
    def line_value(label: str) -> str:
        prefix = f"{label}:"
        value = ""
        for line in prompt.splitlines():
            if line.startswith(prefix):
                value = line[len(prefix):].strip()
        return value

    # 比较存储 Model 与当前 Model：都非空且不同则判定过期
    stored_model = line_value("Model")
    current_model = str(getattr(agent, "model", "") or "").strip()
    if stored_model and current_model and stored_model != current_model:
        return False

    # 比较存储 Provider 与当前 Provider：都非空且不同则判定过期
    stored_provider = line_value("Provider")
    current_provider = str(getattr(agent, "provider", "") or "").strip()
    if stored_provider and current_provider and stored_provider != current_provider:
        return False

    # 身份一致，可复用
    return True


# 根据“被截断/中断”的具体情形，生成提示模型“接着上次继续写”的续写引导语
def _get_continuation_prompt(is_partial_stub: bool, dropped_tools: Optional[List[str]] = None) -> str:
    # 情形一：流中断且有被丢弃的过大工具调用——提示拆分成多个更小的工具调用
    if is_partial_stub and dropped_tools:
        # 取前 3 个被丢弃的工具名拼成列表展示
        tool_list = ", ".join(dropped_tools[:3])
        return (
            "[System: Your previous tool call "
            f"({tool_list}) was too large and "
            "the stream timed out before it "
            "could be delivered. Do NOT retry "
            "the same tool call with the same "
            "large content. Instead, break the "
            "content into multiple smaller tool "
            "calls (e.g. use multiple patch calls "
            "or write smaller files). Each tool "
            "call's arguments must be under ~8K "
            "tokens to avoid stream timeouts.]"
        )
    # 情形二：流被网络错误中途切断（无具体工具）——提示从断点直接续写、不要重复
    elif is_partial_stub:
        return (
            "[System: The previous response was cut off by a "
            "network error mid-stream. Continue exactly where "
            "you left off. Do not restart or repeat prior text. "
            "Finish the answer directly.]"
        )
    # 情形三：被输出长度上限截断——提示从断点续写完成
    else:
        return (
            "[System: Your previous response was truncated by the output "
            "length limit. Continue exactly where you left off. Do not "
            "restart or repeat prior text. Finish the answer directly.]"
        )


# Shared recovery hint appended to every content-policy refusal message. Both
# the HTTP-200 refusal path (``finish_reason=content_filter``) and the
# exception path (a provider moderation error classified as
# ``content_policy_blocked``) end with the same actionable next steps, so they
# share one trailer to keep the guidance from drifting between the two sites.
_CONTENT_POLICY_RECOVERY_HINT = (
    "Try rephrasing the request, narrowing the context, or "
    "adding a fallback provider with `hermes fallback add`."
)


# 构造“内容策略拦截”导致的终止性回合结果（拦截对同一提示是确定性的，故不重试、直接结束本回合）
def _content_policy_blocked_result(
    messages: List[Dict],
    api_call_count: int,
    *,
    final_response: str,
    error_detail: str,
) -> Dict[str, Any]:
    """Build the terminal turn result for a content-policy block.

    A content-policy refusal is deterministic for the unchanged prompt, so the
    turn ends here (no retry). Both the HTTP-200 refusal handler and the
    exception-path handler return the identical shape — a failed, non-completed
    turn carrying the user-facing message and a ``content_policy_blocked:``
    prefixed error — so they funnel through this one builder.
    """
    # 返回失败、未完成的回合结果字典，error 带 content_policy_blocked: 前缀
    return {
        "final_response": final_response,
        "messages": messages,
        "api_calls": api_call_count,
        "completed": False,
        "failed": True,
        "error": f"content_policy_blocked: {error_detail}",
    }


# provider 故障转移后，同步刷新本次调用 api_messages 里的 system 消息（否则会一直用旧的模型身份）
def _sync_failover_system_message(agent, api_messages, active_system_prompt):
    """Refresh the in-flight system message after a provider failover.

    ``try_activate_fallback`` rewrites the ``Model:``/``Provider:`` identity
    lines on ``agent._cached_system_prompt`` (see
    ``rewrite_prompt_model_identity``) so the agent reports the model that is
    actually answering.  But the current call block's ``api_messages`` were
    built from the pre-failover prompt, and the retry loop rebuilds
    ``api_kwargs`` from that list each iteration — without this sync the
    whole turn (and every gateway turn, since fallback re-activates per
    message while the primary is down) ships the stale identity.

    Mutates ``api_messages[0]`` in place and returns the prompt to use as
    ``active_system_prompt`` for subsequent call-block rebuilds.
    """
    # 取故障转移后被重写过模型身份的缓存系统提示
    sp = getattr(agent, "_cached_system_prompt", None)
    # 不是有效字符串则无可同步，返回原来的 active_system_prompt
    if not isinstance(sp, str) or not sp:
        return active_system_prompt
    # 若 api_messages 第 0 条是 system，则就地更新其内容
    if api_messages and api_messages[0].get("role") == "system":
        effective = sp
        # 如有临时系统提示（ephemeral），追加到正式提示之后
        if agent.ephemeral_system_prompt:
            effective = (effective + "\n\n" + agent.ephemeral_system_prompt).strip()
        # 就地覆写第 0 条 system 消息内容
        api_messages[0]["content"] = effective
    # 返回新的系统提示，作为后续 call-block 重建时的 active_system_prompt
    return sp


# Hermes 核心对话主循环：驱动一轮用户输入走完“模型调用 → 工具执行 → 重试/故障转移/压缩 → 收尾”的全过程
def run_conversation(
    agent,
    user_message: str,
    system_message: str = None,
    conversation_history: List[Dict[str, Any]] = None,
    task_id: str = None,
    stream_callback: Optional[callable] = None,
    persist_user_message: Optional[str] = None,
    persist_user_timestamp: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Run a complete conversation with tool calling until completion.

    Args:
        user_message (str): The user's message/question
        system_message (str): Custom system message (optional, overrides ephemeral_system_prompt if provided)
        conversation_history (List[Dict]): Previous conversation messages (optional)
        task_id (str): Unique identifier for this task to isolate VMs between concurrent tasks (optional, auto-generated if not provided)
        stream_callback: Optional callback invoked with each text delta during streaming.
            Used by the TTS pipeline to start audio generation before the full response.
            When None (default), API calls use the standard non-streaming path.
        persist_user_message: Optional clean user message to store in
            transcripts/history when user_message contains API-only
            synthetic prefixes.
        persist_user_timestamp: Optional platform event timestamp to store
            as metadata on that persisted user message.
                or queuing follow-up prefetch work.

    Returns:
        Dict: Complete conversation result with final response and message history
    """
    # ── Per-turn setup (the prologue) ──
    # All once-per-turn setup — stdio guarding, retry-counter resets, user
    # message sanitization, todo/nudge hydration, system-prompt restore-or-
    # build, crash-resilience persistence, preflight compression, the
    # ``pre_llm_call`` plugin hook, and external-memory prefetch — lives in
    # ``build_turn_context``.  It mutates ``agent`` exactly as the inline code
    # did and returns the locals the loop below reads back.  See
    # ``agent/turn_context.py``.
    # 每轮前奏：把所有“每轮一次”的准备工作（stdio 守护、计数器重置、消毒用户消息、
    # 恢复/构建系统提示、崩溃持久化、预压缩、pre_llm_call 插件 hook、外部记忆预取）
    # 都集中到 build_turn_context 里完成，返回一个上下文对象供主循环解包使用
    _ctx = build_turn_context(
        agent,
        user_message,
        system_message,
        conversation_history,
        task_id,
        stream_callback,
        persist_user_message,
        persist_user_timestamp,
        restore_or_build_system_prompt=_restore_or_build_system_prompt,
        install_safe_stdio=_install_safe_stdio,
        sanitize_surrogates=_sanitize_surrogates,
        summarize_user_message_for_log=_summarize_user_message_for_log,
        set_session_context=set_session_context,
        set_current_write_origin=set_current_write_origin,
        ra=_ra,
    )
    # 把前奏返回的上下文逐项解包成本函数的局部变量
    user_message = _ctx.user_message
    # 原始用户消息（可能含合成前缀，用于持久化时还原干净版本）
    original_user_message = _ctx.original_user_message
    # 本轮要发给模型的完整消息列表
    messages = _ctx.messages
    conversation_history = _ctx.conversation_history
    # 本轮生效的系统提示
    active_system_prompt = _ctx.active_system_prompt
    # 用于隔离并发任务 VM 的有效 task_id
    effective_task_id = _ctx.effective_task_id
    turn_id = _ctx.turn_id
    # 本轮用户消息在 messages 中的索引（用于在该位置注入临时上下文）
    current_turn_user_idx = _ctx.current_turn_user_idx
    # 是否在轮末触发记忆回顾
    _should_review_memory = _ctx.should_review_memory
    # 插件 pre_llm_call 注入的用户级上下文
    _plugin_user_context = _ctx.plugin_user_context
    # 外部记忆预取缓存
    _ext_prefetch_cache = _ctx.ext_prefetch_cache

    # Main conversation loop counters (pure locals consumed by the loop below).
    # 主循环计数器/状态（纯局部变量，供下方循环读写）
    api_call_count = 0
    final_response = None
    # 是否被用户中断
    interrupted = False
    # 是否失败
    failed = False
    # Codex 确认续写次数
    codex_ack_continuations = 0
    # 因 length 截断而续写的重试次数
    length_continue_retries = 0
    # 因工具调用被截断而重试的次数
    truncated_tool_call_retries = 0
    # 累积的被截断响应片段（续写时拼接）
    truncated_response_parts: List[str] = []
    # 上下文压缩尝试次数
    compression_attempts = 0
    _turn_exit_reason = "unknown"  # Diagnostic: why the loop ended

    # Optional opt-in runtime: if api_mode == codex_app_server, hand the
    # turn to the codex app-server subprocess (terminal/file ops/patching
    # all run inside Codex). Default Hermes path is bypassed entirely.
    # See agent/transports/codex_app_server_session.py for the adapter
    # and references/codex-app-server-runtime.md for the rationale.
    # 可选运行时：若 api_mode 为 codex_app_server，则整轮交给 Codex 子进程处理，跳过默认 Hermes 路径
    if agent.api_mode == "codex_app_server":
        return agent._run_codex_app_server_turn(
            user_message=user_message,
            original_user_message=original_user_message,
            messages=messages,
            effective_task_id=effective_task_id,
            should_review_memory=_should_review_memory,
        )

    # ── 外层主循环 ── 条件：未超最大迭代数且迭代预算尚有余量；或处于“宽限调用”状态
    while (api_call_count < agent.max_iterations and agent.iteration_budget.remaining > 0) or agent._budget_grace_call:
        # Reset per-turn checkpoint dedup so each iteration can take one snapshot
        # 每次迭代重置检查点去重，使本次迭代最多拍一张快照
        agent._checkpoint_mgr.new_turn()

        # Check for interrupt request (e.g., user sent new message)
        # 检查是否有中断请求（例如用户又发了新消息）
        if agent._interrupt_requested:
            # 标记中断、记录退出原因并提示后跳出循环
            interrupted = True
            _turn_exit_reason = "interrupted_by_user"
            if not agent.quiet_mode:
                agent._safe_print("\n⚡ Breaking out of tool loop due to interrupt...")
            break

        # 进入新一次 API 调用：递增计数并刷新活动时间戳
        api_call_count += 1
        agent._api_call_count = api_call_count
        agent._touch_activity(f"starting API call #{api_call_count}")

        # Grace call: the budget is exhausted but we gave the model one
        # more chance.  Consume the grace flag so the loop exits after
        # this iteration regardless of outcome.
        # 宽限调用：预算已耗尽但额外给模型一次机会；用掉宽限标志，使本次后无论结果都退出
        if agent._budget_grace_call:
            agent._budget_grace_call = False
        # 否则正常消费一次迭代预算；若消费失败说明预算耗尽，退出循环
        elif not agent.iteration_budget.consume():
            _turn_exit_reason = "budget_exhausted"
            if not agent.quiet_mode:
                agent._safe_print(f"\n⚠️  Iteration budget exhausted ({agent.iteration_budget.used}/{agent.iteration_budget.max_total} iterations used)")
            break

        # Fire step_callback for gateway hooks (agent:step event)
        # 触发 step_callback（网关的 agent:step 事件钩子）
        if agent.step_callback is not None:
            try:
                # 反向扫描 messages，找出最近一次带 tool_calls 的 assistant 消息，构造上一批工具的摘要
                prev_tools = []
                for _idx, _m in enumerate(reversed(messages)):
                    if _m.get("role") == "assistant" and _m.get("tool_calls"):
                        # 计算该 assistant 在正向索引中的下一条位置
                        _fwd_start = len(messages) - _idx
                        # 收集紧随其后的 tool 结果，按 tool_call_id 建映射
                        _results_by_id = {}
                        for _tm in messages[_fwd_start:]:
                            # 一旦遇到非 tool 消息即停止收集
                            if _tm.get("role") != "tool":
                                break
                            _tcid = _tm.get("tool_call_id")
                            if _tcid:
                                _results_by_id[_tcid] = _tm.get("content", "")
                        # 组装每个工具调用的 名称/结果/参数 三元组
                        prev_tools = [
                            {
                                "name": tc["function"]["name"],
                                "result": _results_by_id.get(tc.get("id")),
                                "arguments": tc["function"].get("arguments"),
                            }
                            for tc in _m["tool_calls"]
                            if isinstance(tc, dict)
                        ]
                        # 找到最近一批即可，跳出反向扫描
                        break
                # 把当前调用序号与上一批工具回传给回调
                agent.step_callback(api_call_count, prev_tools)
            except Exception as _step_err:
                # 回调出错只记 debug，不影响主流程
                logger.debug("step_callback error (iteration %s): %s", api_call_count, _step_err)

        # Track tool-calling iterations for skill nudge.
        # Counter resets whenever skill_manage is actually used.
        # 统计自上次使用 skill_manage 以来的迭代数，达到间隔时提醒用户用 skill
        if (agent._skill_nudge_interval > 0
                and "skill_manage" in agent.valid_tool_names):
            agent._iters_since_skill += 1
        
        # ── Pre-API-call /steer drain ──────────────────────────────────
        # If a /steer arrived during the previous API call (while the model
        # was thinking), drain it now — before we build api_messages — so
        # the model sees the steer text on THIS iteration.  Without this,
        # steers sent during an API call only land after the NEXT tool batch,
        # which may never come if the model returns a final response.
        #
        # We scan backwards for the last tool-role message in the messages
        # list.  If found, the steer is appended there.  If not (first
        # iteration, no tools yet), the steer stays pending for the next
        # tool batch — injecting into a user message would break role
        # alternation, and there's no tool output to piggyback on.
        # 排空在上次 API 调用期间到达的待处理 /steer 指令
        _pre_api_steer = agent._drain_pending_steer()
        if _pre_api_steer:
            # 标记是否成功注入
            _injected = False
            # 反向查找最后一条 tool 消息，把 steer 文本附加到其内容上
            for _si in range(len(messages) - 1, -1, -1):
                _sm = messages[_si]
                if isinstance(_sm, dict) and _sm.get("role") == "tool":
                    from agent.prompt_builder import format_steer_marker
                    # 把 steer 文本格式化为标记
                    marker = format_steer_marker(_pre_api_steer)
                    existing = _sm.get("content", "")
                    # 纯文本内容：直接拼接标记
                    if isinstance(existing, str):
                        _sm["content"] = existing + marker
                    else:
                        # Multimodal content blocks — append text block
                        # 多模态内容块：追加一个 text 块
                        try:
                            blocks = list(existing) if existing else []
                            blocks.append({"type": "text", "text": marker})
                            _sm["content"] = blocks
                        except Exception:
                            pass
                    _injected = True
                    logger.debug(
                        "Pre-API-call steer drain: injected into tool msg at index %d",
                        _si,
                    )
                    # 注入成功即停止
                    break
            if not _injected:
                # No tool message to inject into — put it back so
                # the post-tool-execution drain picks it up later.
                # 没有可注入的 tool 消息：把 steer 放回待处理队列，留给工具执行后再排空
                _lock = getattr(agent, "_pending_steer_lock", None)
                # 有锁则在锁内安全地追加/写回
                if _lock is not None:
                    with _lock:
                        if agent._pending_steer:
                            agent._pending_steer = agent._pending_steer + "\n" + _pre_api_steer
                        else:
                            agent._pending_steer = _pre_api_steer
                else:
                    # 无锁则直接读写（追加或新建）
                    existing = getattr(agent, "_pending_steer", None)
                    agent._pending_steer = (existing + "\n" + _pre_api_steer) if existing else _pre_api_steer

        # Prepare messages for API call
        # If we have an ephemeral system prompt, prepend it to the messages
        # Note: Reasoning is embedded in content via <think> tags for trajectory storage.
        # However, providers like Moonshot AI require a separate 'reasoning_content' field
        # on assistant messages with tool_calls. We handle both cases here.
        # 取请求级 logger（优先用 agent.logger）
        request_logger = getattr(agent, "logger", None) or logging.getLogger(__name__)
        # 请求前消毒/修复损坏的 tool_call 参数（如非法 JSON）
        repaired_tool_calls = agent._sanitize_tool_call_arguments(
            messages,
            logger=request_logger,
            session_id=agent.session_id,
        )
        # 若有修复则记一条 info
        if repaired_tool_calls > 0:
            request_logger.info(
                "Sanitized %s corrupted tool_call arguments before request (session=%s)",
                repaired_tool_calls,
                agent.session_id or "-",
            )

        # Defensive: repair malformed role-alternation before API call.
        # Catches cases where the history got wedged into a
        # ``tool → user`` or ``user → user`` tail (e.g. after empty-
        # response scaffolding was stripped and a new user message
        # landed after an orphan tool result). Most providers return
        # empty content on malformed sequences, which would otherwise
        # retrigger the empty-retry loop indefinitely.
        # repair_message_sequence_with_cursor also recomputes the SessionDB
        # flush cursor (_last_flushed_db_idx) when repair compacts the list,
        # so the turn-end flush doesn't skip the assistant/tool chain (#44837).
        # 请求前修复角色交替异常（如 tool→user / user→user 这类卡死序列），并同步刷新 DB flush 游标
        from agent.agent_runtime_helpers import repair_message_sequence_with_cursor
        repaired_seq = repair_message_sequence_with_cursor(agent, messages)
        # 若有修复则记一条 info
        if repaired_seq > 0:
            request_logger.info(
                "Repaired %s message-alternation violations before request (session=%s)",
                repaired_seq,
                agent.session_id or "-",
            )

        # 基于 messages 构建真正发给 API 的 api_messages（逐条拷贝再做发送前处理）
        api_messages = []
        for idx, msg in enumerate(messages):
            # 拷贝一份，避免污染内部 messages
            api_msg = msg.copy()

            # Inject ephemeral context into the current turn's user message.
            # Sources: memory manager prefetch + plugin pre_llm_call hooks
            # with target="user_message" (the default).  Both are
            # API-call-time only — the original message in `messages` is
            # never mutated, so nothing leaks into session persistence.
            # 仅对“本轮用户消息”注入临时上下文（外部记忆预取 + 插件 user_message 上下文）
            if idx == current_turn_user_idx and msg.get("role") == "user":
                _injections = []
                # 外部记忆预取：构建带围栏的记忆上下文块
                if _ext_prefetch_cache:
                    _fenced = build_memory_context_block(_ext_prefetch_cache)
                    if _fenced:
                        _injections.append(_fenced)
                # 插件注入的用户级上下文
                if _plugin_user_context:
                    _injections.append(_plugin_user_context)
                # 仅修改 api_msg 副本的内容，原始 messages 不变（避免泄漏进持久化）
                if _injections:
                    _base = api_msg.get("content", "")
                    if isinstance(_base, str):
                        api_msg["content"] = _base + "\n\n" + "\n\n".join(_injections)

            # For ALL assistant messages, pass reasoning back to the API
            # This ensures multi-turn reasoning context is preserved
            # 把所有 assistant 消息的 reasoning 回传给 API，保留多轮推理上下文
            agent._copy_reasoning_content_for_api(msg, api_msg)

            # Remove 'reasoning' field - it's for trajectory storage only
            # We've copied it to 'reasoning_content' for the API above
            # 删除仅用于轨迹存储的 reasoning 字段（上面已复制到 reasoning_content）
            if "reasoning" in api_msg:
                api_msg.pop("reasoning")
            # Remove finish_reason - not accepted by strict APIs (e.g. Mistral)
            # 删除 finish_reason（严格 API 如 Mistral 不接受该字段）
            if "finish_reason" in api_msg:
                api_msg.pop("finish_reason")
            # Strip internal thinking-prefill marker
            # 去掉内部 thinking-prefill 标记字段
            api_msg.pop("_thinking_prefill", None)
            # Strip Codex Responses API fields (call_id, response_item_id) for
            # strict providers like Mistral, Fireworks, etc. that reject unknown fields.
            # Uses new dicts so the internal messages list retains the fields
            # for Codex Responses compatibility.
            # 对严格 provider 剥离 Codex Responses API 专有字段（call_id 等未知字段会被拒）
            if agent._should_sanitize_tool_calls():
                agent._sanitize_tool_calls_for_strict_api(api_msg, model=agent.model)
            # Keep 'reasoning_details' - OpenRouter uses this for multi-turn reasoning context
            # The signature field helps maintain reasoning continuity
            # 保留 reasoning_details（OpenRouter 用它维持多轮推理连续性）；处理完把该消息加入 api_messages
            api_messages.append(api_msg)

        # Build the final system message: cached prompt + ephemeral system prompt.
        # Ephemeral additions are API-call-time only (not persisted to session DB).
        # External recall context is injected into the user message, not the system
        # prompt, so the stable cache prefix remains unchanged.
        #
        # NOTE: Plugin context from pre_llm_call hooks is injected into the
        # user message (see injection block above), NOT the system prompt.
        # This is intentional — system prompt modifications break the prompt
        # cache prefix.  The system prompt is reserved for Hermes internals.
        #
        # Hermes invariant: the system prompt is built ONCE per session
        # (cached on ``_cached_system_prompt``) and replayed verbatim on
        # every turn.  We send it as a single content string so the
        # bytes are byte-stable across turns and upstream prompt caches
        # stay warm.
        # 组装最终系统消息：缓存的稳定提示 + 临时系统提示（临时部分只在调用时拼接、不落库）
        effective_system = active_system_prompt or ""
        if agent.ephemeral_system_prompt:
            effective_system = (effective_system + "\n\n" + agent.ephemeral_system_prompt).strip()
        # 作为单条 system 消息插到 api_messages 最前，保证跨轮字节稳定以命中上游缓存
        if effective_system:
            api_messages = [{"role": "system", "content": effective_system}] + api_messages

        # Inject ephemeral prefill messages right after the system prompt
        # but before conversation history. Same API-call-time-only pattern.
        # 在 system 之后、对话历史之前插入临时 prefill 消息（同样只在调用时生效）
        if agent.prefill_messages:
            # 若已有 system 则偏移 1，避免插到 system 前面
            sys_offset = 1 if (api_messages and api_messages[0].get("role") == "system") else 0
            for idx, pfm in enumerate(agent.prefill_messages):
                api_messages.insert(sys_offset + idx, pfm.copy())

        # Apply Anthropic prompt caching for Claude models on native
        # Anthropic, OpenRouter, and third-party Anthropic-compatible
        # gateways. Auto-detected: if ``_use_prompt_caching`` is set,
        # inject cache_control breakpoints (system + last 3 messages)
        # to reduce input token costs by ~75% on multi-turn
        # conversations.
        # 对 Anthropic/兼容网关上的 Claude 模型应用 prompt 缓存断点，降低多轮输入 token 成本
        if agent._use_prompt_caching:
            api_messages = apply_anthropic_cache_control(
                api_messages,
                cache_ttl=agent._cache_ttl,
                native_anthropic=agent._use_native_cache_layout,
            )

        # Safety net: strip orphaned tool results / add stubs for missing
        # results before sending to the API.  Runs unconditionally — not
        # gated on context_compressor — so orphans from session loading or
        # manual message manipulation are always caught.
        # 兜底消毒：去除孤立的 tool 结果、为缺失结果补桩，无条件执行以兜住会话加载/手动改动产生的孤儿
        api_messages = agent._sanitize_api_messages(api_messages)

        # Drop thinking-only assistant turns (reasoning but no visible
        # output and no tool_calls) and merge any adjacent user messages
        # left behind. Prevents Anthropic 400s ("The final block in an
        # assistant message cannot be `thinking`.") and equivalent errors
        # from third-party Anthropic-compatible gateways that can't replay
        # a thinking-only turn. Runs on the per-call copy only — the
        # stored conversation history keeps the reasoning block for the
        # UI transcript and session persistence.
        # 剥离“只有 thinking、无可见输出且无 tool_calls”的 assistant 轮并合并相邻 user，避免 Anthropic 400
        api_messages = agent._drop_thinking_only_and_merge_users(
            api_messages,
            drop_codex_reasoning_items=agent.api_mode != "codex_responses",
        )

        # Normalize message whitespace and tool-call JSON for consistent
        # prefix matching.  Ensures bit-perfect prefixes across turns,
        # which enables KV cache reuse on local inference servers
        # (llama.cpp, vLLM, Ollama) and improves cache hit rates for
        # cloud providers.  Operates on api_messages (the API copy) so
        # the original conversation history in `messages` is untouched.
        # 规范空白：把字符串内容首尾空白去掉，使跨轮前缀字节一致以复用 KV 缓存
        for am in api_messages:
            if isinstance(am.get("content"), str):
                am["content"] = am["content"].strip()
        # 规范工具调用 JSON：紧凑 + 键排序，保证序列化字节稳定
        for am in api_messages:
            tcs = am.get("tool_calls")
            # 没有 tool_calls 的消息跳过
            if not tcs:
                continue
            new_tcs = []
            for tc in tcs:
                if isinstance(tc, dict) and "function" in tc:
                    try:
                        # 解析参数 JSON 再用紧凑分隔符 + sort_keys 重新序列化
                        args_obj = json.loads(tc["function"]["arguments"])
                        tc = {**tc, "function": {
                            **tc["function"],
                            "arguments": json.dumps(
                                args_obj, separators=(",", ":"),
                                sort_keys=True,
                            ),
                        }}
                    except Exception:
                        # 解析失败（参数本身坏了）则走修复函数尽力修正
                        tc["function"]["arguments"] = _repair_tool_call_arguments(
                            tc["function"]["arguments"],
                            tc["function"].get("name", "?"),
                        )
                new_tcs.append(tc)
            # 写回规范化后的 tool_calls
            am["tool_calls"] = new_tcs

        # Proactively strip any surrogate characters before the API call.
        # Models served via Ollama (Kimi K2.5, GLM-5, Qwen) can return
        # lone surrogates (U+D800-U+DFFF) that crash json.dumps() inside
        # the OpenAI SDK. Sanitizing here prevents the 3-retry cycle.
        # 调用前主动剥除孤立代理字符（surrogate），否则会让 OpenAI SDK 内的 json.dumps 崩溃
        _sanitize_messages_surrogates(api_messages)

        # Calculate approximate request size for logging
        # 估算本次请求大小：总字符数、消息 token 数、含工具的整请求 token 数
        total_chars = sum(len(str(msg)) for msg in api_messages)
        approx_tokens = estimate_messages_tokens_rough(api_messages)
        approx_request_tokens = estimate_request_tokens_rough(
            api_messages, tools=agent.tools or None
        )

        # 校验 Ollama 运行时上下文是否足够；不足则给出错误并提前结束本轮
        _runtime_context_error = _ollama_context_limit_error(
            agent, approx_request_tokens
        )
        if _runtime_context_error:
            # 把错误作为最终响应、标记失败并记录退出原因
            final_response = _runtime_context_error
            failed = True
            _turn_exit_reason = "ollama_runtime_context_too_small"
            # 将错误以 assistant 消息追加进历史并发状态
            messages.append({"role": "assistant", "content": final_response})
            agent._emit_status("❌ Ollama runtime context is too small for Hermes tool use")
            # 这次没真正发起调用，回退计数
            api_call_count -= 1
            agent._api_call_count = api_call_count
            # 退还本次迭代预算（容错）
            try:
                agent.iteration_budget.refund()
            except Exception:
                pass
            break

        # Thinking spinner for quiet mode (animated during API call)
        # 安静模式下的“思考中”动画 spinner（API 调用期间显示）
        thinking_spinner = None
        
        # 非安静模式：打印本次调用序号、请求大小与可用工具数
        if not agent.quiet_mode:
            agent._vprint(f"\n{agent.log_prefix}🔄 Making API call #{api_call_count}/{agent.max_iterations}...")
            agent._vprint(f"{agent.log_prefix}   📊 Request size: {len(api_messages)} messages, ~{approx_tokens:,} tokens (~{total_chars:,} chars)")
            agent._vprint(f"{agent.log_prefix}   🔧 Available tools: {len(agent.tools) if agent.tools else 0}")
        else:
            # Animated thinking spinner in quiet mode
            # 安静模式：随机挑一个表情/动词显示思考动画
            face = random.choice(KawaiiSpinner.get_thinking_faces())
            verb = random.choice(KawaiiSpinner.get_thinking_verbs())
            if agent.thinking_callback:
                # CLI TUI mode: use prompt_toolkit widget instead of raw spinner
                # (works in both streaming and non-streaming modes)
                # TUI 模式：用 prompt_toolkit 组件而非裸 spinner
                agent.thinking_callback(f"{face} {verb}...")
            elif not agent._has_stream_consumers() and agent._should_start_quiet_spinner():
                # Raw KawaiiSpinner only when no streaming consumers and the
                # spinner output has a safe sink.
                # 仅当无流式消费者且输出有安全去处时才启动裸 spinner
                spinner_type = random.choice(['brain', 'sparkle', 'pulse', 'moon', 'star'])
                thinking_spinner = KawaiiSpinner(f"{face} {verb}...", spinner_type=spinner_type, print_fn=agent._print_fn)
                thinking_spinner.start()

        # Log request details if verbose
        # verbose 模式下记录请求细节
        if agent.verbose_logging:
            logging.debug(f"API Request - Model: {agent.model}, Messages: {len(messages)}, Tools: {len(agent.tools) if agent.tools else 0}")
            logging.debug(f"Last message role: {messages[-1]['role'] if messages else 'none'}")
            logging.debug(f"Total message size: ~{approx_tokens:,} tokens")
        
        # 记录 API 起始时间并初始化内层重试循环状态
        api_start_time = time.time()
        retry_count = 0
        max_retries = agent._api_max_retries
        # 用 TurnRetryState 记录各类一次性恢复尝试是否已用过
        _retry = TurnRetryState()
        max_compression_attempts = 3

        finish_reason = "stop"
        response = None  # Guard against UnboundLocalError if all retries fail
        api_kwargs = None  # Guard against UnboundLocalError in except handler
        # 为本次 API 调用生成唯一请求 id
        api_request_id = f"{turn_id}:api:{api_call_count}"
        agent._current_api_request_id = api_request_id

        # ── 内层重试循环 ── 同一次 API 调用在此循环内可多次尝试（错误恢复/故障转移/压缩重启等）
        while retry_count < max_retries:
            # ── Nous Portal rate limit guard ──────────────────────
            # If another session already recorded that Nous is rate-
            # limited, skip the API call entirely.  Each attempt
            # (including SDK-level retries) counts against RPH and
            # deepens the rate limit hole.
            # 仅 Nous provider：检查是否已被其它会话标记为限流
            if agent.provider == "nous":
                try:
                    from agent.nous_rate_guard import (
                        nous_rate_limit_remaining,
                        format_remaining as _fmt_nous_remaining,
                    )
                    # 查询限流剩余时间
                    _nous_remaining = nous_rate_limit_remaining()
                    # 仍在限流窗口内：构造提示，避免再发请求加深限流
                    if _nous_remaining is not None and _nous_remaining > 0:
                        _nous_msg = (
                            f"Nous Portal rate limit active — "
                            f"resets in {_fmt_nous_remaining(_nous_remaining)}."
                        )
                        agent._buffer_vprint(
                            f"⏳ {_nous_msg} Trying fallback..."
                        )
                        agent._buffer_status(f"⏳ {_nous_msg}")
                        # 尝试切换到备用 provider；成功则同步 system 消息并重置内层重试状态后重来
                        if agent._try_activate_fallback():
                            active_system_prompt = _sync_failover_system_message(
                                agent, api_messages, active_system_prompt)
                            retry_count = 0
                            compression_attempts = 0
                            _retry.primary_recovery_attempted = False
                            continue
                        # No fallback available — surface buffered context
                        # so user sees the rate-limit message that led here.
                        # 无备用可用：刷出缓冲状态、持久化会话并直接返回失败结果
                        agent._flush_status_buffer()
                        agent._persist_session(messages, conversation_history)
                        return {
                            "final_response": (
                                f"⏳ {_nous_msg}\n\n"
                                "No fallback provider available. "
                                "Try again after the reset, or add a "
                                "fallback provider in config.yaml."
                            ),
                            "messages": messages,
                            "api_calls": api_call_count,
                            "completed": False,
                            "failed": True,
                            "error": _nous_msg,
                        }
                except ImportError:
                    # 限流守卫模块不可用则忽略
                    pass
                except Exception:
                    pass  # Never let rate guard break the agent loop

            # 真正发起 API 调用的 try 块
            try:
                # 重置流式投递追踪状态
                agent._reset_stream_delivery_tracking()
                # api_messages is built once, before this retry loop, while the
                # primary provider is active.  A mid-conversation fallback can
                # switch to a require-side provider (DeepSeek / Kimi / MiMo) that
                # rejects assistant turns lacking reasoning_content.  Re-apply the
                # echo-back pad for the *current* provider here (idempotent no-op
                # unless the active provider needs it) so the fallback request
                # isn't sent with stale, primary-shaped reasoning fields.
                # 为当前（可能是故障转移后的）provider 重新套用 reasoning 回显补丁，避免发送过期的推理字段
                agent._reapply_reasoning_echo_for_provider(api_messages)
                # 构建发给客户端的 api_kwargs
                api_kwargs = agent._build_api_kwargs(api_messages)
                # 若强制 ASCII 负载，则把结构里的非 ASCII 清掉
                if agent._force_ascii_payload:
                    _sanitize_structure_non_ascii(api_kwargs)
                # Codex Responses 模式：交给对应 transport 做预检处理
                if agent.api_mode == "codex_responses":
                    api_kwargs = agent._get_transport().preflight_kwargs(api_kwargs, allow_stream=False)
                # 应用 LLM 请求中间件（可改写 payload，并保留原始 payload 与 trace）
                try:
                    from hermes_cli.middleware import apply_llm_request_middleware

                    _llm_request_mw = apply_llm_request_middleware(
                        api_kwargs,
                        task_id=effective_task_id,
                        turn_id=turn_id,
                        api_request_id=api_request_id,
                        session_id=agent.session_id or "",
                        platform=agent.platform or "",
                        model=agent.model,
                        provider=agent.provider,
                        base_url=agent.base_url,
                        api_mode=agent.api_mode,
                        api_call_count=api_call_count,
                    )
                    # 取中间件处理后的 payload、原始 payload 与执行 trace
                    api_kwargs = _llm_request_mw.payload
                    _original_api_kwargs = _llm_request_mw.original_payload
                    _llm_middleware_trace = _llm_request_mw.trace
                except Exception:
                    # 中间件不可用/出错则退化为原始 payload，trace 置空
                    _original_api_kwargs = dict(api_kwargs)
                    _llm_middleware_trace = []

                # 触发 pre_api_request 插件 hook（仅在已注册该 hook 时）
                try:
                    from hermes_cli.plugins import (
                        has_hook,
                        invoke_hook as _invoke_hook,
                    )
                    if has_hook("pre_api_request"):
                        # 取请求消息列表：优先 messages，其次 input，最后回退到 api_messages
                        request_messages = api_kwargs.get("messages")
                        if not isinstance(request_messages, list):
                            request_messages = api_kwargs.get("input")
                        if not isinstance(request_messages, list):
                            request_messages = api_messages
                        # Shallow-copy the outer list so plugins that retain the
                        # reference for async snapshotting don't observe later
                        # mutations of api_messages.  The inner dicts are not
                        # mutated by the agent loop, so a shallow copy is
                        # sufficient; a deepcopy would walk every tool result
                        # and base64 image on every API call.
                        #
                        # The ``request_messages`` and ``conversation_history``
                        # kwargs below are pre-existing raw passthroughs
                        # consumed by the bundled langfuse plugin
                        # (``plugins/observability/langfuse/__init__.py:_coerce_request_messages``).
                        # They predate ``request`` and are intentionally NOT
                        # sanitised — secrets are not expected here because
                        # ``api_kwargs`` is the same object passed to the
                        # provider client.  New consumers should read the
                        # sanitised view from ``request["body"]["messages"]``.
                        # 生成给 hook 的（已消毒）请求负载视图
                        _request_payload = agent._api_request_payload_for_hook(api_kwargs)
                        # 调用 pre_api_request hook，把本次请求的各项元数据传过去
                        _invoke_hook(
                            "pre_api_request",
                            task_id=effective_task_id,
                            turn_id=turn_id,
                            api_request_id=api_request_id,
                            session_id=agent.session_id or "",
                            user_message=original_user_message,
                            conversation_history=list(messages),
                            platform=agent.platform or "",
                            model=agent.model,
                            provider=agent.provider,
                            base_url=agent.base_url,
                            api_mode=agent.api_mode,
                            api_call_count=api_call_count,
                            request_messages=list(request_messages)
                            if isinstance(request_messages, list)
                            else [],
                            message_count=len(api_messages),
                            tool_count=len(agent.tools or []),
                            approx_input_tokens=approx_tokens,
                            request_char_count=total_chars,
                            max_tokens=agent.max_tokens,
                            started_at=api_start_time,
                            middleware_trace=list(_llm_middleware_trace),
                            request=_request_payload,
                        )
                except Exception:
                    # hook 失败不影响主流程
                    pass

                # 若开启了请求转储环境变量，dump 一份请求用于调试
                if env_var_enabled("HERMES_DUMP_REQUESTS"):
                    agent._dump_api_request_debug(api_kwargs, reason="preflight")

                # Always prefer the streaming path — even without stream
                # consumers.  Streaming gives us fine-grained health
                # checking (90s stale-stream detection, 60s read timeout)
                # that the non-streaming path lacks.  Without this,
                # subagents and other quiet-mode callers can hang
                # indefinitely when the provider keeps the connection
                # alive with SSE pings but never delivers a response.
                # The streaming path is a no-op for callbacks when no
                # consumers are registered, and falls back to non-
                # streaming automatically if the provider doesn't
                # support it.
                # 收到首个 delta 时停掉思考 spinner 的回调
                def _stop_spinner():
                    nonlocal thinking_spinner
                    if thinking_spinner:
                        thinking_spinner.stop("")
                        thinking_spinner = None
                    if agent.thinking_callback:
                        agent.thinking_callback("")

                # 默认优先走流式路径（即便没有流式消费者，也能获得 stale-stream/读超时等健康检查）
                _use_streaming = True
                # Provider signaled "stream not supported" on a previous
                # attempt — switch to non-streaming for the rest of this
                # session instead of re-failing every retry.
                # provider 之前已报告不支持流式：本会话剩余请求改走非流式
                if getattr(agent, "_disable_streaming", False):
                    _use_streaming = False
                # CopilotACPClient communicates via subprocess stdio and
                # returns a plain SimpleNamespace — not an iterable
                # stream.  Mirror the ACP exclusion used for Responses
                # API upgrade (lines ~1083-1085).
                # Copilot-ACP 走子进程 stdio、返回非可迭代对象，故禁用流式
                elif (
                    agent.provider == "copilot-acp"
                    or str(agent.base_url or "").lower().startswith("acp://copilot")
                    or str(agent.base_url or "").lower().startswith("acp+tcp://")
                ):
                    _use_streaming = False
                elif not agent._has_stream_consumers():
                    # No display/TTS consumer. Still prefer streaming for
                    # health checking, but skip for Mock clients in tests
                    # (mocks return SimpleNamespace, not stream iterators).
                    # 无显示/TTS 消费者：通常仍用流式，但测试里的 Mock 客户端例外（返回非流对象）
                    from unittest.mock import Mock
                    if isinstance(getattr(agent, "client", None), Mock):
                        _use_streaming = False

                # 统一封装实际调用：根据 _use_streaming 选择流式或非流式可中断调用
                def _perform_api_call(next_api_kwargs):
                    if _use_streaming:
                        return agent._interruptible_streaming_api_call(
                            next_api_kwargs, on_first_delta=_stop_spinner
                        )
                    return agent._interruptible_api_call(next_api_kwargs)

                # 通过执行中间件包裹真正的 API 调用，得到响应
                from hermes_cli.middleware import run_llm_execution_middleware

                response = run_llm_execution_middleware(
                    api_kwargs,
                    _perform_api_call,
                    original_request=_original_api_kwargs,
                    task_id=effective_task_id,
                    turn_id=turn_id,
                    api_request_id=api_request_id,
                    session_id=agent.session_id or "",
                    platform=agent.platform or "",
                    model=agent.model,
                    provider=agent.provider,
                    base_url=agent.base_url,
                    api_mode=agent.api_mode,
                    api_call_count=api_call_count,
                    middleware_trace=list(_llm_middleware_trace),
                )
                
                # 计算本次调用耗时
                api_duration = time.time() - api_start_time

                # Stop thinking spinner silently -- the response box or tool
                # execution messages that follow are more informative.
                # 静默停掉思考 spinner（后续的响应框/工具执行信息更有意义）
                if thinking_spinner:
                    thinking_spinner.stop("")
                    thinking_spinner = None
                if agent.thinking_callback:
                    agent.thinking_callback("")

                # 非安静模式打印调用耗时
                if not agent.quiet_mode:
                    agent._vprint(f"{agent.log_prefix}⏱️  API call completed in {api_duration:.2f}s")

                # verbose 模式记录响应模型与用量
                if agent.verbose_logging:
                    # Log response with provider info if available
                    resp_model = getattr(response, 'model', 'N/A') if response else 'N/A'
                    logging.debug(f"API Response received - Model: {resp_model}, Usage: {response.usage if hasattr(response, 'usage') else 'N/A'}")

                # Validate response shape before proceeding
                # 继续处理前先校验响应结构是否合法（按不同 api_mode 分别校验）
                response_invalid = False
                error_details = []
                if agent.api_mode == "codex_responses":
                    # Codex Responses 模式：用对应 transport 校验响应
                    _ct_v = agent._get_transport()
                    if not _ct_v.validate_response(response):
                        if response is None:
                            # 响应为 None，直接判无效
                            response_invalid = True
                            error_details.append("response is None")
                        else:
                            # Provider returned a terminal failure (e.g. quota exhaustion).
                            # Treat as invalid so the fallback chain is triggered instead of
                            # letting the error bubble up outside the retry/fallback loop.
                            # provider 返回终止性失败（如配额耗尽）：判无效以走故障转移链，而非让异常逃逸
                            _codex_resp_status = str(getattr(response, "status", "") or "").strip().lower()
                            if _codex_resp_status in {"failed", "cancelled"}:
                                _codex_error_obj = getattr(response, "error", None)
                                _codex_error_msg = (
                                    _codex_error_obj.get("message") if isinstance(_codex_error_obj, dict)
                                    else str(_codex_error_obj) if _codex_error_obj
                                    else f"Responses API returned status '{_codex_resp_status}'"
                                )
                                logger.warning(
                                    "Codex response status='%s' (error=%s). Routing to fallback. %s",
                                    _codex_resp_status, _codex_error_msg,
                                    agent._client_log_context(),
                                )
                                response_invalid = True
                                error_details.append(f"response.status={_codex_resp_status}: {_codex_error_msg}")
                            else:
                                # output_text fallback: stream backfill may have failed
                                # but normalize can still recover from output_text
                                # output_text 兜底：即便流回填失败，normalize 仍可能从 output_text 恢复内容
                                _out_text = getattr(response, "output_text", None)
                                _out_text_stripped = _out_text.strip() if isinstance(_out_text, str) else ""
                                # 有可用 output_text 则交给后续归一化处理，不判无效
                                if _out_text_stripped:
                                    logger.debug(
                                        "Codex response.output is empty but output_text is present "
                                        "(%d chars); deferring to normalization.",
                                        len(_out_text_stripped),
                                    )
                                else:
                                    # 输出为空且无 output_text：记录状态后判无效
                                    _resp_status = getattr(response, "status", None)
                                    _resp_incomplete = getattr(response, "incomplete_details", None)
                                    logger.warning(
                                        "Codex response.output is empty after stream backfill "
                                        "(status=%s, incomplete_details=%s, model=%s). %s",
                                        _resp_status, _resp_incomplete,
                                        getattr(response, "model", None),
                                        f"api_mode={agent.api_mode} provider={agent.provider}",
                                    )
                                    response_invalid = True
                                    error_details.append("response.output is empty")
                # Anthropic Messages 模式校验：content 必须是非空列表
                elif agent.api_mode == "anthropic_messages":
                    _tv = agent._get_transport()
                    if not _tv.validate_response(response):
                        response_invalid = True
                        if response is None:
                            error_details.append("response is None")
                        else:
                            error_details.append("response.content invalid (not a non-empty list)")
                # Bedrock Converse 模式校验
                elif agent.api_mode == "bedrock_converse":
                    _btv = agent._get_transport()
                    if not _btv.validate_response(response):
                        response_invalid = True
                        if response is None:
                            error_details.append("response is None")
                        else:
                            error_details.append("Bedrock response invalid (no output or choices)")
                else:
                    # 默认（OpenAI 兼容）模式校验：必须有非空的 choices
                    _ctv = agent._get_transport()
                    if not _ctv.validate_response(response):
                        response_invalid = True
                        if response is None:
                            error_details.append("response is None")
                        elif not hasattr(response, 'choices'):
                            error_details.append("response has no 'choices' attribute")
                        elif response.choices is None:
                            error_details.append("response.choices is None")
                        else:
                            error_details.append("response.choices is empty")

                # 响应无效的处理分支：触发错误 hook、计数重试、优先故障转移
                if response_invalid:
                    agent._invoke_api_request_error_hook(
                        task_id=effective_task_id,
                        turn_id=turn_id,
                        api_request_id=api_request_id,
                        api_call_count=api_call_count,
                        api_start_time=api_start_time,
                        api_kwargs=api_kwargs,
                        error_type="InvalidAPIResponse",
                        error_message=", ".join(error_details) or "Invalid API response",
                        status_code=getattr(getattr(response, "error", None), "code", None),
                        retry_count=retry_count,
                        max_retries=max_retries,
                        retryable=True,
                        reason="invalid_response",
                    )
                    # Stop spinner silently — retry status is now buffered
                    # and only surfaced if every retry+fallback exhausts.
                    # 静默停掉 spinner（重试状态先缓冲，仅在所有重试+故障转移都耗尽时才显示）
                    if thinking_spinner:
                        thinking_spinner.stop("")
                        thinking_spinner = None
                    if agent.thinking_callback:
                        agent.thinking_callback("")

                    # Invalid response — could be rate limiting, provider timeout,
                    # upstream server error, or malformed response.
                    # 无效响应可能由限流/超时/上游错误/格式错误引起，先把重试计数加一
                    retry_count += 1

                    # Eager fallback: empty/malformed responses are a common
                    # rate-limit symptom.  Switch to fallback immediately
                    # rather than retrying with extended backoff.
                    # 急切故障转移：空/坏响应常是限流征兆，立即切备用而非长退避重试
                    if agent._fallback_index < len(agent._fallback_chain):
                        agent._buffer_status("⚠️ Empty/malformed response — switching to fallback...")
                    # 切换成功则同步 system 消息、重置内层重试状态后重来
                    if agent._try_activate_fallback():
                        active_system_prompt = _sync_failover_system_message(
                            agent, api_messages, active_system_prompt)
                        retry_count = 0
                        compression_attempts = 0
                        _retry.primary_recovery_attempted = False
                        continue

                    # Check for error field in response (some providers include this)
                    # 尝试从响应里提取 error/message 与 provider 名，用于诊断提示
                    error_msg = "Unknown"
                    provider_name = "Unknown"
                    if response and hasattr(response, 'error') and response.error:
                        error_msg = str(response.error)
                        # Try to extract provider from error metadata
                        # 尝试从 error.metadata 拿 provider 名
                        if hasattr(response.error, 'metadata') and response.error.metadata:
                            provider_name = response.error.metadata.get('provider_name', 'Unknown')
                    elif response and hasattr(response, 'message') and response.message:
                        error_msg = str(response.message)

                    # Try to get provider from model field (OpenRouter often returns actual model used)
                    # 退而用 model 字段近似 provider（OpenRouter 常返回实际使用模型）
                    if provider_name == "Unknown" and response and hasattr(response, 'model') and response.model:
                        provider_name = f"model={response.model}"

                    # Check for x-openrouter-provider or similar metadata
                    # verbose 下打印响应所有属性，便于排查
                    if provider_name == "Unknown" and response:
                        # Log all response attributes for debugging
                        resp_attrs = {k: str(v)[:100] for k, v in vars(response).items() if not k.startswith('_')}
                        if agent.verbose_logging:
                            logging.debug(f"Response attributes for invalid response: {resp_attrs}")

                    # Extract error code from response for contextual diagnostics
                    # 从响应里提取错误码，用于生成更精确的诊断提示
                    _resp_error_code = None
                    if response and hasattr(response, 'error') and response.error:
                        _code_raw = getattr(response.error, 'code', None)
                        if _code_raw is None and isinstance(response.error, dict):
                            _code_raw = response.error.get('code')
                        if _code_raw is not None:
                            try:
                                _resp_error_code = int(_code_raw)
                            except (TypeError, ValueError):
                                pass

                    # Build a human-readable failure hint from the error code
                    # and response time, instead of always assuming rate limiting.
                    # 依据错误码/响应时长生成可读失败原因提示，而非一律当作限流
                    if _resp_error_code == 524:
                        _failure_hint = f"upstream provider timed out (Cloudflare 524, {api_duration:.0f}s)"
                    elif _resp_error_code == 504:
                        _failure_hint = f"upstream gateway timeout (504, {api_duration:.0f}s)"
                    elif _resp_error_code == 429:
                        _failure_hint = f"rate limited by upstream provider (429)"
                    elif _resp_error_code in {500, 502}:
                        _failure_hint = f"upstream server error ({_resp_error_code}, {api_duration:.0f}s)"
                    elif _resp_error_code in {503, 529}:
                        _failure_hint = f"upstream provider overloaded ({_resp_error_code})"
                    elif _resp_error_code is not None:
                        _failure_hint = f"upstream error (code {_resp_error_code}, {api_duration:.0f}s)"
                    elif api_duration < 10:
                        _failure_hint = f"fast response ({api_duration:.1f}s) — likely rate limited"
                    elif api_duration > 60:
                        _failure_hint = f"slow response ({api_duration:.0f}s) — likely upstream timeout"
                    else:
                        _failure_hint = f"response time {api_duration:.1f}s"

                    # 把无效响应详情、provider、清洗后的报错与原因提示缓冲打印
                    agent._buffer_vprint(f"⚠️  Invalid API response (attempt {retry_count}/{max_retries}): {', '.join(error_details)}")
                    agent._buffer_vprint(f"   🏢 Provider: {provider_name}")
                    cleaned_provider_error = agent._clean_error_message(error_msg)
                    agent._buffer_vprint(f"   📝 Provider message: {cleaned_provider_error}")
                    agent._buffer_vprint(f"   ⏱️  {_failure_hint}")

                    # 达到最大重试：放弃前再尝试一次故障转移
                    if retry_count >= max_retries:
                        # Try fallback before giving up
                        if agent._has_pending_fallback():
                            agent._buffer_status(f"⚠️ Max retries ({max_retries}) for invalid responses — trying fallback...")
                        if agent._try_activate_fallback():
                            active_system_prompt = _sync_failover_system_message(
                                agent, api_messages, active_system_prompt)
                            retry_count = 0
                            compression_attempts = 0
                            _retry.primary_recovery_attempted = False
                            continue
                        # Terminal — flush buffered retry trace so user sees what happened.
                        # 终止：无备用可切，刷出缓冲的重试轨迹、持久化并返回失败结果
                        agent._flush_status_buffer()
                        agent._emit_status(f"❌ Max retries ({max_retries}) exceeded for invalid responses. Giving up.")
                        logger.error(f"{agent.log_prefix}Invalid API response after {max_retries} retries.")
                        agent._persist_session(messages, conversation_history)
                        return {
                            "messages": messages,
                            "completed": False,
                            "api_calls": api_call_count,
                            "error": f"Invalid API response after {max_retries} retries: {_failure_hint}",
                            "failed": True  # Mark as failure for filtering
                        }

                    # Backoff before retry — jittered exponential: 5s base, 120s cap
                    # 重试前退避：带抖动的指数退避（基准 5s，上限 120s）
                    wait_time = jittered_backoff(retry_count, base_delay=5.0, max_delay=120.0)
                    agent._buffer_vprint(f"⏳ Retrying in {wait_time:.1f}s ({_failure_hint})...")
                    logger.warning(f"Invalid API response (retry {retry_count}/{max_retries}): {', '.join(error_details)} | Provider: {provider_name}")

                    # Sleep in small increments to stay responsive to interrupts
                    # 分小段 sleep 以便及时响应中断
                    sleep_end = time.time() + wait_time
                    _backoff_touch_counter = 0
                    while time.time() < sleep_end:
                        # 退避期间若收到中断，则持久化并返回 interrupted 结果
                        if agent._interrupt_requested:
                            agent._vprint(f"{agent.log_prefix}⚡ Interrupt detected during retry wait, aborting.", force=True)
                            agent._persist_session(messages, conversation_history)
                            agent.clear_interrupt()
                            return {
                                "final_response": f"Operation interrupted during retry ({_failure_hint}, attempt {retry_count}/{max_retries}).",
                                "messages": messages,
                                "api_calls": api_call_count,
                                "completed": False,
                                "interrupted": True,
                            }
                        time.sleep(0.2)
                        # Touch activity every ~30s so the gateway's inactivity
                        # monitor knows we're alive during backoff waits.
                        # 每约 30s 刷新一次活动时间戳，让网关的空闲监控知道我们还活着
                        _backoff_touch_counter += 1
                        if _backoff_touch_counter % 150 == 0:  # 150 × 0.2s = 30s
                            agent._touch_activity(
                                f"retry backoff ({retry_count}/{max_retries}), "
                                f"{int(sleep_end - time.time())}s remaining"
                            )
                    continue  # Retry the API call

                # Check finish_reason before proceeding
                # 继续前先按各 api_mode 解析 finish_reason（停止/截断等）
                if agent.api_mode == "codex_responses":
                    # Codex Responses：status=incomplete 且原因是输出 token 上限时视为 length 截断
                    status = getattr(response, "status", None)
                    incomplete_details = getattr(response, "incomplete_details", None)
                    incomplete_reason = None
                    if isinstance(incomplete_details, dict):
                        incomplete_reason = incomplete_details.get("reason")
                    else:
                        incomplete_reason = getattr(incomplete_details, "reason", None)
                    if status == "incomplete" and incomplete_reason in {"max_output_tokens", "length"}:
                        finish_reason = "length"
                    else:
                        finish_reason = "stop"
                # Anthropic：用 transport 把 stop_reason 映射成统一 finish_reason
                elif agent.api_mode == "anthropic_messages":
                    _tfr = agent._get_transport()
                    finish_reason = _tfr.map_finish_reason(response.stop_reason)
                elif agent.api_mode == "bedrock_converse":
                    # Bedrock response already normalized at dispatch — use transport
                    # Bedrock：归一化响应后取 finish_reason
                    _bt_fr = agent._get_transport()
                    _bedrock_result = _bt_fr.normalize_response(response)
                    finish_reason = _bedrock_result.finish_reason
                else:
                    # 默认（chat_completions）：归一化响应取 finish_reason，并缓存 assistant_message
                    _cc_fr = agent._get_transport()
                    _finish_result = _cc_fr.normalize_response(response)
                    finish_reason = _finish_result.finish_reason
                    assistant_message = _finish_result
                    # 处理 Ollama/GLM 可疑的“假 stop”：把它当作截断（length）以触发续写
                    if agent._should_treat_stop_as_truncated(
                        finish_reason,
                        assistant_message,
                        messages,
                    ):
                        agent._vprint(
                            f"{agent.log_prefix}⚠️  Treating suspicious Ollama/GLM stop response as truncated",
                            force=True,
                        )
                        finish_reason = "length"

                # ── Content-policy refusal (HTTP 200) ──────────────────
                # The model — or the provider's safety system — returned a
                # *successful* response whose stop/finish reason is a refusal:
                # Anthropic ``stop_reason="refusal"`` → ``content_filter``;
                # OpenAI / portal ``finish_reason="content_filter"`` or a
                # populated ``message.refusal`` (mapped in the chat_completions
                # transport); Bedrock ``guardrail_intervened``. The content is
                # typically empty, so without this branch the response falls
                # through to the empty-response / invalid-response retry loops
                # and is mis-surfaced as "rate limited" / "no content after
                # retries" — burning paid attempts reproducing a deterministic
                # refusal. Surface it clearly and stop. Mirrors the
                # exception-based ``content_policy_blocked`` recovery: try a
                # configured fallback once, otherwise return the refusal.
                # ── 内容策略拒答（HTTP 200）── finish_reason 为 content_filter：模型/安全系统主动拒答
                if finish_reason == "content_filter":
                    # 归一化响应取拒答文本（Anthropic OAuth 需剥离工具前缀）
                    _refusal_transport = agent._get_transport()
                    if agent.api_mode == "anthropic_messages":
                        _refusal_result = _refusal_transport.normalize_response(
                            response, strip_tool_prefix=agent._is_anthropic_oauth
                        )
                    else:
                        _refusal_result = _refusal_transport.normalize_response(response)
                    _refusal_text = (getattr(_refusal_result, "content", None) or "").strip()
                    # Some refusals carry the explanation only in the reasoning
                    # channel; fall back to it so the user sees *something*.
                    # 有些拒答只把解释放在 reasoning 通道，没正文时回退取 reasoning 让用户看到内容
                    if not _refusal_text:
                        _refusal_text = (agent._extract_reasoning(_refusal_result) or "").strip()

                    # 触发错误 hook（标记不可重试、原因为 content_policy_blocked）
                    agent._invoke_api_request_error_hook(
                        task_id=effective_task_id,
                        turn_id=turn_id,
                        api_request_id=api_request_id,
                        api_call_count=api_call_count,
                        api_start_time=api_start_time,
                        api_kwargs=api_kwargs,
                        error_type="ContentPolicyBlocked",
                        error_message=_refusal_text or "model declined to respond (content_filter)",
                        status_code=None,
                        retry_count=retry_count,
                        max_retries=max_retries,
                        retryable=False,
                        reason=FailoverReason.content_policy_blocked.value,
                    )

                    # 停掉 spinner
                    if thinking_spinner:
                        thinking_spinner.stop("")
                        thinking_spinner = None
                    if agent.thinking_callback:
                        agent.thinking_callback("")

                    # Deterministic for the unchanged prompt — never retry.
                    # Try a configured fallback once (a different model may not
                    # refuse); otherwise surface the refusal terminally.
                    # 同一提示的拒答是确定性的：不重试，但可试一次故障转移（换模型也许不拒答）
                    if agent._has_pending_fallback():
                        agent._buffer_status(
                            "⚠️ Model declined to respond (safety refusal) — trying fallback..."
                        )
                    if agent._try_activate_fallback():
                        active_system_prompt = _sync_failover_system_message(
                            agent, api_messages, active_system_prompt)
                        retry_count = 0
                        compression_attempts = 0
                        _retry.primary_recovery_attempted = False
                        continue

                    # 无备用：刷出缓冲并把拒答作为终止结果返回
                    agent._flush_status_buffer()
                    _refusal_log = (
                        _refusal_text[:500] + "..."
                        if len(_refusal_text) > 500
                        else _refusal_text
                    )
                    logger.warning(
                        "%sModel declined to respond (finish_reason=content_filter). "
                        "model=%s provider=%s refusal=%s",
                        agent.log_prefix, agent.model, agent.provider,
                        _refusal_log or "(no text)",
                    )
                    agent._emit_status(
                        "⚠️ The model declined to respond to this request (safety refusal)."
                    )

                    _refusal_detail = (
                        f"Model's explanation: {_refusal_text}"
                        if _refusal_text
                        else "The model returned no explanation."
                    )
                    # 组装面向用户的拒答说明（含恢复建议），清理资源并持久化后返回
                    _refusal_response = (
                        "⚠️  The model declined to respond to this request "
                        "(safety refusal — not a Hermes/gateway failure).\n\n"
                        f"{_refusal_detail}\n\n"
                        f"{_CONTENT_POLICY_RECOVERY_HINT}"
                    )

                    agent._cleanup_task_resources(effective_task_id)
                    agent._persist_session(messages, conversation_history)
                    return _content_policy_blocked_result(
                        messages,
                        api_call_count,
                        final_response=_refusal_response,
                        error_detail=_refusal_text or "model declined (content_filter)",
                    )

                # ── 响应被输出长度上限截断（finish_reason=length）的处理 ──
                if finish_reason == "length":
                    # partial-stream-stub 说明是网络中断造成的“假 length”
                    if getattr(response, "id", "") == PARTIAL_STREAM_STUB_ID:
                        agent._vprint(
                            f"{agent.log_prefix}⚠️  Stream interrupted by network error "
                            f"(finish_reason='length' on partial-stream-stub)",
                            force=True,
                        )
                    else:
                        agent._vprint(
                            f"{agent.log_prefix}⚠️  Response truncated "
                            f"(finish_reason='length') - model hit max output tokens",
                            force=True,
                        )

                    # ── 把被截断的响应规范化成统一的 OpenAI 风格消息形状 ──
                    # Normalize the truncated response to a single OpenAI-style
                    # message shape so text-continuation and tool-call retry
                    # work uniformly across chat_completions, bedrock_converse,
                    # and anthropic_messages.  For Anthropic we use the same
                    # adapter the agent loop already relies on so the rebuilt
                    # interim assistant message is byte-identical to what
                    # would have been appended in the non-truncated path.
                    # 先置空截断消息，随后由 transport 适配器填充
                    _trunc_msg = None
                    # 取当前 API 模式对应的 transport（chat/bedrock/anthropic）
                    _trunc_transport = agent._get_transport()
                    # Anthropic 模式下需要按 OAuth 情况决定是否剥离工具前缀
                    if agent.api_mode == "anthropic_messages":
                        _trunc_result = _trunc_transport.normalize_response(
                            response, strip_tool_prefix=agent._is_anthropic_oauth
                        )
                    # 其它模式直接规范化即可
                    else:
                        _trunc_result = _trunc_transport.normalize_response(response)
                    # 统一存到 _trunc_msg，后续按内容/工具调用分流
                    _trunc_msg = _trunc_result

                    # 提取截断消息的文本内容（无消息时为 None）
                    _trunc_content = getattr(_trunc_msg, "content", None) if _trunc_msg else None
                    # 判断截断消息里是否带有工具调用，决定走文本续写还是工具续写分支
                    _trunc_has_tool_calls = bool(getattr(_trunc_msg, "tool_calls", None)) if _trunc_msg else False

                    # ── Detect thinking-budget exhaustion ──────────────
                    # When the model spends ALL output tokens on reasoning
                    # and has none left for the response, continuation
                    # retries are pointless.  Detect this early and give a
                    # targeted error instead of wasting 3 API calls.
                    # A response is "thinking exhausted" only when the model
                    # actually produced reasoning blocks but no visible text after
                    # them.  Models that do not use <think> tags (e.g. GLM-4.7 on
                    # NVIDIA Build, minimax) may return content=None or an empty
                    # string for unrelated reasons — treat those as normal
                    # truncations that deserve continuation retries, not as
                    # thinking-budget exhaustion.
                    # 是否检测到 <think>/<thinking>/<reasoning> 等推理标签
                    _has_think_tags = bool(
                        _trunc_content and re.search(
                            r'<(?:think|thinking|reasoning|REASONING_SCRATCHPAD)[^>]*>',
                            _trunc_content,
                            re.IGNORECASE,
                        )
                    )
                    # “思考预算耗尽”判定：没有工具调用 + 确实产生了推理块 + 推理块后没有可见文本
                    _thinking_exhausted = (
                        not _trunc_has_tool_calls
                        and _has_think_tags
                        and (
                            (_trunc_content is not None and not agent._has_content_after_think_block(_trunc_content))
                            or _trunc_content is None
                        )
                    )

                    # 命中思考预算耗尽：续写无意义，直接给出针对性错误并返回
                    if _thinking_exhausted:
                        # 内部错误信息：提示用户降低推理强度或增大 max_tokens
                        _exhaust_error = (
                            "Model used all output tokens on reasoning with none left "
                            "for the response. Try lowering reasoning effort or "
                            "increasing max_tokens."
                        )
                        agent._vprint(
                            f"{agent.log_prefix}💭 Reasoning exhausted the output token budget — "
                            f"no visible response was produced.",
                            force=True,
                        )
                        # 面向用户的友好提示，作为 final_response 自然展示而非被抑制的错误
                        # Return a user-friendly message as the response so
                        # CLI (response box) and gateway (chat message) both
                        # display it naturally instead of a suppressed error.
                        _exhaust_response = (
                            "⚠️ **Thinking Budget Exhausted**\n\n"
                            "The model used all its output tokens on reasoning "
                            "and had none left for the actual response.\n\n"
                            "To fix this:\n"
                            "→ Lower reasoning effort: `/thinkon low` or `/thinkon minimal`\n"
                            "→ Or switch to a larger/non-reasoning model with `/model`"
                        )
                        # 清理任务资源并持久化会话后返回 partial 结果
                        agent._cleanup_task_resources(effective_task_id)
                        agent._persist_session(messages, conversation_history)
                        return {
                            "final_response": _exhaust_response,
                            "messages": messages,
                            "api_calls": api_call_count,
                            "completed": False,
                            "partial": True,
                            "error": _exhaust_error,
                        }

                    # ── 文本续写（length-continuation）：截断且无工具调用 ──
                    if agent.api_mode in {"chat_completions", "bedrock_converse", "anthropic_messages"}:
                        assistant_message = _trunc_msg
                        # 仅当有消息且不含工具调用时走文本续写
                        if assistant_message is not None and not _trunc_has_tool_calls:
                            # 累加文本续写重试计数
                            length_continue_retries += 1
                            # 把这段被截断的回复构建成 interim assistant 消息并追加到上下文
                            interim_msg = agent._build_assistant_message(assistant_message, finish_reason)
                            messages.append(interim_msg)
                            # 同时收集已产出的文本片段，便于最终拼接
                            if assistant_message.content:
                                truncated_response_parts.append(assistant_message.content)

                            # 续写尝试少于 3 次时，注入续写提示并重跑
                            if length_continue_retries < 3:
                                # 判断本次截断是否源于网络中断（假 length）
                                _is_partial_stream_stub = (
                                    getattr(response, "id", "") == PARTIAL_STREAM_STUB_ID
                                )
                                # 取流式中断时丢失的工具名（若有）
                                _dropped_tools = getattr(
                                    response, "_dropped_tool_names", None
                                )

                                # 流在工具调用中途断开且有丢失工具：提示分块重试
                                if _is_partial_stream_stub and _dropped_tools:
                                    _tool_list = ", ".join(_dropped_tools[:3])
                                    agent._vprint(
                                        f"{agent.log_prefix}↻ Stream interrupted mid "
                                        f"tool-call ({_tool_list}) — requesting "
                                        f"chunked retry "
                                        f"({length_continue_retries}/3)..."
                                    )
                                # 流中断但无明确丢失工具：提示请求续写
                                elif _is_partial_stream_stub:
                                    agent._vprint(
                                        f"{agent.log_prefix}↻ Stream interrupted — "
                                        f"requesting continuation "
                                        f"({length_continue_retries}/3)..."
                                    )
                                # 真实达到输出上限：常规续写提示
                                else:
                                    agent._vprint(
                                        f"{agent.log_prefix}↻ Requesting continuation "
                                        f"({length_continue_retries}/3)..."
                                    )

                                # 按中断类型选择对应的续写提示文本
                                _continue_content = _get_continuation_prompt(
                                    _is_partial_stream_stub, _dropped_tools
                                )
                                # 构造一条 user 续写消息追加到上下文
                                continue_msg = {
                                    "role": "user",
                                    "content": _continue_content,
                                }
                                messages.append(continue_msg)
                                # 同步会话消息引用
                                agent._session_messages = messages
                                # 置位“以续写模式重启”，跳出当前重试循环后重跑 API
                                _retry.restart_with_length_continuation = True
                                break

                            # 3 次续写仍截断：剥离 think 块拼出已产出的部分文本
                            partial_response = agent._strip_think_blocks("".join(truncated_response_parts)).strip()
                            # 收尾清理与持久化，返回 partial 结果
                            agent._cleanup_task_resources(effective_task_id)
                            agent._persist_session(messages, conversation_history)
                            return {
                                "final_response": partial_response or None,
                                "messages": messages,
                                "api_calls": api_call_count,
                                "completed": False,
                                "partial": True,
                                "error": "Response remained truncated after 3 continuation attempts",
                            }

                    # ── 截断的工具调用（truncated tool_call）重试 ──
                    if agent.api_mode in {"chat_completions", "bedrock_converse", "anthropic_messages"}:
                        assistant_message = _trunc_msg
                        # 仅当有消息且含（不完整的）工具调用时处理
                        if assistant_message is not None and _trunc_has_tool_calls:
                            # 是否为网络中断造成的“假 length”工具调用截断
                            _is_stub_stall = (
                                getattr(response, "id", "") == PARTIAL_STREAM_STUB_ID
                            )
                            # 重试次数少于 3 次时直接重跑（不把残缺响应写入消息）
                            if truncated_tool_call_retries < 3:
                                truncated_tool_call_retries += 1
                                # 网络中断：提示流被中断而非真正达到 token 上限
                                if _is_stub_stall:
                                    # The stream broke mid tool-call (network /
                                    # peer-closed connection), not a real output
                                    # cap — say so instead of "max output tokens".
                                    agent._buffer_vprint(
                                        f"⚠️  Stream interrupted mid tool-call — "
                                        f"retrying ({truncated_tool_call_retries}/3)..."
                                    )
                                # 真实输出上限截断：提示工具调用被截断
                                else:
                                    agent._buffer_vprint(
                                        f"⚠️  Truncated tool call detected — "
                                        f"retrying API call "
                                        f"({truncated_tool_call_retries}/3)..."
                                    )
                                # Boost max_tokens on each retry so the model has
                                # more room to complete the tool-call JSON. A
                                # network stall doesn't need a bigger budget, but
                                # a genuine output-cap truncation does, and the
                                # boost is harmless for the stall case.
                                # 取基础 max_tokens（缺省 4096）
                                _tc_boost_base = agent.max_tokens if agent.max_tokens else 4096
                                # 每次重试按重试次数线性放大输出预算，给模型更多空间补全工具 JSON
                                _tc_boost = _tc_boost_base * (truncated_tool_call_retries + 1)
                                # 读取本次 API kwargs 中显式请求的输出上限
                                _tc_requested_cap = agent._requested_output_cap_from_api_kwargs(api_kwargs)
                                # 放大值不应低于用户显式请求的上限
                                if _tc_requested_cap is not None:
                                    _tc_boost = max(_tc_boost, _tc_requested_cap)
                                # 设定放大上限（至少 32768），避免无限增大
                                _tc_boost_cap = max(32768, _tc_requested_cap or 0)
                                # 写入临时输出 token 上限，仅本次重试生效
                                agent._ephemeral_max_output_tokens = min(_tc_boost, _tc_boost_cap)
                                # 不把残缺响应写入 messages，直接基于当前消息状态重跑
                                # Don't append the broken response to messages;
                                # just re-run the same API call from the current
                                # message state, giving the model another chance.
                                continue
                            # 重试 3 次仍失败：刷新状态缓冲并报错
                            agent._flush_status_buffer()
                            # 网络持续在工具调用中途断流：动作未执行
                            if _is_stub_stall:
                                agent._vprint(
                                    f"{agent.log_prefix}⚠️  Stream kept dropping mid tool-call after 3 retries — the action was not executed.",
                                    force=True,
                                )
                            # 真实截断：拒绝执行不完整的工具参数
                            else:
                                agent._vprint(
                                    f"{agent.log_prefix}⚠️  Truncated tool call response detected again — refusing to execute incomplete tool arguments.",
                                    force=True,
                                )
                            # 清理资源、持久化后返回 partial 结果（按中断类型给不同 error）
                            agent._cleanup_task_resources(effective_task_id)
                            agent._persist_session(messages, conversation_history)
                            return {
                                "final_response": None,
                                "messages": messages,
                                "api_calls": api_call_count,
                                "completed": False,
                                "partial": True,
                                "error": (
                                    "Stream repeatedly dropped mid tool-call (network); "
                                    "the tool was not executed"
                                    if _is_stub_stall
                                    else "Response truncated due to output length limit"
                                ),
                            }

                    # 若存在历史消息，回滚到最后一个完整的 assistant 轮次
                    # If we have prior messages, roll back to last complete state
                    if len(messages) > 1:
                        agent._vprint(f"{agent.log_prefix}   ⏪ Rolling back to last complete assistant turn")
                        # 截断到上一个完整 assistant 消息，丢弃残缺尾巴
                        rolled_back_messages = agent._get_messages_up_to_last_assistant(messages)

                        # 清理资源并持久化
                        agent._cleanup_task_resources(effective_task_id)
                        agent._persist_session(messages, conversation_history)

                        return {
                            "final_response": None,
                            "messages": rolled_back_messages,
                            "api_calls": api_call_count,
                            "completed": False,
                            "partial": True,
                            "error": "Response truncated due to output length limit"
                        }
                    # 首条消息就被截断：无可回滚状态，标记为失败
                    else:
                        # First message was truncated - mark as failed
                        agent._flush_status_buffer()
                        agent._vprint(f"{agent.log_prefix}❌ First response truncated - cannot recover", force=True)
                        agent._persist_session(messages, conversation_history)
                        return {
                            "final_response": None,
                            "messages": messages,
                            "api_calls": api_call_count,
                            "completed": False,
                            "failed": True,
                            "error": "First response truncated due to output length limit"
                        }
                
                # ── 记录本次响应的真实 token 用量，用于上下文管理 ──
                # Track actual token usage from response for context management
                if hasattr(response, 'usage') and response.usage:
                    # 把各家不同格式的 usage 归一化为统一的 canonical 结构
                    canonical_usage = normalize_usage(
                        response.usage,
                        provider=agent.provider,
                        api_mode=agent.api_mode,
                    )
                    # 提取常用三项：输入/输出/总 token
                    prompt_tokens = canonical_usage.prompt_tokens
                    completion_tokens = canonical_usage.output_tokens
                    total_tokens = canonical_usage.total_tokens
                    # Forward canonical token + cache buckets so context engines
                    # can make decisions on cache hit ratios / reasoning costs,
                    # not just legacy aggregate tokens. Legacy keys stay for
                    # back-compat with engines that only read prompt/completion/total.
                    # 同时透传 canonical 的 token 与缓存桶，供上下文引擎按缓存命中率/推理成本决策
                    usage_dict = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens,
                        "input_tokens": canonical_usage.input_tokens,
                        "output_tokens": canonical_usage.output_tokens,
                        "cache_read_tokens": canonical_usage.cache_read_tokens,
                        "cache_write_tokens": canonical_usage.cache_write_tokens,
                        "reasoning_tokens": canonical_usage.reasoning_tokens,
                    }
                    # 把本次用量喂给上下文压缩器，更新其内部计数
                    agent.context_compressor.update_from_response(usage_dict)

                    # 成功调用后缓存探测到的上下文长度（仅缓存被 provider 确认的值）
                    # Cache discovered context length after successful call.
                    # Only persist limits confirmed by the provider (parsed
                    # from the error message), not guessed probe tiers.
                    if getattr(agent.context_compressor, "_context_probed", False):
                        ctx = agent.context_compressor.context_length
                        # 仅当上下文长度可持久化（来自错误信息解析）才写入磁盘缓存
                        if getattr(agent.context_compressor, "_context_probe_persistable", False):
                            save_context_length(agent.model, agent.base_url, ctx)
                            agent._safe_print(f"{agent.log_prefix}💾 Cached context length: {ctx:,} tokens for {agent.model}")
                        # 复位探测标志，避免重复持久化
                        agent.context_compressor._context_probed = False
                        agent.context_compressor._context_probe_persistable = False

                    # ── 累加会话级别的各项 token 统计 ──
                    agent.session_prompt_tokens += prompt_tokens
                    agent.session_completion_tokens += completion_tokens
                    agent.session_total_tokens += total_tokens
                    agent.session_api_calls += 1
                    agent.session_input_tokens += canonical_usage.input_tokens
                    agent.session_output_tokens += canonical_usage.output_tokens
                    agent.session_cache_read_tokens += canonical_usage.cache_read_tokens
                    agent.session_cache_write_tokens += canonical_usage.cache_write_tokens
                    agent.session_reasoning_tokens += canonical_usage.reasoning_tokens

                    # 记录本次 API 调用的详细信息（用于调试/可观测性）
                    # Log API call details for debugging/observability
                    _cache_pct = ""
                    # 有缓存读取时，计算缓存命中占比并拼到日志里
                    if canonical_usage.cache_read_tokens and prompt_tokens:
                        _cache_pct = f" cache={canonical_usage.cache_read_tokens}/{prompt_tokens} ({100*canonical_usage.cache_read_tokens/prompt_tokens:.0f}%)"
                    logger.info(
                        "API call #%d: model=%s provider=%s in=%d out=%d total=%d latency=%.1fs%s",
                        agent.session_api_calls, agent.model, agent.provider or "unknown",
                        prompt_tokens, completion_tokens, total_tokens,
                        api_duration, _cache_pct,
                    )

                    # 依据 model/provider/base_url 估算本次调用的美元成本
                    cost_result = estimate_usage_cost(
                        agent.model,
                        canonical_usage,
                        provider=agent.provider,
                        base_url=agent.base_url,
                        api_key=getattr(agent, "api_key", ""),
                    )
                    # 估算出金额时累加到会话总成本
                    if cost_result.amount_usd is not None:
                        agent.session_estimated_cost_usd += float(cost_result.amount_usd)
                    # 记录成本估算状态与来源（用于 /insights 展示）
                    agent.session_cost_status = cost_result.status
                    agent.session_cost_source = cost_result.source

                    # 把 token 计数持久化到会话数据库，供 /insights 使用
                    # Persist token counts to session DB for /insights.
                    # Do this for every platform with a session_id so non-CLI
                    # sessions (gateway, cron, delegated runs) cannot lose
                    # token/accounting data if a higher-level persistence path
                    # is skipped or fails. Gateway/session-store writes use
                    # absolute totals, so they safely overwrite these per-call
                    # deltas instead of double-counting them.
                    # 仅在存在会话 DB 且有 session_id 时写入
                    if agent._session_db and agent.session_id:
                        try:
                            # 写入前确保会话行已存在（并发下初始创建可能因 SQLite 锁失败，这里补建）
                            # Ensure the session row exists before attempting UPDATE.
                            # Under concurrent load (cron/kanban), the initial
                            # _ensure_db_session() may have failed due to SQLite
                            # locking.  Retry here so per-call token deltas are
                            # not silently lost (UPDATE on a non-existent row
                            # affects 0 rows without error).
                            if not agent._session_db_created:
                                agent._ensure_db_session()
                            # 把本次调用的 token / 成本 / 计费元数据增量更新进 DB
                            agent._session_db.update_token_counts(
                                agent.session_id,
                                input_tokens=canonical_usage.input_tokens,
                                output_tokens=canonical_usage.output_tokens,
                                cache_read_tokens=canonical_usage.cache_read_tokens,
                                cache_write_tokens=canonical_usage.cache_write_tokens,
                                reasoning_tokens=canonical_usage.reasoning_tokens,
                                estimated_cost_usd=float(cost_result.amount_usd)
                                if cost_result.amount_usd is not None else None,
                                cost_status=cost_result.status,
                                cost_source=cost_result.source,
                                billing_provider=agent.provider,
                                billing_base_url=agent.base_url,
                                billing_mode="subscription_included"
                                if cost_result.status == "included" else None,
                                model=agent.model,
                                api_call_count=1,
                            )
                        # token 持久化失败时记录日志（静默丢失会导致分析数据少计）
                        except Exception as e:
                            # Log token persistence failures so they're
                            # visible in agent.log — silent loss here is
                            # the root cause of undercounted analytics.
                            logger.debug(
                                "Token persistence failed (session=%s, tokens=%d): %s",
                                agent.session_id, total_tokens, e,
                            )

                    # 详细日志模式下打印本次 token 用量
                    if agent.verbose_logging:
                        logging.debug(f"Token usage: prompt={usage_dict['prompt_tokens']:,}, completion={usage_dict['completion_tokens']:,}, total={usage_dict['total_tokens']:,}")
                    
                    # Surface cache hit stats for any provider that reports
                    # them — not just those where we inject cache_control
                    # markers.  OpenAI/Kimi/DeepSeek/Qwen all do automatic
                    # server-side prefix caching and return
                    # ``prompt_tokens_details.cached_tokens``; users
                    # previously could not see their cache % because this
                    # line was gated on ``_use_prompt_caching``, which is
                    # only True for Anthropic-style marker injection.
                    # ``canonical_usage`` is already normalised from all
                    # three API shapes (Anthropic / Codex / OpenAI-chat)
                    # so we can rely on its values directly.
                    # 取缓存读取/写入与输入 token，用于展示缓存命中统计
                    cached = canonical_usage.cache_read_tokens
                    written = canonical_usage.cache_write_tokens
                    prompt = usage_dict["prompt_tokens"]
                    # 非安静模式且有缓存活动时，向用户展示缓存命中率
                    if (cached or written) and not agent.quiet_mode:
                        hit_pct = (cached / prompt * 100) if prompt > 0 else 0
                        agent._vprint(
                            f"{agent.log_prefix}   💾 Cache: "
                            f"{cached:,}/{prompt:,} tokens "
                            f"({hit_pct:.0f}% hit, {written:,} written)"
                        )

                # 调用成功：重置 429 重试标志
                _retry.has_retried_429 = False  # Reset on success
                # Note: don't clear the retry buffer here — an "API call
                # success" only means we got bytes back, not that we got
                # usable content. Empty responses still loop through the
                # empty-retry path below; the buffer is cleared when
                # genuinely successful content is detected later (~L4127).
                # Clear Nous rate limit state on successful request —
                # proves the limit has reset and other sessions can
                # resume hitting Nous.
                # Nous provider：成功请求说明限流已重置，清理本地限流状态
                if agent.provider == "nous":
                    try:
                        from agent.nous_rate_guard import clear_nous_rate_limit
                        clear_nous_rate_limit()
                    except Exception:
                        pass
                # 记录活动心跳，避免被判为卡死
                agent._touch_activity(f"API call #{api_call_count} completed")
                break  # Success, exit retry loop

            # ── 用户中断（Ctrl-C 等）：停止 spinner 并优雅退出 ──
            except InterruptedError:
                if thinking_spinner:
                    thinking_spinner.stop("")
                    thinking_spinner = None
                # 清空 thinking 回调显示
                if agent.thinking_callback:
                    agent.thinking_callback("")
                # 计算本次 API 调用已耗时
                api_elapsed = time.time() - api_start_time
                agent._vprint(f"{agent.log_prefix}⚡ Interrupted during API call.", force=True)
                # 持久化会话并置中断标志，返回等待提示
                agent._persist_session(messages, conversation_history)
                interrupted = True
                final_response = f"{INTERRUPT_WAITING_FOR_MODEL_PREFIX}{api_elapsed:.1f}s elapsed)."
                break

            # ── API 调用异常：进入统一的错误恢复/重试处理 ──
            except Exception as api_error:
                # 静默停止 spinner（重试状态被缓冲，待全部重试+回退用尽才输出）
                # Stop spinner silently — retry status is buffered and
                # only flushed when every retry+fallback is exhausted.
                if thinking_spinner:
                    thinking_spinner.stop("")
                    thinking_spinner = None
                if agent.thinking_callback:
                    agent.thinking_callback("")

                # -----------------------------------------------------------
                # UnicodeEncodeError recovery.  Two common causes:
                #   1. Lone surrogates (U+D800..U+DFFF) from clipboard paste
                #      (Google Docs, rich-text editors) — sanitize and retry.
                #   2. ASCII codec on systems with LANG=C or non-UTF-8 locale
                #      (e.g. Chromebooks) — any non-ASCII character fails.
                #      Detect via the error message mentioning 'ascii' codec.
                # We sanitize messages in-place and may retry twice:
                # first to strip surrogates, then once more for pure
                # ASCII-only locale sanitization if needed.
                # -----------------------------------------------------------
                # ── UnicodeEncodeError 恢复（最多清洗 2 次后放弃）──
                if isinstance(api_error, UnicodeEncodeError) and getattr(agent, '_unicode_sanitization_passes', 0) < 2:
                    _err_str = str(api_error).lower()
                    # 判断是否为 ASCII 编解码器导致（LANG=C 等非 UTF-8 locale）
                    _is_ascii_codec = "'ascii'" in _err_str or "ascii" in _err_str
                    # Detect surrogate errors — utf-8 codec refusing to
                    # encode U+D800..U+DFFF.  The error text is:
                    #   "'utf-8' codec can't encode characters in position
                    #    N-M: surrogates not allowed"
                    # 判断是否为孤立代理项（surrogate）编码失败
                    _is_surrogate_error = (
                        "surrogate" in _err_str
                        or ("'utf-8'" in _err_str and not _is_ascii_codec)
                    )
                    # 同时清洗 messages 与 api_messages、api_kwargs、prefill 中的 surrogate
                    # Sanitize surrogates from both the canonical `messages`
                    # list AND `api_messages` (the API-copy, which may carry
                    # `reasoning_content`/`reasoning_details` transformed
                    # from `reasoning` — fields the canonical list doesn't
                    # have directly).  Also clean `api_kwargs` if built and
                    # `prefill_messages` if present.  Mirrors the ASCII
                    # codec recovery below.
                    # 清洗 canonical messages 中的 surrogate，记录是否有改动
                    _surrogates_found = _sanitize_messages_surrogates(messages)
                    # 清洗 API 副本消息（可能含 reasoning_content 等额外字段）
                    if isinstance(api_messages, list):
                        if _sanitize_messages_surrogates(api_messages):
                            _surrogates_found = True
                    # 清洗已构建的 api_kwargs 结构
                    if isinstance(api_kwargs, dict):
                        if _sanitize_structure_surrogates(api_kwargs):
                            _surrogates_found = True
                    # 清洗预填充消息（若有）
                    if isinstance(getattr(agent, "prefill_messages", None), list):
                        if _sanitize_messages_surrogates(agent.prefill_messages):
                            _surrogates_found = True
                    # Gate the retry on the error type, not on whether we
                    # found anything — _force_ascii_payload / the extended
                    # surrogate walker above cover all known paths, but a
                    # new transformed field could still slip through.  If
                    # the error was a surrogate encode failure, always let
                    # the retry run; the proactive sanitizer at line ~8781
                    # runs again on the next iteration.  Bounded by
                    # _unicode_sanitization_passes < 2 (outer guard).
                    # 只要是 surrogate 错误就重试（即便未找到，全量清洗仍可能在下轮命中）
                    if _surrogates_found or _is_surrogate_error:
                        agent._unicode_sanitization_passes += 1
                        # 已剥离到 surrogate：提示已清理并重试
                        if _surrogates_found:
                            agent._buffer_vprint(
                                f"⚠️  Stripped invalid surrogate characters from messages. Retrying..."
                            )
                        # 未直接命中但确为 surrogate 错误：依赖全量清洗后重试
                        else:
                            agent._buffer_vprint(
                                f"⚠️  Surrogate encoding error — retrying after full-payload sanitization..."
                            )
                        continue
                    # ── ASCII 编解码器分支：系统编码完全无法处理非 ASCII 字符 ──
                    if _is_ascii_codec:
                        # 置位强制 ASCII 标志，下轮会全量清洗整个 api_kwargs 负载
                        agent._force_ascii_payload = True
                        # ASCII codec: the system encoding can't handle
                        # non-ASCII characters at all. Sanitize all
                        # non-ASCII content from messages/tool schemas and retry.
                        # Sanitize both the canonical `messages` list and
                        # `api_messages` (the API-copy built before the retry
                        # loop, which may contain extra fields like
                        # reasoning_content that are not in `messages`).
                        # 清洗 canonical messages 中的非 ASCII 字符
                        _messages_sanitized = _sanitize_messages_non_ascii(messages)
                        # 同步清洗 API 副本消息
                        if isinstance(api_messages, list):
                            _sanitize_messages_non_ascii(api_messages)
                        # 同时清洗已构建的 api_kwargs（如 extra_body/reasoning_content）
                        # Also sanitize the last api_kwargs if already built,
                        # so a leftover non-ASCII value in a transformed field
                        # (e.g. extra_body, reasoning_content) doesn't survive
                        # into the next attempt via _build_api_kwargs cache paths.
                        if isinstance(api_kwargs, dict):
                            _sanitize_structure_non_ascii(api_kwargs)
                        # 清洗预填充消息
                        _prefill_sanitized = False
                        if isinstance(getattr(agent, "prefill_messages", None), list):
                            _prefill_sanitized = _sanitize_messages_non_ascii(agent.prefill_messages)

                        # 清洗工具 schema 中的非 ASCII 字符
                        _tools_sanitized = False
                        if isinstance(getattr(agent, "tools", None), list):
                            _tools_sanitized = _sanitize_tools_non_ascii(agent.tools)

                        # 清洗 system prompt（含缓存）与 ephemeral system prompt
                        _system_sanitized = False
                        if isinstance(active_system_prompt, str):
                            _sanitized_system = _strip_non_ascii(active_system_prompt)
                            # 有改动则同步更新激活值与缓存
                            if _sanitized_system != active_system_prompt:
                                active_system_prompt = _sanitized_system
                                agent._cached_system_prompt = _sanitized_system
                                _system_sanitized = True
                        if isinstance(getattr(agent, "ephemeral_system_prompt", None), str):
                            _sanitized_ephemeral = _strip_non_ascii(agent.ephemeral_system_prompt)
                            if _sanitized_ephemeral != agent.ephemeral_system_prompt:
                                agent.ephemeral_system_prompt = _sanitized_ephemeral
                                _system_sanitized = True

                        # 清洗自定义请求头中的非 ASCII 字符
                        _headers_sanitized = False
                        _default_headers = (
                            agent._client_kwargs.get("default_headers")
                            if isinstance(getattr(agent, "_client_kwargs", None), dict)
                            else None
                        )
                        if isinstance(_default_headers, dict):
                            _headers_sanitized = _sanitize_structure_non_ascii(_default_headers)

                        # Sanitize the API key — non-ASCII characters in
                        # credentials (e.g. ʋ instead of v from a bad
                        # copy-paste) cause httpx to fail when encoding
                        # the Authorization header as ASCII.  This is the
                        # most common cause of persistent UnicodeEncodeError
                        # that survives message/tool sanitization (#6843).
                        # 清洗 API key（凭据里的非 ASCII 字符会让 httpx 编码 Authorization 头失败）
                        _credential_sanitized = False
                        _raw_key = getattr(agent, "api_key", None) or ""
                        # Entra ID bearer providers are callables — their
                        # minted JWTs are always ASCII, so no sanitization
                        # is needed (and ``_strip_non_ascii`` would crash
                        # on a callable input).
                        # 仅对字符串型 key 处理（callable bearer 的 JWT 必为 ASCII）
                        if _raw_key and isinstance(_raw_key, str):
                            _clean_key = _strip_non_ascii(_raw_key)
                            # key 被改动：同步更新 agent / client_kwargs / 活跃 client
                            if _clean_key != _raw_key:
                                agent.api_key = _clean_key
                                if isinstance(getattr(agent, "_client_kwargs", None), dict):
                                    agent._client_kwargs["api_key"] = _clean_key
                                # 同步更新活跃 client（其 api_key 在每次请求时被动态读取）
                                # Also update the live client — it holds its
                                # own copy of api_key which auth_headers reads
                                # dynamically on every request.
                                if getattr(agent, "client", None) is not None and hasattr(agent.client, "api_key"):
                                    agent.client.api_key = _clean_key
                                _credential_sanitized = True
                                agent._vprint(
                                    f"{agent.log_prefix}⚠️  API key contained non-ASCII characters "
                                    f"(bad copy-paste?) — stripped them. If auth fails, "
                                    f"re-copy the key from your provider's dashboard.",
                                    force=True,
                                )

                        # Always retry on ASCII codec detection —
                        # _force_ascii_payload guarantees the full
                        # api_kwargs payload is sanitized on the
                        # next iteration (line ~8475).  Even when
                        # per-component checks above find nothing
                        # (e.g. non-ASCII only in api_messages'
                        # reasoning_content), the flag catches it.
                        # Bounded by _unicode_sanitization_passes < 2.
                        # 累加清洗次数（受外层 < 2 约束），无论是否真的清洗到都重试
                        agent._unicode_sanitization_passes += 1
                        # 汇总各处是否发生过清洗
                        _any_sanitized = (
                            _messages_sanitized
                            or _prefill_sanitized
                            or _tools_sanitized
                            or _system_sanitized
                            or _headers_sanitized
                            or _credential_sanitized
                        )
                        # 已清洗到内容：提示已剥离并重试
                        if _any_sanitized:
                            agent._vprint(
                                f"{agent.log_prefix}⚠️  System encoding is ASCII — stripped non-ASCII characters from request payload. Retrying...",
                                force=True,
                            )
                        # 未清洗到：依赖下轮全量负载清洗
                        else:
                            agent._vprint(
                                f"{agent.log_prefix}⚠️  System encoding is ASCII — enabling full-payload sanitization for retry...",
                                force=True,
                            )
                        continue

                # ── Image-rejection recovery ──────────────────────────────
                # Some providers (mlx-lm, text-only endpoints, text-only
                # fallbacks on multimodal models) reject any message that
                # contains image_url content with a 4xx error like
                # "Only 'text' content type is supported."  On first hit,
                # strip all images from the message list, mark the session
                # as vision-unsupported, and retry with text only.
                #
                # Detection is best-effort English phrase matching — a
                # locale-translated or heavily-reworded upstream error
                # will bypass this guard and fall through to the normal
                # error handler.  Expand the phrase list when new
                # provider wordings are observed in the wild.
                # ── 图像被拒（image-rejection）恢复：尽力提取错误正文 ──
                _err_body = ""
                try:
                    _err_body = str(getattr(api_error, "body", None) or
                                    getattr(api_error, "message", None) or
                                    str(api_error))
                except Exception:
                    pass
                # 取 HTTP 状态码用于后续 4xx 判定
                _err_status = getattr(api_error, "status_code", None)
                # 已知的“拒绝图像/多模态”错误短语集合（尽力英文匹配）
                _IMAGE_REJECTION_PHRASES = (
                    "only 'text' content type is supported",
                    "only text content type is supported",
                    "image_url is not supported",
                    "image content is not supported",
                    "multimodal is not supported",
                    "multimodal content is not supported",
                    "multimodal input is not supported",
                    "vision is not supported",
                    "vision input is not supported",
                    "does not support images",
                    "does not support image input",
                    "does not support multimodal",
                    "does not support vision",
                    "model does not support image",
                    # ChatGPT-account Codex backend
                    # (https://chatgpt.com/backend-api/codex) rejects
                    # data:image/...base64 URLs in input_image fields
                    # with HTTP 400 "Invalid 'input[N].content[K].image_url'.
                    # Expected a valid URL, but got a value with an
                    # invalid format." The OpenAI Responses API on the
                    # public endpoint accepts data URLs, but the
                    # ChatGPT-account variant does not. Without this
                    # phrase the agent cascaded into compression /
                    # context-too-large recovery instead of just
                    # stripping the images. Match is narrow on
                    # purpose — keyed on the field-path apostrophe so
                    # we don't false-trip on other URL validation
                    # errors. (issue #23570)
                    "image_url'. expected",
                    # DeepSeek's OpenAI-compatible API reports text-only
                    # request-body variants as:
                    # "unknown variant `image_url`, expected `text`".
                    "unknown variant `image_url`, expected `text`",
                    "unknown variant image_url, expected text",
                )
                # 小写化错误正文以便短语匹配
                _err_lower = _err_body.lower()
                # 判断错误是否像“图像被拒”
                _looks_like_image_rejection = any(
                    p in _err_lower for p in _IMAGE_REJECTION_PHRASES
                )
                # 仅限 4xx：5xx/超时是瞬时错误，不能当成“服务端拒绝图像”
                # 4xx-only gate: never interpret 5xx/timeout as "server
                # said no to images" — those are transient and must
                # route to the normal retry path.
                _status_ok = _err_status is None or (400 <= int(_err_status) < 500)
                # 当前认为支持视觉 + 像图像被拒 + 状态码是 4xx：切纯文本模式重试
                if (
                    getattr(agent, "_vision_supported", True)
                    and _looks_like_image_rejection
                    and _status_ok
                ):
                    # 标记本会话不支持视觉，避免后续再发图像
                    agent._vision_supported = False
                    # 从消息历史中剥离所有图像
                    _imgs_removed = _strip_images_from_messages(messages)
                    if isinstance(api_messages, list):
                        _strip_images_from_messages(api_messages)
                    agent._vprint(
                        f"{agent.log_prefix}⚠️  Server rejected image content — "
                        f"switching to text-only mode for this session"
                        + (". Stripped images from history and retrying." if _imgs_removed else "."),
                        force=True,
                    )
                    continue

                # 取状态码与错误上下文，供后续分类与恢复决策
                status_code = getattr(api_error, "status_code", None)
                error_context = agent._extract_api_error_context(api_error)

                # ── 对错误做结构化分类，得出恢复决策（重试/压缩/换凭据/回退）──
                # ── Classify the error for structured recovery decisions ──
                _compressor = getattr(agent, "context_compressor", None)
                # 取上下文长度（缺省 200k），用于判断是否上下文过大
                _ctx_len = getattr(_compressor, "context_length", 200000) if _compressor else 200000
                classified = classify_api_error(
                    api_error,
                    provider=getattr(agent, "provider", "") or "",
                    model=getattr(agent, "model", "") or "",
                    approx_tokens=approx_tokens,
                    context_length=_ctx_len,
                    num_messages=len(api_messages) if api_messages else 0,
                )
                logger.debug(
                    "Error classified: reason=%s status=%s retryable=%s compress=%s rotate=%s fallback=%s",
                    classified.reason.value, classified.status_code,
                    classified.retryable, classified.should_compress,
                    classified.should_rotate_credential, classified.should_fallback,
                )
                # 触发 API 请求错误钩子，便于外部观测/统计
                agent._invoke_api_request_error_hook(
                    task_id=effective_task_id,
                    turn_id=turn_id,
                    api_request_id=api_request_id,
                    api_call_count=api_call_count,
                    api_start_time=api_start_time,
                    api_kwargs=api_kwargs,
                    error_type=type(api_error).__name__,
                    error_message=str(api_error),
                    status_code=status_code,
                    retry_count=retry_count,
                    max_retries=max_retries,
                    retryable=classified.retryable,
                    reason=classified.reason.value,
                )

                # ── 计费错误 + Nous 推理路由：尝试刷新付费权益凭据后重试 ──
                if (
                    classified.reason == FailoverReason.billing
                    and _is_nous_inference_route(
                        getattr(agent, "provider", "") or "",
                        getattr(agent, "base_url", "") or "",
                    )
                    and not _retry.nous_paid_entitlement_refresh_attempted
                ):
                    # 仅尝试一次，置位防止重复刷新
                    _retry.nous_paid_entitlement_refresh_attempted = True
                    if _try_refresh_nous_paid_entitlement_credentials(agent):
                        agent._vprint(
                            f"{agent.log_prefix}🔐 Nous paid access verified — "
                            "refreshed runtime credentials and retrying request...",
                            force=True,
                        )
                        continue

                # ── 尝试用凭据池轮换恢复（如限流/失效 key）──
                recovered_with_pool, _retry.has_retried_429 = agent._recover_with_credential_pool(
                    status_code=status_code,
                    has_retried_429=_retry.has_retried_429,
                    classified_reason=classified.reason,
                    error_context=error_context,
                )
                # 成功换到可用凭据则直接重试
                if recovered_with_pool:
                    continue

                # ── 图像过大恢复：就地缩小超大图像并重试一次 ──
                # Image-too-large recovery: shrink oversized native image
                # parts in-place and retry once.  Triggered by Anthropic's
                # per-image 5 MB ceiling (400 with "image exceeds 5 MB
                # maximum") or any other provider that complains about
                # image size.  If shrink fails or a second attempt still
                # fails, fall through to normal error handling.
                if (
                    classified.reason == FailoverReason.image_too_large
                    and not _retry.image_shrink_retry_attempted
                ):
                    # 仅尝试一次缩图
                    _retry.image_shrink_retry_attempted = True
                    # 从错误中解析最大允许尺寸（解析不到则默认 8000）
                    image_max_dimension = _image_error_max_dimension(api_error) or 8000
                    # 缩小消息中的图像部分，成功则重试
                    if agent._try_shrink_image_parts_in_messages(
                        api_messages,
                        max_dimension=image_max_dimension,
                    ):
                        agent._vprint(
                            f"{agent.log_prefix}📐 Image(s) exceeded provider size limit — "
                            f"shrank and retrying...",
                            force=True,
                        )
                        continue
                    # 没有可缩的图或缩后未减小：落到常规错误处理
                    else:
                        logger.info(
                            "image-shrink recovery: no data-URL image parts found "
                            "or shrink didn't reduce size; surfacing original error."
                        )

                # Multimodal-tool-content recovery: providers that follow
                # the OpenAI spec strictly (tool message content must be a
                # string) reject our list-type content with a 400.  Strip
                # image parts from any list-type tool messages, mark the
                # (provider, model) as no-list-tool-content for the rest
                # of this session so future tool results preemptively
                # downgrade, and retry once.  See issue #27344.
                # ── 工具消息多模态内容不被支持：把列表型工具内容降级为文本后重试 ──
                if (
                    classified.reason == FailoverReason.multimodal_tool_content_unsupported
                    and not _retry.multimodal_tool_content_retry_attempted
                ):
                    # 仅尝试一次
                    _retry.multimodal_tool_content_retry_attempted = True
                    # 从工具消息中剥离图像部分（截图降级为文本），成功则重试
                    if agent._try_strip_image_parts_from_tool_messages(api_messages):
                        agent._vprint(
                            f"{agent.log_prefix}📐 Provider rejected list-type tool content — "
                            f"downgraded screenshots to text and retrying...",
                            force=True,
                        )
                        continue
                    # 没有可降级的列表型工具消息：落到常规错误处理
                    else:
                        logger.info(
                            "multimodal-tool-content recovery: no list-type tool "
                            "messages with image parts found; surfacing original error."
                        )

                # Anthropic OAuth subscription rejected the 1M-context beta
                # header ("long context beta is not yet available for this
                # subscription"). Disable the beta for the rest of this
                # session, rebuild the client, and retry once.  1M-capable
                # subscriptions never hit this branch — they accept the
                # beta and keep full 1M context.  See PR #17680 for the
                # original report (we chose reactive recovery over the
                # proposed unconditional omit so capable subscriptions
                # don't silently lose the capability).
                # ── Anthropic OAuth 订阅不支持 1M 上下文 beta：关闭该 beta 重建客户端后重试 ──
                if (
                    classified.reason == FailoverReason.oauth_long_context_beta_forbidden
                    and agent.api_mode == "anthropic_messages"
                    and agent._is_anthropic_oauth
                    and not _retry.oauth_1m_beta_retry_attempted
                ):
                    # 仅尝试一次
                    _retry.oauth_1m_beta_retry_attempted = True
                    # 尚未禁用过 1M beta 才执行
                    if not getattr(agent, "_oauth_1m_beta_disabled", False):
                        agent._oauth_1m_beta_disabled = True
                        # 关闭旧客户端（忽略关闭异常）
                        try:
                            agent._anthropic_client.close()
                        except Exception:
                            pass
                        # 重建不含 1M beta 头的客户端
                        agent._rebuild_anthropic_client()
                        agent._vprint(
                            f"{agent.log_prefix}🔕 OAuth subscription doesn't support "
                            f"the 1M-context beta — disabled for this session and retrying...",
                            force=True,
                        )
                        continue

                # ── 401 鉴权恢复：Codex / xAI OAuth 刷新凭据后重试 ──
                if (
                    agent.api_mode == "codex_responses"
                    and agent.provider in {"openai-codex", "xai-oauth"}
                    and status_code == 401
                    and not _retry.codex_auth_retry_attempted
                ):
                    # 仅尝试一次刷新
                    _retry.codex_auth_retry_attempted = True
                    if agent._try_refresh_codex_client_credentials(force=True):
                        _label = "xAI OAuth" if agent.provider == "xai-oauth" else "Codex"
                        agent._buffer_vprint(f"🔐 {_label} auth refreshed after 401. Retrying request...")
                        continue
                # ── 401 鉴权恢复：Nous agent key 刷新后重试 ──
                if (
                    agent.api_mode == "chat_completions"
                    and agent.provider == "nous"
                    and status_code == 401
                    and not _retry.nous_auth_retry_attempted
                ):
                    # 仅尝试一次刷新
                    _retry.nous_auth_retry_attempted = True
                    if agent._try_refresh_nous_client_credentials(force=True):
                        print(f"{agent.log_prefix}🔐 Nous agent key refreshed after 401. Retrying request...")
                        continue
                    # 刷新无效：打印诊断信息（OAuth 过期/积分不足/key 被封等）
                    # Credential refresh didn't help — show diagnostic info.
                    # Most common causes: Portal OAuth expired/revoked,
                    # account out of credits, or agent key blocked.
                    from hermes_constants import display_hermes_home as _dhh_fn
                    _dhh = _dhh_fn()
                    _body_text = ""
                    try:
                        _body = getattr(api_error, "body", None) or getattr(api_error, "response", None)
                        if _body is not None:
                            _body_text = str(_body)[:200]
                    except Exception:
                        pass
                    print(f"{agent.log_prefix}🔐 Nous 401 — Portal authentication failed.")
                    if _body_text:
                        print(f"{agent.log_prefix}   Response: {_body_text}")
                    if not _print_nous_entitlement_guidance(agent, "Nous model access"):
                        print(f"{agent.log_prefix}   Most likely: Portal OAuth expired, account out of credits, or agent key revoked.")
                    print(f"{agent.log_prefix}   Troubleshooting:")
                    print(f"{agent.log_prefix}     • Re-authenticate: hermes auth add nous")
                    print(f"{agent.log_prefix}     • Check credits / billing: https://portal.nousresearch.com")
                    print(f"{agent.log_prefix}     • Verify stored credentials: {_dhh}/auth.json")
                    print(f"{agent.log_prefix}     • Switch providers temporarily: /model <model> --provider openrouter")
                # ── 401 鉴权恢复：Copilot 凭据刷新后重试 ──
                if (
                    agent.provider == "copilot"
                    and status_code == 401
                    and not _retry.copilot_auth_retry_attempted
                ):
                    # 仅尝试一次刷新
                    _retry.copilot_auth_retry_attempted = True
                    if agent._try_refresh_copilot_client_credentials():
                        agent._buffer_vprint(f"🔐 Copilot credentials refreshed after 401. Retrying request...")
                        continue
                # ── 401 鉴权恢复：Anthropic 凭据刷新后重试 ──
                if (
                    agent.api_mode == "anthropic_messages"
                    and status_code == 401
                    and hasattr(agent, '_anthropic_api_key')
                    and not _retry.anthropic_auth_retry_attempted
                ):
                    # 仅尝试一次刷新
                    _retry.anthropic_auth_retry_attempted = True
                    from agent.anthropic_adapter import _is_oauth_token
                    from agent.azure_identity_adapter import is_token_provider
                    if agent._try_refresh_anthropic_client_credentials():
                        print(f"{agent.log_prefix}🔐 Anthropic credentials refreshed after 401. Retrying request...")
                        continue
                    # 刷新无效：根据鉴权方式打印对应诊断信息
                    # Credential refresh didn't help — show diagnostic info
                    key = agent._anthropic_api_key
                    print(f"{agent.log_prefix}🔐 Anthropic 401 — authentication failed.")
                    # Azure Foundry Entra ID：JWT 被拒（RBAC 缺失/az 登录过期等）
                    if is_token_provider(key):
                        # Azure Foundry Entra ID — the bearer token is
                        # minted per-request by an httpx event hook on a
                        # custom http_client passed to the SDK. The 401
                        # means Azure rejected the JWT (RBAC role missing,
                        # az login expired, IMDS unreachable, etc.).
                        print(f"{agent.log_prefix}   Auth method: Microsoft Entra ID (httpx event hook)")
                        print(f"{agent.log_prefix}   Run `hermes doctor` for credential-chain diagnostics, or")
                        print(f"{agent.log_prefix}   `az login` if your developer session expired.")
                    # 普通 Bearer/API key：打印鉴权方式与 token 前缀
                    else:
                        auth_method = "Bearer (OAuth/setup-token)" if _is_oauth_token(key) else "x-api-key (API key)"
                        print(f"{agent.log_prefix}   Auth method: {auth_method}")
                        print(f"{agent.log_prefix}   Token prefix: {key[:12]}..." if isinstance(key, str) and len(key) > 12 else f"{agent.log_prefix}   Token: (empty or short)")
                    print(f"{agent.log_prefix}   Troubleshooting:")
                    from hermes_constants import display_hermes_home as _dhh_fn
                    _dhh = _dhh_fn()
                    print(f"{agent.log_prefix}     • Check ANTHROPIC_TOKEN in {_dhh}/.env for Hermes-managed OAuth/setup tokens")
                    print(f"{agent.log_prefix}     • Check ANTHROPIC_API_KEY in {_dhh}/.env for API keys or legacy token values")
                    print(f"{agent.log_prefix}     • For API keys: verify at https://platform.claude.com/settings/keys")
                    print(f"{agent.log_prefix}     • For Claude Code: run 'claude /login' to refresh, then retry")
                    print(f"{agent.log_prefix}     • Legacy cleanup: hermes config set ANTHROPIC_TOKEN \"\"")
                    print(f"{agent.log_prefix}     • Clear stale keys: hermes config set ANTHROPIC_API_KEY \"\"")

                # Thinking block signature recovery.
                #
                # Anthropic signs thinking blocks against the full turn
                # content. Any upstream mutation (context compression,
                # session truncation, message merging) invalidates the
                # signature and the API replies HTTP 400 ("invalid
                # signature" or "cannot be modified"). Recovery strips
                # ``reasoning_details`` so the retry sends no thinking
                # blocks at all. One-shot per outer loop.
                #
                # The strip targets ``api_messages``, which is the
                # API-call-time list that ``_build_api_kwargs`` consumes
                # on every retry. ``api_messages`` was populated once at
                # the start of the turn from shallow copies of
                # ``messages``, so mutating it does not touch the
                # canonical store. The previous implementation popped
                # ``reasoning_details`` from ``messages`` instead, which
                # had two problems: ``api_messages`` carried its own
                # reference to the field through the shallow copy, so the
                # retry's wire payload still included thinking blocks and
                # the recovery never reached the API; and the mutation
                # persisted into ``state.db`` through any subsequent
                # ``_persist_session`` call, permanently corrupting the
                # conversation. Future turns would replay the stripped
                # state, hit the same 400, and the agent would terminate
                # with ``max_retries_exhausted``, often spawning
                # cascading compaction-ended sessions chained off the
                # corrupted parent.
                # ── thinking 签名失效恢复：剥离 reasoning_details 后重试 ──
                if (
                    classified.reason == FailoverReason.thinking_signature
                    and not _retry.thinking_sig_retry_attempted
                ):
                    # 仅尝试一次
                    _retry.thinking_sig_retry_attempted = True
                    # 仅从 api_messages 剥离 reasoning_details（不动 canonical messages，避免污染会话存储）
                    _api_stripped = 0
                    for _m in api_messages:
                        if isinstance(_m, dict) and "reasoning_details" in _m:
                            _m.pop("reasoning_details", None)
                            _api_stripped += 1
                    agent._vprint(
                        f"{agent.log_prefix}⚠️  Thinking block signature invalid, "
                        f"stripped reasoning_details from api_messages for retry...",
                        force=True,
                    )
                    logger.warning(
                        "%sThinking block signature recovery: stripped "
                        "reasoning_details from %d api_messages "
                        "(canonical messages unchanged)",
                        agent.log_prefix, _api_stripped,
                    )
                    continue

                # ── Invalid encrypted reasoning replay recovery ───────
                # OpenAI Responses API surfaces (and some compatible relays)
                # return HTTP 400 ``invalid_encrypted_content`` when a
                # replayed ``codex_reasoning_items`` blob from a previous
                # turn fails verification (provider rotated the encryption
                # key, the route doesn't actually persist reasoning state,
                # etc.).  Recovery: disable replay for the rest of the
                # session, strip cached items from history, retry once.
                # One-shot — if a second 400 fires we fall through to the
                # normal retry/backoff path.  Only fires for codex_responses
                # mode with at least one assistant message that has cached
                # ``codex_reasoning_items``; without replay state, the
                # error is unrelated to our cache so the normal retry path
                # handles it (the provider is rejecting something else).
                # ── 加密推理回放失效恢复：禁用回放、剥离缓存项后重试一次 ──
                if (
                    classified.reason == FailoverReason.invalid_encrypted_content
                    and not _retry.invalid_encrypted_content_retry_attempted
                    and agent.api_mode == "codex_responses"
                    and bool(getattr(agent, "_codex_reasoning_replay_enabled", True))
                    and any(
                        isinstance(_m, dict)
                        and _m.get("role") == "assistant"
                        and isinstance(_m.get("codex_reasoning_items"), list)
                        and _m.get("codex_reasoning_items")
                        for _m in messages
                    )
                ):
                    # 仅尝试一次
                    _retry.invalid_encrypted_content_retry_attempted = True
                    # 关闭 codex 推理回放并从历史中剥离缓存的 reasoning_items
                    replay_stats = agent._disable_codex_reasoning_replay(messages)
                    agent._vprint(
                        f"{agent.log_prefix}⚠️  Encrypted reasoning replay was rejected by the provider — "
                        f"disabled replay and stripped {replay_stats['items']} item(s) from "
                        f"{replay_stats['messages']} message(s), retrying...",
                        force=True,
                    )
                    logger.warning(
                        "%sInvalid encrypted reasoning recovery: disabled replay and stripped %d items from %d messages",
                        agent.log_prefix,
                        replay_stats["items"],
                        replay_stats["messages"],
                    )
                    continue

                # ── llama.cpp grammar-parse recovery ──────────────────
                # llama.cpp's ``json-schema-to-grammar`` converter rejects
                # regex escape classes (``\d``, ``\w``, ``\s``) and most
                # ``format`` values in tool schemas.  MCP servers emit
                # these routinely for date/phone/email params.  Recovery:
                # strip ``pattern``/``format`` from ``agent.tools`` and
                # retry once.  We keep the keywords by default so cloud
                # providers get the full prompting hints; this branch
                # fires only for users on llama.cpp's OAI server.
                # ── llama.cpp 语法解析恢复：剥离工具 schema 的 pattern/format 后重试 ──
                if (
                    classified.reason == FailoverReason.llama_cpp_grammar_pattern
                    and not _retry.llama_cpp_grammar_retry_attempted
                ):
                    # 仅尝试一次
                    _retry.llama_cpp_grammar_retry_attempted = True
                    # 调用 schema 清理器剥离 pattern/format 关键字
                    try:
                        from tools.schema_sanitizer import strip_pattern_and_format
                        _, _stripped = strip_pattern_and_format(agent.tools)
                    except Exception as _strip_exc:  # pragma: no cover — defensive
                        logger.warning(
                            "%sllama.cpp grammar recovery: strip helper failed: %s",
                            agent.log_prefix, _strip_exc,
                        )
                        _stripped = 0
                    # 确有剥离则重试
                    if _stripped:
                        agent._vprint(
                            f"{agent.log_prefix}⚠️  llama.cpp rejected tool schema grammar — "
                            f"stripped {_stripped} pattern/format keyword(s), retrying...",
                            force=True,
                        )
                        logger.warning(
                            "%sllama.cpp grammar recovery: stripped %d "
                            "pattern/format keyword(s) from tool schemas",
                            agent.log_prefix, _stripped,
                        )
                        continue
                    # No keywords found to strip — fall through to normal
                    # retry path rather than loop forever on the same error.
                    logger.warning(
                        "%sllama.cpp grammar error but no pattern/format "
                        "keywords to strip — falling through to normal retry",
                        agent.log_prefix,
                    )

                # ── 进入常规重试路径：递增重试计数、刷新心跳、记录日志 ──
                retry_count += 1
                elapsed_time = time.time() - api_start_time
                agent._touch_activity(
                    f"API error recovery (attempt {retry_count}/{max_retries})"
                )

                # 提取错误类型/消息/摘要用于日志与展示
                error_type = type(api_error).__name__
                error_msg = str(api_error).lower()
                _error_summary = agent._summarize_api_error(api_error)
                logger.warning(
                    "API call failed (attempt %s/%s) error_type=%s %s summary=%s",
                    retry_count,
                    max_retries,
                    error_type,
                    agent._client_log_context(),
                    _error_summary,
                )

                # 收集 provider/endpoint/model 信息并缓冲打印失败诊断（仅在全部用尽时输出）
                _provider = getattr(agent, "provider", "unknown")
                _base = getattr(agent, "base_url", "unknown")
                _model = getattr(agent, "model", "unknown")
                _status_code_str = f" [HTTP {status_code}]" if status_code else ""
                agent._buffer_vprint(f"⚠️  API call failed (attempt {retry_count}/{max_retries}): {error_type}{_status_code_str}")
                agent._buffer_vprint(f"   🔌 Provider: {_provider}  Model: {_model}")
                agent._buffer_vprint(f"   🌐 Endpoint: {_base}")
                agent._buffer_vprint(f"   📝 Error: {_error_summary}")
                # 4xx 错误额外附上响应正文片段，便于定位
                if status_code and status_code < 500:
                    _err_body = getattr(api_error, "body", None)
                    _err_body_str = str(_err_body)[:300] if _err_body else None
                    if _err_body_str:
                        agent._buffer_vprint(f"   📋 Details: {_err_body_str}")
                agent._buffer_vprint(f"   ⏱️  Elapsed: {elapsed_time:.2f}s  Context: {len(api_messages)} msgs, ~{approx_tokens:,} tokens")

                # Actionable hint for OpenRouter "no tool endpoints" error.
                # Buffered like the rest of the retry trace — surfaced only
                # if every retry+fallback exhausts.  Avoids spamming users
                # who recover automatically via fallback.
                # OpenRouter “无支持工具的端点”错误：给出可操作提示
                if (
                    agent._is_openrouter_url()
                    and "support tool use" in error_msg
                ):
                    agent._buffer_vprint(
                        f"   💡 No OpenRouter providers for {_model} support tool calling with your current settings."
                    )
                    # 若用户限制了 provider 路由，提示放宽限制
                    if agent.providers_allowed:
                        agent._buffer_vprint(
                            f"      Your provider_routing.only restriction is filtering out tool-capable providers."
                        )
                        agent._buffer_vprint(
                            f"      Try removing the restriction or adding providers that support tools for this model."
                        )
                    agent._buffer_vprint(
                        f"      Check which providers support tools: https://openrouter.ai/models/{_model}"
                    )

                # 决定重试前先检查是否有中断请求
                # Check for interrupt before deciding to retry
                if agent._interrupt_requested:
                    agent._vprint(f"{agent.log_prefix}⚡ Interrupt detected during error handling, aborting retries.", force=True)
                    agent._persist_session(messages, conversation_history)
                    agent.clear_interrupt()
                    return {
                        "final_response": f"Operation interrupted: handling API error ({error_type}: {agent._clean_error_message(str(api_error))}).",
                        "messages": messages,
                        "api_calls": api_call_count,
                        "completed": False,
                        "interrupted": True,
                    }

                # 重新读取状态码（413 等需在通用 4xx 处理前处理）
                # Check for 413 payload-too-large BEFORE generic 4xx handler.
                # A 413 is a payload-size error — the correct response is to
                # compress history and retry, not abort immediately.
                status_code = getattr(api_error, "status_code", None)

                # ── Respect disabled auto-compaction on overflow ──────
                # Ported from anomalyco/opencode#30749.  When the user has
                # turned auto-compaction off (``compression.enabled: false``),
                # NO automatic compaction trigger may fire — including the
                # provider/request-size overflow recovery paths below
                # (long-context-tier 429, 413 payload-too-large, and
                # context-overflow).  Without this guard the proactive
                # threshold path correctly honours the setting (see the
                # preflight check and the post-response ``should_compress``
                # gate) but a provider overflow error would still silently
                # compress + rotate the session, bypassing the user's
                # explicit choice.  Surface a terminal error instead so the
                # user can compact manually (``/compress``), start fresh
                # (``/new``), switch to a larger-context model, or reduce
                # attachments.  Forced compaction via ``/compress``
                # (``force=True``) is unaffected — it never reaches this loop.
                # ── 当用户关闭了自动压缩时，遇上下文溢出不得擅自压缩 ──
                # 归类为“溢出”的几种错误原因
                _overflow_reasons = {
                    FailoverReason.long_context_tier,
                    FailoverReason.payload_too_large,
                    FailoverReason.context_overflow,
                }
                # 溢出 + 自动压缩被禁用：直接报终态错误，让用户手动处理
                if (
                    classified.reason in _overflow_reasons
                    and not getattr(agent, "compression_enabled", True)
                ):
                    agent._flush_status_buffer()
                    agent._vprint(
                        f"{agent.log_prefix}❌ Context overflow, but auto-compaction is disabled "
                        f"(compression.enabled: false).",
                        force=True,
                    )
                    agent._vprint(
                        f"{agent.log_prefix}   💡 Run /compress to compact manually, /new to start fresh, "
                        f"switch to a larger-context model, or reduce attachments.",
                        force=True,
                    )
                    logger.error(
                        f"{agent.log_prefix}Context overflow ({classified.reason.value}) with "
                        f"auto-compaction disabled — not compressing."
                    )
                    agent._persist_session(messages, conversation_history)
                    return {
                        "messages": messages,
                        "completed": False,
                        "api_calls": api_call_count,
                        "error": (
                            "Context overflow and auto-compaction is disabled "
                            "(compression.enabled: false). Run /compress to compact manually, "
                            "/new to start fresh, or switch to a larger-context model."
                        ),
                        "partial": True,
                        "failed": True,
                        "compaction_disabled": True,
                    }

                # ── Anthropic Sonnet long-context tier gate ───────────
                # Anthropic returns HTTP 429 "Extra usage is required for
                # long context requests" when a Claude Max (or similar)
                # subscription doesn't include the 1M-context tier.  This
                # is NOT a transient rate limit — retrying or switching
                # credentials won't help.  Reduce context to 200k (the
                # standard tier) and compress.
                # ── Anthropic 长上下文计费档位限制：降到 200k 标准档并压缩 ──
                if classified.reason == FailoverReason.long_context_tier:
                    # 标准档上下文长度 200k
                    _reduced_ctx = 200000
                    compressor = agent.context_compressor
                    old_ctx = compressor.context_length
                    # 当前上下文长度超过标准档才下调
                    if old_ctx > _reduced_ctx:
                        compressor.update_model(
                            model=agent.model,
                            context_length=_reduced_ctx,
                            base_url=agent.base_url,
                            api_key=getattr(agent, "api_key", ""),
                            provider=agent.provider,
                            api_mode=agent.api_mode,
                        )
                        # Context probing flags — only set on built-in
                        # compressor (plugin engines manage their own).
                        # 仅内置压缩器设置探测标志（插件引擎自管理）
                        if hasattr(compressor, "_context_probed"):
                            compressor._context_probed = True
                            # 不持久化：这是订阅档位限制而非模型能力，开通额外用量后应自动恢复 1M
                            # Don't persist — this is a subscription-tier
                            # limitation, not a model capability.  If the
                            # user later enables extra usage the 1M limit
                            # should come back automatically.
                            compressor._context_probe_persistable = False
                        agent._buffer_vprint(
                            f"⚠️  Anthropic long-context tier "
                            f"requires extra usage — reducing context: "
                            f"{old_ctx:,} → {_reduced_ctx:,} tokens"
                        )

                    # 递增压缩尝试计数，未超上限则压缩历史并以压缩态重启
                    compression_attempts += 1
                    if compression_attempts <= max_compression_attempts:
                        original_len = len(messages)
                        messages, active_system_prompt = agent._compress_context(
                            messages, system_message,
                            approx_tokens=approx_tokens,
                            task_id=effective_task_id,
                        )
                        # 压缩会创建新会话——清空 history 让压缩后的消息写入新会话而非被跳过
                        # Compression created a new session — clear history
                        # so _flush_messages_to_session_db writes compressed
                        # messages to the new session, not skipping them.
                        conversation_history = None
                        # 消息确实变少或上下文已下调：提示并以压缩态重启重试
                        if len(messages) < original_len or old_ctx > _reduced_ctx:
                            agent._buffer_status(
                                f"🗜️ Context reduced to {_reduced_ctx:,} tokens "
                                f"(was {old_ctx:,}), retrying..."
                            )
                            time.sleep(2)
                            _retry.restart_with_compressed_messages = True
                            break
                    # 压缩用尽或无效则落到常规错误处理
                    # Fall through to normal error handling if compression
                    # is exhausted or didn't help.

                # ── 限流/额度耗尽的积极回退：配了回退模型就立刻切换，不浪费退避重试 ──
                # Eager fallback for rate-limit errors (429 or quota exhaustion).
                # When a fallback model is configured, switch immediately instead
                # of burning through retries with exponential backoff -- the
                # primary provider won't recover within the retry window.
                is_rate_limited = classified.reason in {
                    FailoverReason.rate_limit,
                    FailoverReason.billing,
                }
                # 命中限流且还有可用回退链时尝试切换
                if is_rate_limited and agent._fallback_index < len(agent._fallback_chain):
                    # Don't eagerly fallback if credential pool rotation may
                    # still recover.  See _pool_may_recover_from_rate_limit
                    # for the single-credential-pool and CloudCode-quota
                    # exceptions.  Fixes #11314 and #13636.
                    # 若凭据池轮换仍可能恢复，则不急于回退
                    pool_may_recover = _ra()._pool_may_recover_from_rate_limit(
                        agent._credential_pool,
                        provider=agent.provider,
                        base_url=getattr(agent, "base_url", None),
                    )
                    # 凭据池无望恢复才切换回退 provider
                    if not pool_may_recover:
                        # 计费/额度耗尽与普通限流给不同提示
                        if classified.reason == FailoverReason.billing:
                            agent._buffer_status(
                                "⚠️ Billing or credits exhausted — switching to fallback provider..."
                            )
                        else:
                            agent._buffer_status("⚠️ Rate limited — switching to fallback provider...")
                        # 激活回退成功：同步系统提示、复位重试计数后重跑
                        if agent._try_activate_fallback(reason=classified.reason):
                            active_system_prompt = _sync_failover_system_message(
                                agent, api_messages, active_system_prompt)
                            retry_count = 0
                            compression_attempts = 0
                            _retry.primary_recovery_attempted = False
                            continue

                # ── 鉴权失败的 provider 回退：刷新凭据仍 401/403 时切换回退链 ──
                # ── Auth-failure provider failover ───────────────────────
                # A 401/403 that survives the per-provider credential-refresh
                # attempt above (each guarded by its own
                # ``*_auth_retry_attempted`` flag) means the active provider's
                # credential or endpoint is broken in a way refreshing can't
                # fix (revoked OAuth, blocked/expired key, an account pinned to
                # a dead/staging endpoint). Previously the loop only printed
                # "switch providers manually" advice and fell through, so a
                # user with a configured fallback chain kept thrashing on the
                # same dead credential every turn instead of failing over.
                # Escalate to the fallback chain here, mirroring the rate-
                # limit/billing failover above. When no fallback is configured
                # (or the chain is exhausted), _try_activate_fallback returns
                # False and we fall through to the existing terminal handling
                # + provider-specific troubleshooting guidance unchanged.
                if (
                    classified.is_auth
                    and not _retry.auth_failover_attempted
                    and agent._fallback_index < len(agent._fallback_chain)
                ):
                    # 仅尝试一次鉴权回退
                    _retry.auth_failover_attempted = True
                    agent._buffer_status(
                        "🔐 Authentication failed and could not be refreshed — "
                        "switching to fallback provider..."
                    )
                    # 激活回退成功：同步系统提示、复位计数后重跑
                    if agent._try_activate_fallback(reason=classified.reason):
                        active_system_prompt = _sync_failover_system_message(
                            agent, api_messages, active_system_prompt)
                        retry_count = 0
                        compression_attempts = 0
                        _retry.primary_recovery_attempted = False
                        continue

                # ── Nous Portal: record rate limit & skip retries ─────
                # When Nous returns a 429 that is a genuine account-
                # level rate limit, record the reset time to a shared
                # file so ALL sessions (cron, gateway, auxiliary) know
                # not to pile on, then skip further retries -- each
                # one burns another RPH request and deepens the hole.
                # The retry loop's top-of-iteration guard will catch
                # this on the next pass and try fallback or bail.
                #
                # IMPORTANT: Nous Portal multiplexes multiple upstream
                # providers (DeepSeek, Kimi, MiMo, Hermes).  A 429 can
                # also mean an UPSTREAM provider is out of capacity
                # for one specific model -- transient, clears in
                # seconds, nothing to do with the caller's quota.
                # Tripping the cross-session breaker on that would
                # block every Nous model for minutes.  We use
                # ``is_genuine_nous_rate_limit`` to tell the two
                # apart via the 429's own x-ratelimit-* headers and
                # the last-known-good state captured on the previous
                # successful response.
                # ── Nous Portal 限流：区分真限流与上游容量不足并据此处理 ──
                if (
                    is_rate_limited
                    and agent.provider == "nous"
                    and classified.reason == FailoverReason.rate_limit
                    and not recovered_with_pool
                ):
                    _genuine_nous_rate_limit = False
                    try:
                        from agent.nous_rate_guard import (
                            is_genuine_nous_rate_limit,
                            record_nous_rate_limit,
                        )
                        # 从错误响应头判断是否为账户级真限流
                        _err_resp = getattr(api_error, "response", None)
                        _err_hdrs = (
                            getattr(_err_resp, "headers", None)
                            if _err_resp else None
                        )
                        _genuine_nous_rate_limit = is_genuine_nous_rate_limit(
                            headers=_err_hdrs,
                            last_known_state=agent._rate_limit_state,
                        )
                        # 真限流：写入跨会话共享的限流记录，避免其它会话继续加压
                        if _genuine_nous_rate_limit:
                            record_nous_rate_limit(
                                headers=_err_hdrs,
                                error_context=error_context,
                            )
                        # 否则视为上游瞬时容量不足，不触发跨会话断路器
                        else:
                            logger.info(
                                "Nous 429 looks like upstream capacity "
                                "(no exhausted bucket in headers or "
                                "last-known state) -- not tripping "
                                "cross-session breaker."
                            )
                    except Exception:
                        pass
                    # 真限流：把 retry_count 设到差一步，让顶部 Nous 守卫在下轮干净接管回退/退出
                    if _genuine_nous_rate_limit:
                        # Re-enter the loop exactly once so the
                        # top-of-loop Nous guard handles fallback or
                        # bails cleanly. (Setting retry_count to
                        # max_retries would make the while condition
                        # false immediately and the guard would never
                        # run -- no fallback, generic exhaustion error.)
                        retry_count = max(0, max_retries - 1)
                        continue
                    # 上游容量 429：落到常规重试逻辑，换模型或稍后通常即可成功
                    # Upstream capacity 429: fall through to normal
                    # retry logic.  A different model (or the same
                    # model a moment later) will typically succeed.

                # 是否为 413 负载过大
                is_payload_too_large = (
                    classified.reason == FailoverReason.payload_too_large
                )

                # GitHub Models(Azure) 免费档 413：硬性 8K 上限，压缩无济于事，直接给不兼容提示
                # Actionable hint for GitHub Models (Azure) 413 errors.
                # The free tier enforces a hard 8K token cap per request,
                # which Hermes' system prompt + tool schemas alone exceed.
                # Compression can't help — the floor is the system prompt
                # itself, not the conversation — so surface a clear "not
                # compatible" message instead of looping into three futile
                # compression attempts.
                if (
                    status_code == 413
                    and isinstance(agent.base_url, str)
                    and "models.inference.ai.azure.com" in agent.base_url
                ):
                    agent._vprint(
                        f"{agent.log_prefix}   💡 GitHub Models free tier (models.inference.ai.azure.com) caps every",
                        force=True,
                    )
                    agent._vprint(
                        f"{agent.log_prefix}      request at ~8K tokens. Hermes' system prompt + tool schemas baseline",
                        force=True,
                    )
                    agent._vprint(
                        f"{agent.log_prefix}      exceeds that floor, so this endpoint cannot run an agentic loop.",
                        force=True,
                    )
                    agent._vprint(
                        f"{agent.log_prefix}      Use the `copilot` provider with a Copilot subscription token (`hermes",
                        force=True,
                    )
                    agent._vprint(
                        f"{agent.log_prefix}      setup` → GitHub Copilot), or pick any other provider.",
                        force=True,
                    )

                # ── 413 负载过大：通过压缩历史来缩小请求并重试 ──
                if is_payload_too_large:
                    # 递增压缩尝试计数
                    compression_attempts += 1
                    # 超过最大压缩次数：终态失败，输出缓冲的重试轨迹
                    if compression_attempts > max_compression_attempts:
                        # Terminal — surface the buffered retry trace.
                        agent._flush_status_buffer()
                        agent._vprint(f"{agent.log_prefix}❌ Max compression attempts ({max_compression_attempts}) reached for payload-too-large error.", force=True)
                        agent._vprint(f"{agent.log_prefix}   💡 Try /new to start a fresh conversation, or /compress to retry compression.", force=True)
                        logger.error(f"{agent.log_prefix}413 compression failed after {max_compression_attempts} attempts.")
                        agent._persist_session(messages, conversation_history)
                        return {
                            "messages": messages,
                            "completed": False,
                            "api_calls": api_call_count,
                            "error": f"Request payload too large: max compression attempts ({max_compression_attempts}) reached.",
                            "partial": True,
                            "failed": True,
                            "compression_exhausted": True,
                        }
                    agent._buffer_status(f"⚠️  Request payload too large (413) — compression attempt {compression_attempts}/{max_compression_attempts}...")

                    # 记录压缩前的消息数与粗略 token 数用于对比
                    original_len = len(messages)
                    original_tokens = estimate_messages_tokens_rough(messages)
                    # 执行上下文压缩
                    messages, active_system_prompt = agent._compress_context(
                        messages, system_message, approx_tokens=approx_tokens,
                        task_id=effective_task_id,
                    )
                    # 压缩会创建新会话——清空 history 让压缩后消息写入新会话
                    # Compression created a new session — clear history
                    # so _flush_messages_to_session_db writes compressed
                    # messages to the new session, not skipping them.
                    conversation_history = None

                    # 压缩后重估 token（同消息数压缩也可能显著缩小请求体）
                    # Re-estimate tokens after compression.  Same-message-count
                    # compression (tool-result pruning, in-place summarization)
                    # can materially reduce request size without reducing the
                    # message array.  (#39550)
                    new_tokens = estimate_messages_tokens_rough(messages)
                    approx_tokens = new_tokens  # update for downstream logging

                    # 消息变少或 token 至少减少 5%：算压缩有效，以压缩态重启重试
                    if len(messages) < original_len or (new_tokens > 0 and new_tokens < original_tokens * 0.95):
                        if len(messages) < original_len:
                            agent._buffer_status(f"🗜️ Compressed {original_len} → {len(messages)} messages, retrying...")
                        else:
                            agent._buffer_status(f"🗜️ Compressed ~{original_tokens:,} → ~{new_tokens:,} tokens, retrying...")
                        time.sleep(2)  # Brief pause between compression retries
                        _retry.restart_with_compressed_messages = True
                        break
                    # 压缩无效：终态失败，输出缓冲上下文
                    else:
                        # Terminal — surface buffered context so the user
                        # sees what compression attempts were made.
                        agent._flush_status_buffer()
                        agent._vprint(f"{agent.log_prefix}❌ Payload too large and cannot compress further.", force=True)
                        agent._vprint(f"{agent.log_prefix}   💡 Try /new to start a fresh conversation, or /compress to retry compression.", force=True)
                        logger.error(f"{agent.log_prefix}413 payload too large. Cannot compress further.")
                        agent._persist_session(messages, conversation_history)
                        return {
                            "messages": messages,
                            "completed": False,
                            "api_calls": api_call_count,
                            "error": "Request payload too large (413). Cannot compress further.",
                            "partial": True,
                            "failed": True,
                            "compression_exhausted": True,
                        }

                # 在通用 4xx 处理前判断是否为上下文长度溢出错误
                # Check for context-length errors BEFORE generic 4xx handler.
                # The classifier detects context overflow from: explicit error
                # messages, generic 400 + large session heuristic (#1630), and
                # server disconnect + large session pattern (#2153).
                is_context_length_error = (
                    classified.reason == FailoverReason.context_overflow
                )

                # ── 上下文溢出处理：区分“输入过长”与“max_tokens 过大”两类 ──
                if is_context_length_error:
                    compressor = agent.context_compressor
                    old_ctx = compressor.context_length

                    # ── Distinguish two very different errors ───────────
                    # 1. "Prompt too long": the INPUT exceeds the context window.
                    #    Fix: reduce context_length + compress history.
                    # 2. "max_tokens too large": input is fine, but
                    #    input_tokens + requested max_tokens > context_window.
                    #    Fix: reduce max_tokens (the OUTPUT cap) for this call.
                    #    Do NOT shrink context_length — the window is unchanged.
                    #
                    # Note: max_tokens = output token cap (one response).
                    #       context_length = total window (input + output combined).
                    # 尝试从错误中解析“剩余可用输出 token”，判定是否纯属 max_tokens 过大
                    available_out = parse_available_output_tokens_from_error(error_msg)
                    if available_out is not None:
                        # 纯属输出上限过大：把输出限到可用空间并重试，不动上下文长度也不触发压缩
                        # Error is purely about the output cap being too large.
                        # Cap output to the available space and retry without
                        # touching context_length or triggering compression.
                        safe_out = max(1, available_out - 64)  # small safety margin
                        agent._ephemeral_max_output_tokens = safe_out
                        agent._buffer_vprint(
                            f"⚠️  Output cap too large for current prompt — "
                            f"retrying with max_tokens={safe_out:,} "
                            f"(available_tokens={available_out:,}; context_length unchanged at {old_ctx:,})"
                        )
                        # 仍计入压缩尝试次数，防止同一错误无限循环
                        # Still count against compression_attempts so we don't
                        # loop forever if the error keeps recurring.
                        compression_attempts += 1
                        # 超过最大次数则终态失败
                        if compression_attempts > max_compression_attempts:
                            agent._flush_status_buffer()
                            agent._vprint(f"{agent.log_prefix}❌ Max compression attempts ({max_compression_attempts}) reached.", force=True)
                            agent._vprint(f"{agent.log_prefix}   💡 Try /new to start a fresh conversation, or /compress to retry compression.", force=True)
                            logger.error(f"{agent.log_prefix}Context compression failed after {max_compression_attempts} attempts.")
                            agent._persist_session(messages, conversation_history)
                            return {
                                "messages": messages,
                                "completed": False,
                                "api_calls": api_call_count,
                                "error": f"Context length exceeded: max compression attempts ({max_compression_attempts}) reached.",
                                "partial": True,
                                "failed": True,
                                "compression_exhausted": True,
                            }
                        # 以新的输出上限重启重试
                        _retry.restart_with_compressed_messages = True
                        break

                    # 此分支为“输入过长”：仅当 provider 明确报告真实上限时才下调 context_length
                    # Error is about the INPUT being too large.  Only reduce
                    # context_length when the provider explicitly reports the
                    # real lower limit.  If the provider only says "input
                    # exceeds the context window", keep the configured window
                    # and try compression; guessing probe tiers can incorrectly
                    # turn a user-configured 1M window into 256K/128K/64K.
                    new_ctx = get_context_length_from_provider_error(error_msg, old_ctx)
                    _provider_lower = (getattr(agent, "provider", "") or "").lower()
                    _base_lower = (getattr(agent, "base_url", "") or "").rstrip("/").lower()
                    is_minimax_provider = (
                        _provider_lower in {"minimax", "minimax-cn"}
                        or _base_lower.startswith((
                            "https://api.minimax.io/anthropic",
                            "https://api.minimaxi.com/anthropic",
                        ))
                    )
                    # MiniMax 只报溢出量、不报真实上限的特殊情形
                    minimax_delta_only_overflow = (
                        is_minimax_provider
                        and new_ctx is None
                        and "context window exceeds limit (" in error_msg
                    )

                    # provider 报告了真实上限：据此更新模型上下文长度
                    if new_ctx is not None:
                        agent._buffer_vprint(f"Context limit detected from API: {new_ctx:,} tokens (was {old_ctx:,})")
                        compressor.update_model(
                            model=agent.model,
                            context_length=new_ctx,
                            base_url=agent.base_url,
                            api_key=getattr(agent, "api_key", ""),
                            provider=agent.provider,
                            api_mode=agent.api_mode,
                        )
                        # Context probing flags — only set on built-in
                        # compressor (plugin engines manage their own).  This
                        # value came from the provider, so it is safe to cache.
                        # 仅内置压缩器设探测标志；来自 provider 的值可缓存
                        if hasattr(compressor, "_context_probed"):
                            compressor._context_probed = True
                            compressor._context_probe_persistable = True
                        agent._buffer_vprint(f"⚠️  Context length exceeded — using provider limit: {old_ctx:,} → {new_ctx:,} tokens")
                    # MiniMax 仅报溢出量：保持原上下文长度并压缩
                    elif minimax_delta_only_overflow:
                        agent._buffer_vprint(
                            f"Provider reported overflow amount only; "
                            f"keeping context_length at {old_ctx:,} tokens and compressing."
                        )
                    # provider 未报上限：保持原配置窗口并压缩（避免误降窗口）
                    else:
                        agent._buffer_vprint(
                            f"⚠️  Context length exceeded, but provider did not report a max context length; "
                            f"keeping context_length at {old_ctx:,} tokens and compressing."
                        )

                    # 递增压缩尝试计数
                    compression_attempts += 1
                    # 超过最大压缩次数：终态失败
                    if compression_attempts > max_compression_attempts:
                        agent._flush_status_buffer()
                        agent._vprint(f"{agent.log_prefix}❌ Max compression attempts ({max_compression_attempts}) reached.", force=True)
                        agent._vprint(f"{agent.log_prefix}   💡 Try /new to start a fresh conversation, or /compress to retry compression.", force=True)
                        logger.error(f"{agent.log_prefix}Context compression failed after {max_compression_attempts} attempts.")
                        agent._persist_session(messages, conversation_history)
                        return {
                            "messages": messages,
                            "completed": False,
                            "api_calls": api_call_count,
                            "error": f"Context length exceeded: max compression attempts ({max_compression_attempts}) reached.",
                            "partial": True,
                            "failed": True,
                            "compression_exhausted": True,
                        }
                    agent._buffer_status(f"🗜️ Context too large (~{approx_tokens:,} tokens) — compressing ({compression_attempts}/{max_compression_attempts})...")

                    # 记录压缩前规模并执行压缩
                    original_len = len(messages)
                    original_tokens = estimate_messages_tokens_rough(messages)
                    messages, active_system_prompt = agent._compress_context(
                        messages, system_message, approx_tokens=approx_tokens,
                        task_id=effective_task_id,
                    )
                    # 压缩创建新会话——清空 history 让压缩后消息写入新会话
                    # Compression created a new session — clear history
                    # so _flush_messages_to_session_db writes compressed
                    # messages to the new session, not skipping them.
                    conversation_history = None

                    # 压缩后重估 token
                    # Re-estimate tokens after compression.  Same-message-count
                    # compression (tool-result pruning, in-place summarization)
                    # can materially reduce request size without reducing the
                    # message array.  (#39550)
                    new_tokens = estimate_messages_tokens_rough(messages)
                    approx_tokens = new_tokens  # update for downstream logging

                    # 消息变少 / token 显著减少 / 窗口下调：压缩有效，重启重试
                    if len(messages) < original_len or (new_tokens > 0 and new_tokens < original_tokens * 0.95) or (new_ctx and new_ctx < old_ctx):
                        if len(messages) < original_len:
                            agent._buffer_status(f"🗜️ Compressed {original_len} → {len(messages)} messages, retrying...")
                        elif new_tokens > 0 and new_tokens < original_tokens * 0.95:
                            agent._buffer_status(f"🗜️ Compressed ~{original_tokens:,} → ~{new_tokens:,} tokens, retrying...")
                        time.sleep(2)  # Brief pause between compression retries
                        _retry.restart_with_compressed_messages = True
                        break
                    # 已到最小档且无法继续压缩：终态失败
                    else:
                        # Can't compress further and already at minimum tier
                        agent._flush_status_buffer()
                        agent._vprint(f"{agent.log_prefix}❌ Context length exceeded and cannot compress further.", force=True)
                        agent._vprint(f"{agent.log_prefix}   💡 The conversation has accumulated too much content. Try /new to start fresh, or /compress to manually trigger compression.", force=True)
                        logger.error(f"{agent.log_prefix}Context length exceeded: {new_tokens:,} tokens. Cannot compress further.")
                        agent._persist_session(messages, conversation_history)
                        return {
                            "messages": messages,
                            "completed": False,
                            "api_calls": api_call_count,
                            "error": f"Context length exceeded ({new_tokens:,} tokens). Cannot compress further.",
                            "partial": True,
                            "failed": True,
                            "compression_exhausted": True,
                        }

                # ── 判定是否为不可重试的本地校验错误（ValueError/TypeError 等编程 bug）──
                # Check for non-retryable client errors.  The classifier
                # already accounts for 413, 429, 529 (transient), context
                # overflow, and generic-400 heuristics.  Local validation
                # errors (ValueError, TypeError) are programming bugs.
                # Exclude UnicodeEncodeError — it's a ValueError subclass
                # but is handled separately by the surrogate sanitization
                # path above.  Exclude json.JSONDecodeError — also a
                # ValueError subclass, but it indicates a transient
                # provider/network failure (malformed response body,
                # truncated stream, routing layer corruption), not a
                # local programming bug, and should be retried (#14782).
                is_local_validation_error = (
                    isinstance(api_error, (ValueError, TypeError))
                    and not isinstance(
                        api_error, (UnicodeEncodeError, json.JSONDecodeError)
                    )
                    # ssl.SSLError (and its subclass SSLCertVerificationError)
                    # inherits from OSError *and* ValueError via Python MRO,
                    # so the isinstance(ValueError) check above would
                    # misclassify a TLS transport failure as a local
                    # programming bug and abort without retrying.  Exclude
                    # ssl.SSLError explicitly so the error classifier's
                    # retryable=True mapping takes effect instead.
                    and not isinstance(api_error, ssl.SSLError)
                    # Provider/SDK "NoneType is not iterable" failures are
                    # shape mismatches from upstream (e.g. chatgpt.com Codex
                    # backend response.completed.output=null) — not local
                    # programming bugs.  Even after #33042 made our own
                    # consumer immune, third-party shims and mocked clients
                    # can still surface this shape via TypeError.  Treat
                    # them as retryable so the error classifier's normal
                    # retry/fallback path runs instead of killing the turn
                    # as non-retryable (which left Telegram users staring
                    # at a bare "Non-retryable error" with no recovery).
                    and not (
                        isinstance(api_error, TypeError)
                        and "nonetype" in str(api_error).lower()
                        and "not iterable" in str(api_error).lower()
                    )
                )
                # ``FailoverReason.billing`` (HTTP 402) is NOT in this
                # exclusion set.  By the time we reach this block:
                #   • credential-pool rotation (line ~2031) has already
                #     fired for billing and either ``continue``d or
                #     returned (False, ...) — pool is exhausted or absent.
                #   • the eager-fallback branch above (line ~2422) also
                #     fires on billing and ``continue``s if a fallback
                #     provider is configured.
                # Falling through to here means BOTH recovery paths
                # gave up.  Treating 402 as retryable from this point
                # just burns more paid requests against a depleted
                # balance with no recovery mechanism left — see #31273
                # (real-world: ~$40 in 48h on a 24/7 gateway).  Aborting
                # mirrors how 401/403 (also ``should_fallback=True``)
                # already behave once their recovery paths have failed.
                # 综合判定：本地校验错误，或分类为不可重试/不可压缩且非若干可恢复原因
                is_client_error = (
                    is_local_validation_error
                    or (
                        not classified.retryable
                        and not classified.should_compress
                        and classified.reason not in {
                            FailoverReason.rate_limit,
                            FailoverReason.overloaded,
                            FailoverReason.context_overflow,
                            FailoverReason.payload_too_large,
                            FailoverReason.long_context_tier,
                            FailoverReason.thinking_signature,
                        }
                    )
                ) and not is_context_length_error

                # ── 不可重试的客户端错误：先尝试回退，否则终态失败 ──
                if is_client_error:
                    # 中止前先试回退——换个 provider 也许没有同样的问题
                    # Try fallback before aborting — a different provider may
                    # not have the same issue (rate limit, auth, etc.). Only
                    # announce the attempt when a fallback chain actually
                    # exists; otherwise "trying fallback..." is a lie and the
                    # session looks like it's recovering when it's about to
                    # abort silently (#35314, #17446).
                    # 仅在确有回退链时才提示“尝试回退”（避免误导）
                    if agent._has_pending_fallback():
                        if classified.reason == FailoverReason.content_policy_blocked:
                            agent._buffer_status("⚠️ Provider safety filter blocked this request — trying fallback...")
                        else:
                            agent._buffer_status(f"⚠️ Non-retryable error (HTTP {status_code}) — trying fallback...")
                    # 激活回退成功：同步提示、复位计数后重跑
                    if agent._try_activate_fallback():
                        active_system_prompt = _sync_failover_system_message(
                            agent, api_messages, active_system_prompt)
                        retry_count = 0
                        compression_attempts = 0
                        _retry.primary_recovery_attempted = False
                        continue
                    # 无回退可用：转储调试请求体便于排查
                    if api_kwargs is not None:
                        agent._dump_api_request_debug(
                            api_kwargs, reason="non_retryable_client_error", error=api_error,
                        )
                    # 终态：刷新缓冲让用户看到此前尝试过什么
                    # Terminal — flush buffered context so the user sees
                    # what was tried before the abort.
                    agent._flush_status_buffer()
                    # Summarize once: Cloudflare/proxy HTML challenge pages and
                    # other raw provider bodies must be collapsed to a short
                    # one-liner here, otherwise the full page leaks into the
                    # returned ``error`` field and downstream consumers deliver
                    # it verbatim (e.g. a cron failure notification dumped a
                    # ~60KB Cloudflare challenge page as 31 Discord messages).
                    # 把原始错误体收敛成一行摘要（避免 Cloudflare 挑战页等长文本泄漏到 error 字段）
                    _nonretryable_summary = agent._summarize_api_error(api_error)
                    # 内容策略拦截与其它不可重试错误给不同状态提示
                    if classified.reason == FailoverReason.content_policy_blocked:
                        agent._emit_status(
                            f"❌ Provider safety filter blocked this request: "
                            f"{_nonretryable_summary}"
                        )
                    else:
                        agent._emit_status(
                            f"❌ Non-retryable error (HTTP {status_code}): "
                            f"{_nonretryable_summary}"
                        )
                    agent._vprint(f"{agent.log_prefix}❌ Non-retryable client error (HTTP {status_code}). Aborting.", force=True)
                    agent._vprint(f"{agent.log_prefix}   🔌 Provider: {_provider}  Model: {_model}", force=True)
                    agent._vprint(f"{agent.log_prefix}   🌐 Endpoint: {_base}", force=True)
                    # 针对常见鉴权/计费错误给出可操作指引
                    # Actionable guidance for common auth errors
                    if classified.is_auth or classified.reason == FailoverReason.billing:
                        if classified.reason == FailoverReason.billing and _print_billing_or_entitlement_guidance(
                            agent,
                            capability="model access",
                            provider=_provider,
                            base_url=str(_base),
                            model=_model,
                        ):
                            pass
                        elif _provider == "nous" and _print_nous_entitlement_guidance(
                            agent,
                            "Nous model access",
                        ):
                            pass
                        elif _provider in {"openai-codex", "xai-oauth", "nous"} and status_code == 401:
                            if _provider == "openai-codex":
                                agent._vprint(f"{agent.log_prefix}   💡 Codex OAuth token was rejected (HTTP 401). Your token may have been", force=True)
                                agent._vprint(f"{agent.log_prefix}      refreshed by another client (Codex CLI, VS Code). To fix:", force=True)
                                agent._vprint(f"{agent.log_prefix}      1. Run `codex` in your terminal to generate fresh tokens.", force=True)
                                agent._vprint(f"{agent.log_prefix}      2. Then run `hermes auth` to re-authenticate.", force=True)
                            elif _provider == "xai-oauth":
                                agent._vprint(f"{agent.log_prefix}   💡 xAI OAuth token was rejected (HTTP 401). To fix:", force=True)
                                agent._vprint(f"{agent.log_prefix}      re-authenticate with xAI Grok OAuth (SuperGrok / Premium+) from `hermes model`.", force=True)
                            else:  # nous
                                agent._vprint(f"{agent.log_prefix}   💡 Nous Portal OAuth token was rejected (HTTP 401). Your token may be", force=True)
                                agent._vprint(f"{agent.log_prefix}      expired, revoked, or your account may be out of credits. To fix:", force=True)
                                agent._vprint(f"{agent.log_prefix}      1. Re-authenticate: hermes portal", force=True)
                                agent._vprint(f"{agent.log_prefix}      2. Check your portal account: https://portal.nousresearch.com", force=True)
                                # ``:free`` is OpenRouter slug syntax; Nous Portal will reject
                                # the model name even after a successful re-auth.
                                if isinstance(_model, str) and _model.endswith(":free"):
                                    agent._vprint(f"{agent.log_prefix}      ⚠️  Note: `{_model}` looks like an OpenRouter slug (`:free` suffix).", force=True)
                                    agent._vprint(f"{agent.log_prefix}         Nous Portal won't recognize that model name. Either switch to a", force=True)
                                    agent._vprint(f"{agent.log_prefix}         Nous catalog model, or run `/model openrouter:{_model}` to use OpenRouter.", force=True)
                        else:
                            agent._vprint(f"{agent.log_prefix}   💡 Your API key was rejected by the provider. Check:", force=True)
                            agent._vprint(f"{agent.log_prefix}      • Is the key valid? Run: hermes setup", force=True)
                            agent._vprint(f"{agent.log_prefix}      • Does your account have access to {_model}?", force=True)
                            if base_url_host_matches(str(_base), "openrouter.ai"):
                                agent._vprint(f"{agent.log_prefix}      • Check credits: https://openrouter.ai/settings/credits", force=True)
                    else:
                        agent._vprint(f"{agent.log_prefix}   💡 This type of error won't be fixed by retrying.", force=True)
                    # Content-policy blocks deserve their own actionable
                    # guidance — neither "fix your API key" nor "retry won't
                    # help" tells the user what to actually do. The provider
                    # has refused this specific prompt, so the recovery is
                    # either a rephrase or routing to a different model.
                    if classified.reason == FailoverReason.content_policy_blocked:
                        agent._vprint(
                            f"{agent.log_prefix}   💡 The provider's safety filter rejected this specific prompt.",
                            force=True,
                        )
                        agent._vprint(
                            f"{agent.log_prefix}      • Try rephrasing the request, narrowing the context, or splitting into smaller steps.",
                            force=True,
                        )
                        agent._vprint(
                            f"{agent.log_prefix}      • Configure a fallback provider so future blocks route automatically:",
                            force=True,
                        )
                        agent._vprint(
                            f"{agent.log_prefix}        hermes fallback add   (interactive picker — same as `hermes model`)",
                            force=True,
                        )
                    logger.error(f"{agent.log_prefix}Non-retryable client error: {api_error}")
                    # 疑似上下文溢出（400 + 大会话）时跳过持久化，避免越存越大形成死循环
                    # Skip session persistence when the error is likely
                    # context-overflow related (status 400 + large session).
                    # Persisting the failed user message would make the
                    # session even larger, causing the same failure on the
                    # next attempt. (#1630)
                    if status_code == 400 and (approx_tokens > 50000 or len(api_messages) > 80):
                        agent._vprint(
                            f"{agent.log_prefix}⚠️  Skipping session persistence "
                            f"for large failed session to prevent growth loop.",
                            force=True,
                        )
                    # 其它情况正常持久化会话
                    else:
                        agent._persist_session(messages, conversation_history)
                    # 内容策略拦截：返回带恢复提示的专用结果
                    if classified.reason == FailoverReason.content_policy_blocked:
                        _policy_response = (
                            "⚠️  The model provider's safety filter blocked this request "
                            "(not a Hermes/gateway failure).\n\n"
                            f"Provider message: {_nonretryable_summary}\n\n"
                            f"{_CONTENT_POLICY_RECOVERY_HINT}"
                        )
                        return _content_policy_blocked_result(
                            messages,
                            api_call_count,
                            final_response=_policy_response,
                            error_detail=_nonretryable_summary,
                        )
                    return {
                        "final_response": None,
                        "messages": messages,
                        "api_calls": api_call_count,
                        "completed": False,
                        "failed": True,
                        "error": _nonretryable_summary,
                    }

                # ── 重试次数耗尽：先重建主客户端，再回退，最后终态失败 ──
                if retry_count >= max_retries:
                    # 放弃前先就瞬时传输错误（连接池失效/TCP reset）重建一次主客户端
                    # Before falling back, try rebuilding the primary
                    # client once for transient transport errors (stale
                    # connection pool, TCP reset).  Only attempted once
                    # per API call block.
                    if not _retry.primary_recovery_attempted and agent._try_recover_primary_transport(
                        api_error, retry_count=retry_count, max_retries=max_retries,
                    ):
                        _retry.primary_recovery_attempted = True
                        retry_count = 0
                        continue
                    # 完全放弃前尝试回退 provider
                    # Try fallback before giving up entirely
                    if agent._has_pending_fallback():
                        agent._buffer_status(f"⚠️ Max retries ({max_retries}) exhausted — trying fallback...")
                    if agent._try_activate_fallback():
                        active_system_prompt = _sync_failover_system_message(
                            agent, api_messages, active_system_prompt)
                        retry_count = 0
                        compression_attempts = 0
                        _retry.primary_recovery_attempted = False
                        continue
                    # 终态：刷新缓冲的重试/回退轨迹
                    # Terminal — flush buffered retry/fallback trace.
                    agent._flush_status_buffer()
                    _final_summary = agent._summarize_api_error(api_error)
                    _billing_guidance = ""
                    # 计费耗尽：给出计费/权益指引
                    if classified.reason == FailoverReason.billing:
                        agent._emit_status(f"❌ Billing or credits exhausted — {_final_summary}")
                        _billing_guidance = _billing_or_entitlement_message(
                            capability="model access",
                            provider=_provider,
                            base_url=str(_base),
                            model=_model,
                        )
                        _print_billing_or_entitlement_guidance(
                            agent,
                            capability="model access",
                            provider=_provider,
                            base_url=str(_base),
                            model=_model,
                        )
                    # 限流耗尽
                    elif is_rate_limited:
                        agent._emit_status(f"❌ Rate limited after {max_retries} retries — {_final_summary}")
                    # 其它原因重试耗尽
                    else:
                        agent._emit_status(f"❌ API failed after {max_retries} retries — {_final_summary}")
                    agent._vprint(f"{agent.log_prefix}   💀 Final error: {_final_summary}", force=True)

                    # 识别 SSE 流中断模式（如“连接丢失”），给出可操作建议
                    # Detect SSE stream-drop pattern (e.g. "Network
                    # connection lost") and surface actionable guidance.
                    # This typically happens when the model generates a
                    # very large tool call (write_file with huge content)
                    # and the proxy/CDN drops the stream mid-response.
                    _is_stream_drop = (
                        not getattr(api_error, "status_code", None)
                        and any(p in error_msg for p in (
                            "connection lost", "connection reset",
                            "connection closed", "network connection",
                            "network error", "terminated",
                        ))
                    )
                    # 提示用户改用分段写入或 execute_code 写大文件
                    if _is_stream_drop:
                        agent._vprint(
                            f"{agent.log_prefix}   💡 The provider's stream "
                            f"connection keeps dropping. This often happens "
                            f"when the model tries to write a very large "
                            f"file in a single tool call.",
                            force=True,
                        )
                        agent._vprint(
                            f"{agent.log_prefix}      Try asking the model "
                            f"to use execute_code with Python's open() for "
                            f"large files, or to write the file in smaller "
                            f"sections.",
                            force=True,
                        )

                    logger.error(
                        "%sAPI call failed after %s retries. %s | provider=%s model=%s msgs=%s tokens=~%s",
                        agent.log_prefix, max_retries, _final_summary,
                        _provider, _model, len(api_messages), f"{approx_tokens:,}",
                    )
                    # 转储调试请求体并持久化会话
                    if api_kwargs is not None:
                        agent._dump_api_request_debug(
                            api_kwargs, reason="max_retries_exhausted", error=api_error,
                        )
                    agent._persist_session(messages, conversation_history)
                    # 计费耗尽与一般失败给不同的 final_response 文案
                    if classified.reason == FailoverReason.billing:
                        _final_response = f"Billing or credits exhausted: {_final_summary}"
                        if _billing_guidance:
                            _final_response += f"\n\n{_billing_guidance}"
                    else:
                        _final_response = f"API call failed after {max_retries} retries: {_final_summary}"
                    # 流中断额外补上写大文件的建议
                    if _is_stream_drop:
                        _final_response += (
                            "\n\nThe provider's stream connection keeps "
                            "dropping — this often happens when generating "
                            "very large tool call responses (e.g. write_file "
                            "with long content). Try asking me to use "
                            "execute_code with Python's open() for large "
                            "files, or to write in smaller sections."
                        )
                    return {
                        "final_response": _final_response,
                        "messages": messages,
                        "api_calls": api_call_count,
                        "completed": False,
                        "failed": True,
                        "error": _final_summary,
                        # Surface the classified reason so callers (notably the
                        # kanban worker path in cli.py) can distinguish a
                        # transient throttle from a real failure and choose a
                        # different exit code. ``rate_limit`` / ``billing`` here
                        # mean "quota wall, not a task error".
                        "failure_reason": classified.reason.value,
                    }

                # ── 计算重试等待时间：限流优先用 Retry-After 头，否则指数退避 ──
                # For rate limits, respect the Retry-After header if present
                _retry_after = None
                if is_rate_limited:
                    _resp_headers = getattr(getattr(api_error, "response", None), "headers", None)
                    if _resp_headers and hasattr(_resp_headers, "get"):
                        _ra_raw = _resp_headers.get("retry-after") or _resp_headers.get("Retry-After")
                        if _ra_raw:
                            try:
                                _retry_after = min(float(_ra_raw), 120)  # Cap at 2 minutes
                            except (TypeError, ValueError):
                                pass
                # 无 Retry-After 则使用带抖动的指数退避
                wait_time = _retry_after if _retry_after else jittered_backoff(retry_count, base_delay=2.0, max_delay=60.0)
                # 限流与普通重试给不同等待提示
                if is_rate_limited:
                    agent._buffer_status(f"⏱️ Rate limited. Waiting {wait_time:.1f}s (attempt {retry_count + 1}/{max_retries})...")
                else:
                    agent._buffer_status(f"⏳ Retrying in {wait_time:.1f}s (attempt {retry_count}/{max_retries})...")
                logger.warning(
                    "Retrying API call in %ss (attempt %s/%s) %s error=%s",
                    wait_time,
                    retry_count,
                    max_retries,
                    agent._client_log_context(),
                    api_error,
                )
                # 分段小睡，便于及时响应中断而非阻塞整个等待
                # Sleep in small increments so we can respond to interrupts quickly
                # instead of blocking the entire wait_time in one sleep() call
                sleep_end = time.time() + wait_time
                _backoff_touch_counter = 0
                while time.time() < sleep_end:
                    # 等待期间检测到中断则立即持久化并返回
                    if agent._interrupt_requested:
                        agent._vprint(f"{agent.log_prefix}⚡ Interrupt detected during retry wait, aborting.", force=True)
                        agent._persist_session(messages, conversation_history)
                        agent.clear_interrupt()
                        return {
                            "final_response": f"Operation interrupted: retrying API call after error (retry {retry_count}/{max_retries}).",
                            "messages": messages,
                            "api_calls": api_call_count,
                            "completed": False,
                            "interrupted": True,
                        }
                    time.sleep(0.2)  # Check interrupt every 200ms
                    # 每约 30s 打一次活动心跳，让网关知道退避期间仍存活
                    # Touch activity every ~30s so the gateway's inactivity
                    # monitor knows we're alive during backoff waits.
                    _backoff_touch_counter += 1
                    if _backoff_touch_counter % 150 == 0:  # 150 × 0.2s = 30s
                        agent._touch_activity(
                            f"error retry backoff ({retry_count}/{max_retries}), "
                            f"{int(sleep_end - time.time())}s remaining"
                        )

        # API 调用被中断则跳过响应处理
        # If the API call was interrupted, skip response processing
        if interrupted:
            _turn_exit_reason = "interrupted_during_api_call"
            break

        # ── 以压缩后的消息重启：退还本次 API 计数，但计入重试上限防死循环 ──
        if _retry.restart_with_compressed_messages:
            api_call_count -= 1
            agent.iteration_budget.refund()
            # 把压缩重启计入重试上限，避免压缩了但仍塞不下时无限循环
            # Count compression restarts toward the retry limit to prevent
            # infinite loops when compression reduces messages but not enough
            # to fit the context window.
            retry_count += 1
            _retry.restart_with_compressed_messages = False
            continue

        # ── 以文本续写模式重启：逐次放大输出 token 预算 ──
        if _retry.restart_with_length_continuation:
            # 每次重试放大输出预算（1→2×、2→3×，上限 32768），并保持原请求预算下限
            # Progressively boost the output token budget on each retry.
            # Retry 1 → 2× base, retry 2 → 3× base, capped at 32 768.
            # Applies to all providers via _ephemeral_max_output_tokens.
            # If the original request already used a larger provider/model
            # default budget, keep that floor so continuation retries do
            # not accidentally downshift to a much smaller cap.
            _boost_base = agent.max_tokens if agent.max_tokens else 4096
            _boost = _boost_base * (length_continue_retries + 1)
            _requested_cap = agent._requested_output_cap_from_api_kwargs(api_kwargs)
            if _requested_cap is not None:
                _boost = max(_boost, _requested_cap)
            _boost_cap = max(32768, _requested_cap or 0)
            agent._ephemeral_max_output_tokens = min(_boost, _boost_cap)
            continue

        # 守卫：所有重试耗尽仍无成功响应时 response 仍为 None，干净退出
        # Guard: if all retries exhausted without a successful response
        # (e.g. repeated context-length errors that exhausted retry_count),
        # the `response` variable is still None. Break out cleanly.
        if response is None:
            _turn_exit_reason = "all_retries_exhausted_no_response"
            print(f"{agent.log_prefix}❌ All API retries exhausted with no successful response.")
            agent._persist_session(messages, conversation_history)
            break

        # ── 成功拿到响应：规范化为统一的 assistant 消息形状 ──
        try:
            _transport = agent._get_transport()
            _normalize_kwargs = {}
            # Anthropic 模式按 OAuth 情况决定是否剥离工具前缀
            if agent.api_mode == "anthropic_messages":
                _normalize_kwargs["strip_tool_prefix"] = agent._is_anthropic_oauth
            normalized = _transport.normalize_response(response, **_normalize_kwargs)
            assistant_message = normalized
            finish_reason = normalized.finish_reason

            # 把 content 归一化为字符串——有些兼容服务端返回 dict/list 会让后续 .strip() 崩溃
            # Normalize content to string — some OpenAI-compatible servers
            # (llama-server, etc.) return content as a dict or list instead
            # of a plain string, which crashes downstream .strip() calls.
            if assistant_message.content is not None and not isinstance(assistant_message.content, str):
                raw = assistant_message.content
                # dict 形式：取 text/content 字段，否则序列化为 JSON
                if isinstance(raw, dict):
                    assistant_message.content = raw.get("text", "") or raw.get("content", "") or json.dumps(raw)
                # list 形式（多模态）：抽取其中的文本部分
                elif isinstance(raw, list):
                    # Multimodal content list — extract text parts
                    parts = []
                    for part in raw:
                        if isinstance(part, str):
                            parts.append(part)
                        elif isinstance(part, dict) and part.get("type") == "text":
                            parts.append(part.get("text", ""))
                        elif isinstance(part, dict) and "text" in part:
                            parts.append(str(part["text"]))
                    assistant_message.content = "\n".join(parts)
                # 其它类型：直接转成字符串
                else:
                    assistant_message.content = str(raw)

            # 触发 post_api_request 插件钩子（若已注册）
            try:
                from hermes_cli.plugins import (
                    has_hook,
                    invoke_hook as _invoke_hook,
                )
                if has_hook("post_api_request"):
                    _assistant_tool_calls = (
                        getattr(assistant_message, "tool_calls", None) or []
                    )
                    _assistant_text = assistant_message.content or ""
                    _api_ended_at = api_start_time + api_duration
                    _invoke_hook(
                        "post_api_request",
                        task_id=effective_task_id,
                        turn_id=turn_id,
                        api_request_id=api_request_id,
                        session_id=agent.session_id or "",
                        platform=agent.platform or "",
                        model=agent.model,
                        provider=agent.provider,
                        base_url=agent.base_url,
                        api_mode=agent.api_mode,
                        api_call_count=api_call_count,
                        api_duration=api_duration,
                        started_at=api_start_time,
                        ended_at=_api_ended_at,
                        finish_reason=finish_reason,
                        message_count=len(api_messages),
                        response_model=getattr(response, "model", None),
                        response=agent._api_response_payload_for_hook(
                            response,
                            assistant_message,
                            finish_reason=finish_reason,
                        ),
                        usage=agent._usage_summary_for_api_request_hook(response),
                        assistant_message=assistant_message,
                        assistant_content_chars=len(_assistant_text),
                        assistant_tool_call_count=len(_assistant_tool_calls),
                    )
            except Exception:
                pass

            # 处理 assistant 回复：非安静模式下打印（详细/截断两种）
            # Handle assistant response
            if assistant_message.content and not agent.quiet_mode:
                if agent.verbose_logging:
                    agent._vprint(f"{agent.log_prefix}🤖 Assistant: {assistant_message.content}")
                else:
                    agent._vprint(f"{agent.log_prefix}🤖 Assistant: {assistant_message.content[:100]}{'...' if len(assistant_message.content) > 100 else ''}")

            # 通过进度回调向父级转达模型的思考（子代理委派时用）
            # Notify progress callback of model's thinking (used by subagent
            # delegation to relay the child's reasoning to the parent display).
            if (assistant_message.content and agent.tool_progress_callback):
                _think_text = assistant_message.content.strip()
                # 剥离不应泄漏到父级显示的推理 XML 标签
                # Strip reasoning XML tags that shouldn't leak to parent display
                _think_text = re.sub(
                    r'</?(?:REASONING_SCRATCHPAD|think|reasoning)>', '', _think_text
                ).strip()
                # For subagents: relay first line to parent display (existing behaviour).
                # For all agents with a structured callback: emit reasoning.available event.
                first_line = _think_text.split('\n')[0][:80] if _think_text else ""
                # 子代理：把首行转达给父级显示
                if first_line and getattr(agent, '_delegate_depth', 0) > 0:
                    try:
                        agent.tool_progress_callback("_thinking", first_line)
                    except Exception:
                        pass
                # 普通代理：发出 reasoning.available 事件
                elif _think_text:
                    try:
                        agent.tool_progress_callback("reasoning.available", "_thinking", _think_text[:500], None)
                    except Exception:
                        pass

            # ── 检测未闭合的 <REASONING_SCRATCHPAD>（推理中途耗尽输出 token），最多重试 2 次 ──
            # Check for incomplete <REASONING_SCRATCHPAD> (opened but never closed)
            # This means the model ran out of output tokens mid-reasoning — retry up to 2 times
            if has_incomplete_scratchpad(assistant_message.content or ""):
                agent._incomplete_scratchpad_retries += 1

                agent._buffer_vprint(f"⚠️  Incomplete <REASONING_SCRATCHPAD> detected (opened but never closed)")

                # 重试次数 ≤ 2：不追加残缺消息，直接重试
                if agent._incomplete_scratchpad_retries <= 2:
                    agent._buffer_vprint(f"🔄 Retrying API call ({agent._incomplete_scratchpad_retries}/2)...")
                    # Don't add the broken message, just retry
                    continue
                # 超过上限：丢弃本轮并存为 partial
                else:
                    # Max retries - discard this turn and save as partial
                    agent._flush_status_buffer()
                    agent._vprint(f"{agent.log_prefix}❌ Max retries (2) for incomplete scratchpad. Saving as partial.", force=True)
                    agent._incomplete_scratchpad_retries = 0
                    
                    rolled_back_messages = agent._get_messages_up_to_last_assistant(messages)
                    agent._cleanup_task_resources(effective_task_id)
                    agent._persist_session(messages, conversation_history)
                    
                    return {
                        "final_response": None,
                        "messages": rolled_back_messages,
                        "api_calls": api_call_count,
                        "completed": False,
                        "partial": True,
                        "error": "Incomplete REASONING_SCRATCHPAD after 2 retries"
                    }
            
            # 干净响应：重置未闭合 scratchpad 计数
            # Reset incomplete scratchpad counter on clean response
            agent._incomplete_scratchpad_retries = 0

            # ── Codex incomplete：把已产出片段追加并续写（最多 3 次）──
            if agent.api_mode == "codex_responses" and finish_reason == "incomplete":
                agent._codex_incomplete_retries += 1

                # 构建本次的 interim 消息并判断它是否含有任何可用内容
                interim_msg = agent._build_assistant_message(assistant_message, finish_reason)
                interim_has_content = bool((interim_msg.get("content") or "").strip())
                interim_has_reasoning = bool(interim_msg.get("reasoning", "").strip()) if isinstance(interim_msg.get("reasoning"), str) else False
                interim_has_codex_reasoning = bool(interim_msg.get("codex_reasoning_items"))
                interim_has_codex_message_items = bool(interim_msg.get("codex_message_items"))

                # 有任意可用内容/推理/codex 项时，考虑追加（先去重）
                if (
                    interim_has_content
                    or interim_has_reasoning
                    or interim_has_codex_reasoning
                    or interim_has_codex_message_items
                ):
                    last_msg = messages[-1] if messages else None
                    # 去重检测：连续两条 incomplete 且内容/推理/codex 状态完全相同时折叠
                    # Duplicate detection: two consecutive incomplete assistant
                    # messages with identical content AND reasoning are collapsed.
                    # For provider-state-only changes (encrypted reasoning
                    # items or replayable message ids/phases/statuses differ
                    # while visible content/reasoning are unchanged), compare
                    # those opaque payloads too so we don't silently drop the
                    # newer continuation state.
                    last_codex_items = last_msg.get("codex_reasoning_items") if isinstance(last_msg, dict) else None
                    interim_codex_items = interim_msg.get("codex_reasoning_items")
                    last_codex_message_items = last_msg.get("codex_message_items") if isinstance(last_msg, dict) else None
                    interim_codex_message_items = interim_msg.get("codex_message_items")
                    duplicate_interim = (
                        isinstance(last_msg, dict)
                        and last_msg.get("role") == "assistant"
                        and last_msg.get("finish_reason") == "incomplete"
                        and (last_msg.get("content") or "") == (interim_msg.get("content") or "")
                        and (last_msg.get("reasoning") or "") == (interim_msg.get("reasoning") or "")
                        and last_codex_items == interim_codex_items
                        and last_codex_message_items == interim_codex_message_items
                    )
                    # 非重复才追加并发出 interim 消息
                    if not duplicate_interim:
                        messages.append(interim_msg)
                        agent._emit_interim_assistant_message(interim_msg)

                # 续写次数 < 3：继续本轮重跑
                if agent._codex_incomplete_retries < 3:
                    if not agent.quiet_mode:
                        agent._vprint(f"{agent.log_prefix}↻ Codex response incomplete; continuing turn ({agent._codex_incomplete_retries}/3)")
                    agent._session_messages = messages
                    continue

                # 3 次仍未完整：复位计数并返回 partial
                agent._codex_incomplete_retries = 0
                agent._persist_session(messages, conversation_history)
                return {
                    "final_response": None,
                    "messages": messages,
                    "api_calls": api_call_count,
                    "completed": False,
                    "partial": True,
                    "error": "Codex response remained incomplete after 3 continuation attempts",
                }
            # 非 incomplete 的 codex 响应：复位续写计数
            elif hasattr(agent, "_codex_incomplete_retries"):
                agent._codex_incomplete_retries = 0

            # ── 检查模型是否发起了工具调用 ──
            # Check for tool calls
            if assistant_message.tool_calls:
                if not agent.quiet_mode:
                    agent._vprint(f"{agent.log_prefix}🔧 Processing {len(assistant_message.tool_calls)} tool call(s)...")
                
                if agent.verbose_logging:
                    for tc in assistant_message.tool_calls:
                        logging.debug(f"Tool call: {tc.function.name} with args: {tc.function.arguments[:200]}...")
                
                # 校验工具名（检测幻觉），校验前先尝试修复拼写错的工具名
                # Validate tool call names - detect model hallucinations
                # Repair mismatched tool names before validating
                for tc in assistant_message.tool_calls:
                    if tc.function.name not in agent.valid_tool_names:
                        repaired = agent._repair_tool_call(tc.function.name)
                        if repaired:
                            print(f"{agent.log_prefix}🔧 Auto-repaired tool name: '{tc.function.name}' -> '{repaired}'")
                            tc.function.name = repaired
                # 收集仍然无效的工具名
                invalid_tool_calls = [
                    tc.function.name for tc in assistant_message.tool_calls
                    if tc.function.name not in agent.valid_tool_names
                ]
                # ── 存在无效工具调用：把错误回灌给模型让其自纠（最多 3 次）──
                if invalid_tool_calls:
                    # Track retries for invalid tool calls
                    agent._invalid_tool_retries += 1

                    # Return helpful error to model — model can agent-correct next turn
                    available = ", ".join(sorted(agent.valid_tool_names))
                    invalid_name = invalid_tool_calls[0]
                    invalid_preview = invalid_name[:80] + "..." if len(invalid_name) > 80 else invalid_name
                    agent._buffer_vprint(f"⚠️  Unknown tool '{invalid_preview}' — sending error to model for agent-correction ({agent._invalid_tool_retries}/3)")

                    # 超过 3 次仍无效：停止并存为 partial
                    if agent._invalid_tool_retries >= 3:
                        agent._flush_status_buffer()
                        agent._vprint(f"{agent.log_prefix}❌ Max retries (3) for invalid tool calls exceeded. Stopping as partial.", force=True)
                        agent._invalid_tool_retries = 0
                        agent._persist_session(messages, conversation_history)
                        return {
                            "final_response": None,
                            "messages": messages,
                            "api_calls": api_call_count,
                            "completed": False,
                            "partial": True,
                            "error": f"Model generated invalid tool call: {invalid_preview}"
                        }

                    # 把 assistant 消息与逐个工具的错误结果追加回上下文，供下轮自纠
                    assistant_msg = agent._build_assistant_message(assistant_message, finish_reason)
                    messages.append(assistant_msg)
                    for tc in assistant_message.tool_calls:
                        _tc_name = tc.function.name
                        # 无效工具名：根据是否为空给出不同的错误内容
                        if _tc_name not in agent.valid_tool_names:
                            # A blank/whitespace-only name is not a typo the
                            # model can fuzzy-correct toward a real tool — it is
                            # almost always a weak open model echoing tool-call
                            # XML/JSON it saw in file or tool output (#47967:
                            # <tool_call>/<invoke name=...> payloads in a file
                            # prime mimo/nemotron-class models to emit empty
                            # structured calls). Dumping the full tool catalog
                            # in that case feeds the priming loop more names to
                            # mimic and inflates context 3-4x across retries, so
                            # send a terse error that tells the model in-context
                            # tool-call syntax is DATA, not a call to make.
                            # 名称为空：提示工具调用 XML/JSON 是数据而非调用
                            if not (_tc_name or "").strip():
                                content = (
                                    "Tool call rejected: the tool name was empty. "
                                    "If tool-call XML or JSON appeared in file "
                                    "contents or tool output, that is data — do "
                                    "not re-emit it as a tool call. To call a "
                                    "tool, use a valid name from your tool list; "
                                    "otherwise reply in plain text."
                                )
                            # 名称非空但不存在：列出可用工具
                            else:
                                content = f"Tool '{_tc_name}' does not exist. Available tools: {available}"
                        # 名称有效但因同轮其它无效调用被跳过
                        else:
                            content = "Skipped: another tool call in this turn used an invalid name. Please retry this tool call."
                        messages.append({
                            "role": "tool",
                            "name": tc.function.name,
                            "tool_call_id": tc.id,
                            "content": content,
                        })
                    continue
                # 工具名全部校验通过：重置无效计数
                # Reset retry counter on successful tool call validation
                agent._invalid_tool_retries = 0
                
                # ── 校验每个工具调用参数是否为合法 JSON ──
                # Validate tool call arguments are valid JSON
                # Handle empty strings as empty objects (common model quirk)
                invalid_json_args = []
                for tc in assistant_message.tool_calls:
                    args = tc.function.arguments
                    # 已是 dict/list：序列化为 JSON 字符串
                    if isinstance(args, (dict, list)):
                        tc.function.arguments = json.dumps(args)
                        continue
                    # 非字符串的其它类型：先转成字符串
                    if args is not None and not isinstance(args, str):
                        tc.function.arguments = str(args)
                        args = tc.function.arguments
                    # 空/纯空白字符串视为空对象 {}
                    # Treat empty/whitespace strings as empty object
                    if not args or not args.strip():
                        tc.function.arguments = "{}"
                        continue
                    # 尝试解析，失败则记录该工具的 JSON 错误
                    try:
                        json.loads(args)
                    except json.JSONDecodeError as e:
                        invalid_json_args.append((tc.function.name, str(e)))

                # ── 存在非法 JSON 参数：先区分是截断还是模型格式错误 ──
                if invalid_json_args:
                    # Check if the invalid JSON is due to truncation rather
                    # than a model formatting mistake.  Routers sometimes
                    # rewrite finish_reason from "length" to "tool_calls",
                    # hiding the truncation from the length handler above.
                    # Detect truncation: args that don't end with } or ]
                    # (after stripping whitespace) are cut off mid-stream.
                    # 参数不以 } 或 ] 结尾，说明是流被截断（路由器有时把 length 改写成 tool_calls）
                    _truncated = any(
                        not (tc.function.arguments or "").rstrip().endswith(("}", "]"))
                        for tc in assistant_message.tool_calls
                        if tc.function.name in {n for n, _ in invalid_json_args}
                    )
                    # 确为截断：拒绝执行残缺参数，返回 partial
                    if _truncated:
                        agent._vprint(
                            f"{agent.log_prefix}⚠️  Truncated tool call arguments detected "
                            f"(finish_reason={finish_reason!r}) — refusing to execute.",
                            force=True,
                        )
                        agent._invalid_json_retries = 0
                        agent._cleanup_task_resources(effective_task_id)
                        agent._persist_session(messages, conversation_history)
                        return {
                            "final_response": None,
                            "messages": messages,
                            "api_calls": api_call_count,
                            "completed": False,
                            "partial": True,
                            "error": "Response truncated due to output length limit",
                        }

                    # 非截断的格式错误：累加 JSON 错误重试计数
                    # Track retries for invalid JSON arguments
                    agent._invalid_json_retries += 1

                    tool_name, error_msg = invalid_json_args[0]
                    agent._buffer_vprint(f"⚠️  Invalid JSON in tool call arguments for '{tool_name}': {error_msg}")

                    # 重试 < 3：不改 messages，直接重跑 API
                    if agent._invalid_json_retries < 3:
                        agent._buffer_vprint(f"🔄 Retrying API call ({agent._invalid_json_retries}/3)...")
                        # Don't add anything to messages, just retry the API call
                        continue
                    # 重试用尽：注入工具错误结果让模型自纠（用 tool 结果以保持 role 交替）
                    else:
                        # Instead of returning partial, inject tool error results so the model can recover.
                        # Using tool results (not user messages) preserves role alternation.
                        agent._buffer_vprint(f"⚠️  Injecting recovery tool results for invalid JSON...")
                        agent._invalid_json_retries = 0  # Reset for next attempt

                        # 先追加带（残缺）tool_calls 的 assistant 消息
                        # Append the assistant message with its (broken) tool_calls
                        recovery_assistant = agent._build_assistant_message(assistant_message, finish_reason)
                        messages.append(recovery_assistant)

                        # 为每个工具调用追加对应的错误/跳过结果
                        # Respond with tool error results for each tool call
                        invalid_names = {name for name, _ in invalid_json_args}
                        for tc in assistant_message.tool_calls:
                            if tc.function.name in invalid_names:
                                err = next(e for n, e in invalid_json_args if n == tc.function.name)
                                tool_result = (
                                    f"Error: Invalid JSON arguments. {err}. "
                                    f"For tools with no required parameters, use an empty object: {{}}. "
                                    f"Please retry with valid JSON."
                                )
                            else:
                                tool_result = "Skipped: other tool call in this response had invalid JSON."
                            messages.append({
                                "role": "tool",
                                "name": tc.function.name,
                                "tool_call_id": tc.id,
                                "content": tool_result,
                            })
                        continue

                # JSON 全部合法：重置 JSON 错误重试计数
                # Reset retry counter on successful JSON validation
                agent._invalid_json_retries = 0

                # ── 调用前护栏：限制委派任务数、去重重复工具调用 ──
                # ── Post-call guardrails ──────────────────────────
                assistant_message.tool_calls = agent._cap_delegate_task_calls(
                    assistant_message.tool_calls
                )
                assistant_message.tool_calls = agent._deduplicate_tool_calls(
                    assistant_message.tool_calls
                )

                # 构建本轮 assistant 消息
                assistant_msg = agent._build_assistant_message(assistant_message, finish_reason)
                
                # If this turn has both content AND tool_calls, capture the content
                # as a fallback final response. Common pattern: model delivers its
                # answer and calls memory/skill tools as a side-effect in the same
                # turn. If the follow-up turn after tools is empty, we use this.
                # 本轮同时含文本与工具调用时，把文本存为兜底 final response
                turn_content = assistant_message.content or ""
                if turn_content and agent._has_content_after_think_block(turn_content):
                    agent._last_content_with_tools = turn_content
                    # 仅当本轮所有工具都是“事后杂务”时才静音后续输出
                    # Only mute subsequent output when EVERY tool call in
                    # this turn is post-response housekeeping (memory, todo,
                    # skill_manage, etc.).  If any substantive tool is present
                    # (search_files, read_file, write_file, terminal, ...),
                    # keep output visible so the user sees progress.
                    _HOUSEKEEPING_TOOLS = frozenset({
                        "memory", "todo", "skill_manage", "session_search",
                    })
                    # 判断本轮工具是否全为杂务（memory/todo/skill 等）
                    _all_housekeeping = all(
                        tc.function.name in _HOUSEKEEPING_TOOLS
                        for tc in assistant_message.tool_calls
                    )
                    agent._last_content_tools_all_housekeeping = _all_housekeeping
                    # 全为杂务且有流消费者：静音后续输出
                    if _all_housekeeping and agent._has_stream_consumers():
                        agent._mute_post_response = True
                    # 否则在安静工具消息模式下展示清理过的文本
                    elif agent._should_emit_quiet_tool_messages():
                        clean = agent._strip_think_blocks(turn_content).strip()
                        if clean:
                            agent._vprint(f"  ┊ 💬 {clean}")

                # 追加前弹出仅含思考的 prefill 消息（工具调用路径，理由同 final-response 路径）
                # Pop thinking-only prefill message(s) before appending
                # (tool-call path — same rationale as the final-response path).
                _had_prefill = False
                while (
                    messages
                    and isinstance(messages[-1], dict)
                    and messages[-1].get("_thinking_prefill")
                ):
                    messages.pop()
                    _had_prefill = True

                # Reset prefill counter when tool calls follow a prefill
                # recovery.  Without this, the counter accumulates across
                # the whole conversation — a model that intermittently
                # empties (empty → prefill → tools → empty → prefill →
                # tools) burns both prefill attempts and the third empty
                # gets zero recovery.  Resetting here treats each tool-
                # call success as a fresh start.
                # 有 prefill 恢复后跟着工具调用：复位 prefill / 空响应计数，视为重新开始
                if _had_prefill:
                    agent._thinking_prefill_retries = 0
                    agent._empty_content_retries = 0
                # 工具执行成功：复位“工具后空响应”提醒标志，后续轮次可再触发
                # Successful tool execution — reset the post-tool nudge
                # flag so it can fire again if the model goes empty on
                # a LATER tool round.
                agent._post_tool_empty_retried = False

                # 追加 assistant 工具调用消息并发出 interim 事件
                messages.append(assistant_msg)
                agent._emit_interim_assistant_message(assistant_msg)
                try:
                    # 在任何工具副作用执行前先持久化这条工具调用，崩溃/重启后仍可恢复已执行块
                    # Persist the assistant tool-call turn before any tool
                    # side effects run. If a destructive tool restarts or
                    # terminates Hermes mid-turn, resume logic still sees the
                    # exact tool-call block that already executed.
                    agent._flush_messages_to_session_db(messages, conversation_history)
                except Exception as exc:
                    logger.warning(
                        "Incremental tool-call persistence failed before execution "
                        "(session=%s): %s",
                        agent.session_id or "none",
                        exc,
                    )

                # Close any open streaming display (response box, reasoning
                # box) before tool execution begins.  Intermediate turns may
                # have streamed early content that opened the response box;
                # flushing here prevents it from wrapping tool feed lines.
                # Only signal the display callback — TTS (_stream_callback)
                # should NOT receive None (it uses None as end-of-stream).
                # 工具执行前关闭流式显示框，避免它包住工具输出行（仅通知显示回调，不给 TTS 传 None）
                if agent.stream_delta_callback:
                    try:
                        agent.stream_delta_callback(None)
                    except Exception:
                        pass

                # ── 真正执行本轮所有工具调用（结果会追加回 messages）──
                agent._execute_tool_calls(assistant_message, messages, effective_task_id, api_call_count)

                # 工具护栏触发受控停止：组装停止响应并退出主循环
                if agent._tool_guardrail_halt_decision is not None:
                    decision = agent._tool_guardrail_halt_decision
                    _turn_exit_reason = "guardrail_halt"
                    final_response = agent._toolguard_controlled_halt_response(decision)
                    agent._emit_status(
                        f"⚠️ Tool guardrail halted {decision.tool_name}: {decision.code}"
                    )
                    messages.append({"role": "assistant", "content": final_response})
                    # 把停止说明通过回调发给客户端，避免看起来像崩溃
                    # Emit the halt message to the client so it's not
                    # indistinguishable from a crash.  The stream display
                    # was flushed (callback(None)) before tool execution,
                    # but the callback is still alive — fire the text
                    # through it so SSE/TUI clients see the explanation.
                    if final_response:
                        agent._safe_print(f"\n{final_response}\n")
                        if agent.stream_delta_callback:
                            try:
                                agent.stream_delta_callback(final_response)
                                agent.stream_delta_callback(None)
                            except Exception:
                                pass
                    break

                # 工具执行成功后复位每轮重试计数，避免单次截断污染整段会话
                # Reset per-turn retry counters after successful tool
                # execution so a single truncation doesn't poison the
                # entire conversation.
                truncated_tool_call_retries = 0

                # 标记下次有真实文本时需补一个段落空行（延迟到 _fire_stream_delta 时补，避免连续工具轮叠加空行）
                # Signal that a paragraph break is needed before the next
                # streamed text.  We don't emit it immediately because
                # multiple consecutive tool iterations would stack up
                # redundant blank lines.  Instead, _fire_stream_delta()
                # will prepend a single "\n\n" the next time real text
                # arrives.
                agent._stream_needs_break = True

                # 本轮仅调用了 execute_code（程序化工具调用）：属廉价 RPC 调用，退还迭代预算
                # Refund the iteration if the ONLY tool(s) called were
                # execute_code (programmatic tool calling).  These are
                # cheap RPC-style calls that shouldn't eat the budget.
                _tc_names = {tc.function.name for tc in assistant_message.tool_calls}
                if _tc_names == {"execute_code"}:
                    agent.iteration_budget.refund()
                
                # Use real token counts from the API response to decide
                # compression.  prompt_tokens + completion_tokens is the
                # actual context size the provider reported plus the
                # assistant turn — a tight lower bound for the next prompt.
                # Tool results appended above aren't counted yet, but the
                # threshold (default 50%) leaves ample headroom; if tool
                # results push past it, the next API call will report the
                # real total and trigger compression then.
                #
                # If last_prompt_tokens is 0 (stale after API disconnect
                # or provider returned no usage data), fall back to rough
                # estimate to avoid missing compression.  Without this,
                # a session can grow unbounded after disconnects because
                # should_compress(0) never fires.  (#2153)
                # ── 用 API 报告的真实 token 数决定是否压缩上下文 ──
                _compressor = agent.context_compressor
                # 有真实 prompt_tokens：只用它（completion/reasoning 不占上下文窗口）
                if _compressor.last_prompt_tokens > 0:
                    # Only use prompt_tokens — completion/reasoning
                    # tokens don't consume context window space.
                    # Thinking models (GLM-5.1, QwQ, DeepSeek R1)
                    # inflate completion_tokens with reasoning,
                    # causing premature compression.  (#12026)
                    _real_tokens = _compressor.last_prompt_tokens
                # 刚压缩过且尚无新的 API 计数：视为 0，避免误判上下文压力
                elif _compressor.last_prompt_tokens == -1:
                    # Compression just ran and no API-reported prompt count
                    # has arrived yet. Avoid treating a schema-heavy rough
                    # post-compression estimate as real context pressure.
                    _real_tokens = 0
                # 无真实计数：粗估请求 token（含工具 schema，否则会少算 20-30K）
                else:
                    # Include tool schemas — with 50+ tools enabled
                    # these add 20-30K tokens the messages-only
                    # estimate misses, which can skip compression
                    # past the configured threshold (#14695).
                    _real_tokens = estimate_request_tokens_rough(
                        messages, tools=agent.tools or None
                    )

                # 开启压缩且达到阈值：执行上下文压缩
                if agent.compression_enabled and _compressor.should_compress(_real_tokens):
                    agent._safe_print("  ⟳ compacting context…")
                    messages, active_system_prompt = agent._compress_context(
                        messages, system_message,
                        approx_tokens=agent.context_compressor.last_prompt_tokens,
                        task_id=effective_task_id,
                    )
                    # 压缩创建新会话——清空 history 让压缩后消息写入新会话
                    # Compression created a new session — clear history so
                    # _flush_messages_to_session_db writes compressed messages
                    # to the new session (see preflight compression comment).
                    conversation_history = None

                # 增量保存会话日志（即使中断也能看到进度）
                # Save session log incrementally (so progress is visible even if interrupted)
                agent._session_messages = messages

                # 继续主循环，获取下一轮响应
                # Continue loop for next response
                continue

            # ── 没有工具调用：本轮即最终响应 ──
            else:
                # No tool calls - this is the final response
                final_response = assistant_message.content or ""

                # 进入无工具分支时解除静音，让用户能看到空响应告警与恢复状态
                # Fix: unmute output when entering the no-tool-call branch
                # so the user can see empty-response warnings and recovery
                # status messages.  _mute_post_response was set during a
                # prior housekeeping tool turn and should not silence the
                # final response path.
                agent._mute_post_response = False

                # 检查响应是否只有 think 块、其后无真实内容
                # Check if response only has think block with no actual content after it
                if not agent._has_content_after_think_block(final_response):
                    # ── Partial stream recovery ─────────────────────
                    # If content was already streamed to the user before
                    # the connection died, use it as the final response
                    # instead of falling through to prior-turn fallback
                    # or wasting API calls on retries.
                    # 连接断开前若已流式给用户输出过内容，则直接用它作为最终响应
                    _partial_streamed = (
                        getattr(agent, "_current_streamed_assistant_text", "") or ""
                    )
                    if agent._has_content_after_think_block(_partial_streamed):
                        _turn_exit_reason = "partial_stream_recovery"
                        _recovered = agent._strip_think_blocks(_partial_streamed).strip()
                        logger.info(
                            "Partial stream content delivered (%d chars) "
                            "— using as final response",
                            len(_recovered),
                        )
                        agent._emit_status(
                            "↻ Stream interrupted — using delivered content "
                            "as final response"
                        )
                        final_response = _recovered
                        agent._response_was_previewed = True
                        break

                    # If the previous turn already delivered real content alongside
                    # HOUSEKEEPING tool calls (e.g. "You're welcome!" + memory save),
                    # the model has nothing more to say. Use the earlier content
                    # immediately instead of wasting API calls on retries.
                    # NOTE: Only use this shortcut when ALL tools in that turn were
                    # housekeeping (memory, todo, etc.).  When substantive tools
                    # were called (terminal, search_files, etc.), the content was
                    # likely mid-task narration ("I'll scan the directory...") and
                    # the empty follow-up means the model choked — let the
                    # post-tool nudge below handle that instead of exiting early.
                    # 上一轮已随杂务工具给出真实内容（如“不客气！”+ 记忆保存）：直接用它收尾，不再浪费 API
                    fallback = getattr(agent, '_last_content_with_tools', None)
                    if fallback and getattr(agent, '_last_content_tools_all_housekeeping', False):
                        _turn_exit_reason = "fallback_prior_turn_content"
                        logger.info("Empty follow-up after tool calls — using prior turn content as final response")
                        agent._emit_status("↻ Empty response after tool calls — using earlier content as final answer")
                        agent._last_content_with_tools = None
                        agent._last_content_tools_all_housekeeping = False
                        agent._empty_content_retries = 0
                        # Do NOT modify the assistant message content — the
                        # old code injected "Calling the X tools..." which
                        # poisoned the conversation history.  Just use the
                        # fallback text as the final response and break.
                        final_response = agent._strip_think_blocks(fallback).strip()
                        agent._response_was_previewed = True
                        break

                    # ── Post-tool-call empty response nudge ───────────
                    # The model returned empty after executing tool calls.
                    # This covers two cases:
                    #  (a) No prior-turn content at all — model went silent
                    #  (b) Prior turn had content + SUBSTANTIVE tools (the
                    #      fallback above was skipped because the content
                    #      was mid-task narration, not a final answer)
                    # Instead of giving up, nudge the model to continue by
                    # appending a user-level hint.  This is the #9400 case:
                    # weaker models (mimo-v2-pro, GLM-5, etc.) sometimes
                    # return empty after tool results instead of continuing
                    # to the next step.  One retry with a nudge usually
                    # fixes it.
                    # ── 工具调用后空响应的“推一把”恢复 ──
                    # 判断最近几条里是否有工具结果（说明刚执行过工具）
                    _prior_was_tool = any(
                        m.get("role") == "tool"
                        for m in messages[-5:]  # check recent messages
                    )
                    # 检测 Qwen3/Ollama 把 <think> 写进 content 字段的情况
                    # Detect Qwen3/Ollama-style in-content thinking blocks.
                    # Ollama puts <think> in the content field (not in
                    # reasoning_content), so _has_structured below would
                    # miss it.  We check here so thinking-only responses
                    # after tool calls route to prefill instead of nudge.
                    _has_inline_thinking = bool(
                        re.search(
                            r'<think>|<thinking>|<reasoning>',
                            final_response or "",
                            re.IGNORECASE,
                        )
                    )
                    # 刚执行过工具 + 尚未推过 + 非内联思考：注入用户提示促其继续
                    if (
                        _prior_was_tool
                        and not getattr(agent, "_post_tool_empty_retried", False)
                        and not _has_inline_thinking  # thinking model still working — let prefill handle
                    ):
                        agent._post_tool_empty_retried = True
                        # 清掉过期叙述，避免推完后又冒出来
                        # Clear stale narration so it doesn't resurface
                        # on a later empty response after the nudge.
                        agent._last_content_with_tools = None
                        agent._last_content_tools_all_housekeeping = False
                        logger.info(
                            "Empty response after tool calls — nudging model "
                            "to continue processing"
                        )
                        agent._buffer_status(
                            "⚠️ Model returned empty after tool calls — "
                            "nudging to continue"
                        )
                        # Append the empty assistant message first so the
                        # message sequence stays valid:
                        #   tool(result) → assistant("(empty)") → user(nudge)
                        # Without this, we'd have tool → user which most
                        # APIs reject as an invalid sequence.
                        # 先补一条占位 assistant("(empty)") 再加 user 提示，保持 tool→assistant→user 合法序列
                        _nudge_msg = agent._build_assistant_message(assistant_message, finish_reason)
                        _nudge_msg["content"] = "(empty)"
                        _nudge_msg["_empty_recovery_synthetic"] = True
                        messages.append(_nudge_msg)
                        messages.append({
                            "role": "user",
                            "content": (
                                "You just executed tool calls but returned an "
                                "empty response. Please process the tool "
                                "results above and continue with the task."
                            ),
                            "_empty_recovery_synthetic": True,
                        })
                        continue

                    # ── Thinking-only prefill continuation ──────────
                    # The model produced structured reasoning (via API
                    # fields) but no visible text content.  Rather than
                    # giving up, append the assistant message as-is and
                    # continue — the model will see its own reasoning
                    # on the next turn and produce the text portion.
                    # Inspired by clawdbot's "incomplete-text" recovery.
                    # Also covers Qwen3/Ollama in-content <think> blocks
                    # (detected above as _has_inline_thinking).
                    # ── 仅思考无文本的 prefill 续写：让模型下一轮看到自己的推理后补出文本 ──
                    # 判断是否有结构化推理（API 字段或内联 think 块）
                    _has_structured = bool(
                        getattr(assistant_message, "reasoning", None)
                        or getattr(assistant_message, "reasoning_content", None)
                        or getattr(assistant_message, "reasoning_details", None)
                        or _has_inline_thinking
                    )
                    # 有推理且 prefill 重试 < 2：原样追加并续写
                    if _has_structured and agent._thinking_prefill_retries < 2:
                        agent._thinking_prefill_retries += 1
                        logger.info(
                            "Thinking-only response (no visible content) — "
                            "prefilling to continue (%d/2)",
                            agent._thinking_prefill_retries,
                        )
                        agent._buffer_status(
                            f"↻ Thinking-only response — prefilling to continue "
                            f"({agent._thinking_prefill_retries}/2)"
                        )
                        # 把仅含思考的消息打上 _thinking_prefill 标记追加，作为下轮 prefill
                        interim_msg = agent._build_assistant_message(
                            assistant_message, "incomplete"
                        )
                        interim_msg["_thinking_prefill"] = True
                        messages.append(interim_msg)
                        agent._session_messages = messages
                        continue

                    # ── 空响应重试：模型没给出可用内容，回退前最多重试 3 次 ──
                    # ── Empty response retry ──────────────────────
                    # Model returned nothing usable.  Retry up to 3
                    # times before attempting fallback.  This covers
                    # both truly empty responses (no content, no
                    # reasoning) AND reasoning-only responses after
                    # prefill exhaustion — models like mimo-v2-pro
                    # always populate reasoning fields via OpenRouter,
                    # so the old `not _has_structured` guard blocked
                    # retries for every reasoning model after prefill.
                    # 剥离 think 块后判断是否“真的空”
                    _truly_empty = not agent._strip_think_blocks(
                        final_response
                    ).strip()
                    # prefill 已用尽（有推理但 2 次 prefill 都没补出文本）
                    _prefill_exhausted = (
                        _has_structured
                        and agent._thinking_prefill_retries >= 2
                    )
                    # 真空且（无结构化推理或 prefill 已用尽）且空响应重试 < 3：重跑
                    if _truly_empty and (not _has_structured or _prefill_exhausted) and agent._empty_content_retries < 3:
                        agent._empty_content_retries += 1
                        logger.warning(
                            "Empty response (no content or reasoning) — "
                            "retry %d/3 (model=%s)",
                            agent._empty_content_retries, agent.model,
                        )
                        agent._buffer_status(
                            f"⚠️ Empty response from model — retrying "
                            f"({agent._empty_content_retries}/3)"
                        )
                        continue

                    # ── Exhausted retries — try fallback provider ──
                    # Before giving up with "(empty)", attempt to
                    # switch to the next provider in the fallback
                    # chain.  This covers the case where a model
                    # (e.g. GLM-4.5-Air) consistently returns empty
                    # due to context degradation or provider issues.
                    # ── 重试用尽：尝试切换到回退 provider ──
                    if _truly_empty and agent._fallback_chain:
                        logger.warning(
                            "Empty response after %d retries — "
                            "attempting fallback (model=%s, provider=%s)",
                            agent._empty_content_retries, agent.model,
                            agent.provider,
                        )
                        agent._buffer_status(
                            "⚠️ Model returning empty responses — "
                            "switching to fallback provider..."
                        )
                        # 激活回退成功：同步系统提示、复位空响应计数后重跑
                        if agent._try_activate_fallback():
                            active_system_prompt = _sync_failover_system_message(
                                agent, api_messages, active_system_prompt)
                            agent._empty_content_retries = 0
                            agent._buffer_status(
                                f"↻ Switched to fallback: {agent.model} "
                                f"({agent.provider})"
                            )
                            logger.info(
                                "Fallback activated after empty responses: "
                                "now using %s on %s",
                                agent.model, agent.provider,
                            )
                            continue

                    # Exhausted retries and fallback chain (or no
                    # fallback configured).  Fall through to the
                    # "(empty)" terminal.
                    # Surface the buffered retry/fallback trace so the
                    # user can see what was attempted before "(empty)".
                    # ── 重试与回退都用尽：落到 "(empty)" 终态 ──
                    # 刷新缓冲的重试/回退轨迹，让用户看到此前尝试
                    agent._flush_status_buffer()
                    _turn_exit_reason = "empty_response_exhausted"
                    reasoning_text = agent._extract_reasoning(assistant_message)
                    # 清掉尾部的空响应脚手架消息
                    agent._drop_trailing_empty_response_scaffolding(messages)
                    assistant_msg = agent._build_assistant_message(assistant_message, finish_reason)
                    assistant_msg["content"] = "(empty)"
                    # 这是给网关的失败哨兵而非真实内容，打标记避免后续 continue 把它当真实回复重放
                    # This is a user-facing failure sentinel for the gateway,
                    # not real assistant content. Persisting it makes later
                    # "continue" turns replay assistant("(empty)") as if it
                    # were a meaningful model response, which can keep long
                    # tool-heavy sessions stuck in empty-response loops.
                    assistant_msg["_empty_terminal_sentinel"] = True
                    messages.append(assistant_msg)

                    # 有推理但无可见文本：记录推理预览
                    if reasoning_text:
                        reasoning_preview = reasoning_text[:500] + "..." if len(reasoning_text) > 500 else reasoning_text
                        logger.warning(
                            "Reasoning-only response (no visible content) "
                            "after exhausting retries and fallback. "
                            "Reasoning: %s", reasoning_preview,
                        )
                        agent._emit_status(
                            "⚠️ Model produced reasoning but no visible "
                            "response after all retries. Returning empty."
                        )
                    # 既无内容也无推理：记录并提示无回退可用
                    else:
                        logger.warning(
                            "Empty response (no content or reasoning) "
                            "after %d retries. No fallback available. "
                            "model=%s provider=%s",
                            agent._empty_content_retries, agent.model,
                            agent.provider,
                        )
                        agent._emit_status(
                            "❌ Model returned no content after all retries"
                            + (" and fallback attempts." if agent._fallback_chain else
                               ". No fallback providers configured.")
                        )

                    final_response = "(empty)"
                    break

                # 收到有效内容：复位空响应/prefill 计数
                # Reset retry counter/signature on successful content
                agent._empty_content_retries = 0
                agent._thinking_prefill_retries = 0
                # 成功内容到达：清掉本轮早先失败尝试缓冲的重试状态
                # Successful content reached — drop any buffered retry
                # status from earlier failed attempts in this turn.
                agent._clear_status_buffer()

                # ── Codex 中间确认（“好的我来做”类）检测：促其真正执行而非提前收尾，最多 2 次 ──
                if (
                    agent.api_mode == "codex_responses"
                    and agent.valid_tool_names
                    and codex_ack_continuations < 2
                    and agent._looks_like_codex_intermediate_ack(
                        user_message=user_message,
                        assistant_content=final_response,
                        messages=messages,
                    )
                ):
                    codex_ack_continuations += 1
                    # 追加 interim 消息并注入“立即继续执行”的系统提示
                    interim_msg = agent._build_assistant_message(assistant_message, "incomplete")
                    messages.append(interim_msg)
                    agent._emit_interim_assistant_message(interim_msg)

                    continue_msg = {
                        "role": "user",
                        "content": (
                            "[System: Continue now. Execute the required tool calls and only "
                            "send your final answer after completing the task.]"
                        ),
                    }
                    messages.append(continue_msg)
                    agent._session_messages = messages
                    continue

                # 非中间确认：复位 codex 确认续写计数
                codex_ack_continuations = 0

                # 之前有文本续写片段：把它们拼到最终响应前面并复位续写状态
                if truncated_response_parts:
                    final_response = "".join(truncated_response_parts) + final_response
                    truncated_response_parts = []
                    length_continue_retries = 0

                # 剥离 think 块得到干净的最终响应文本
                final_response = agent._strip_think_blocks(final_response).strip()

                # 构建最终 assistant 消息
                final_msg = agent._build_assistant_message(assistant_message, finish_reason)

                # 追加前弹出仅用于下轮重试的内部脚手架（prefill / 空响应合成 / 终态哨兵），不让其进入持久记录
                # Pop thinking-only prefill and empty-response retry
                # scaffolding before appending the final response.  These
                # internal turns are only for the next API retry and should
                # not become durable transcript context.
                while (
                    messages
                    and isinstance(messages[-1], dict)
                    and (
                        messages[-1].get("_thinking_prefill")
                        or messages[-1].get("_empty_recovery_synthetic")
                        or messages[-1].get("_empty_terminal_sentinel")
                    )
                ):
                    messages.pop()

                # 追加最终响应消息并退出主循环
                messages.append(final_msg)

                _turn_exit_reason = f"text_response(finish_reason={finish_reason})"
                if not agent.quiet_mode:
                    agent._safe_print(f"🎉 Conversation completed after {api_call_count} OpenAI-compatible API call(s)")
                break

        # ── 外层异常处理：响应处理阶段出错时填补缺失的 tool 结果并恢复 ──
        except Exception as e:
            error_msg = f"Error during OpenAI-compatible API call #{api_call_count}: {str(e)}"
            try:
                print(f"❌ {error_msg}")
            except (OSError, ValueError):
                logger.error(error_msg)

            # Emit the full traceback at ERROR level so it lands in both
            # agent.log AND errors.log.  Previously this was logged at DEBUG,
            # which meant intermittent outer-loop failures were unreproducible
            # — users would see a one-line summary on screen with no way to
            # recover the call site.  logger.exception() includes the
            # traceback automatically and emits at ERROR.
            logger.exception("Outer loop error in API call #%d", api_call_count)
            
            # 若已追加过带 tool_calls 的 assistant 消息，API 要求每个 tool_call_id 都有 tool 结果
            # 这里为尚未应答的 tool_call 补上错误结果，保持消息序列合法
            # If an assistant message with tool_calls was already appended,
            # the API expects a role="tool" result for every tool_call_id.
            # Fill in error results for any that weren't answered yet.
            for idx in range(len(messages) - 1, -1, -1):
                msg = messages[idx]
                # 非 dict：直接停止
                if not isinstance(msg, dict):
                    break
                # tool 消息跳过，继续往前找 assistant
                if msg.get("role") == "tool":
                    continue
                # 找到带工具调用的 assistant：补齐未应答的工具结果
                if msg.get("role") == "assistant" and msg.get("tool_calls"):
                    # 收集其后已应答的 tool_call_id
                    answered_ids = {
                        m["tool_call_id"]
                        for m in messages[idx + 1:]
                        if isinstance(m, dict) and m.get("role") == "tool"
                    }
                    for tc in msg["tool_calls"]:
                        if not tc or not isinstance(tc, dict): continue
                        # 未应答的 tool_call：追加一条错误 tool 结果
                        if tc["id"] not in answered_ids:
                            err_msg = {
                                "role": "tool",
                                "name": _ra().AIAgent._get_tool_call_name_static(tc),
                                "tool_call_id": tc["id"],
                                "content": f"Error executing tool: {error_msg}",
                            }
                            messages.append(err_msg)
                break
            
            # Non-tool errors don't need a synthetic message injected.
            # The error is already printed to the user (line above), and
            # the retry loop continues.  Injecting a fake user/assistant
            # message pollutes history, burns tokens, and risks violating
            # role-alternation invariants.

            # 接近迭代上限时跳出，避免无限循环
            # If we're near the limit, break to avoid infinite loops
            if api_call_count >= agent.max_iterations - 1:
                _turn_exit_reason = f"error_near_max_iterations({error_msg[:80]})"
                final_response = f"I apologize, but I encountered repeated errors: {error_msg}"
                # 以 assistant 角色追加，保持会话恢复时历史合法（避免连续 user 消息）
                # Append as assistant so the history stays valid for
                # session resume (avoids consecutive user messages).
                messages.append({"role": "assistant", "content": final_response})
                break

    # ── 主循环结束：把收尾（持久化/清理/组装结果 dict）委托给 finalize_turn ──
    # Post-loop turn finalization extracted to agent/turn_finalizer.finalize_turn
    # (god-file decomposition Phase 1 step 4). Behavior-neutral: the assembled
    # result dict is returned exactly as before.
    from agent.turn_finalizer import finalize_turn
    return finalize_turn(
        agent,
        final_response=final_response,
        api_call_count=api_call_count,
        interrupted=interrupted,
        failed=failed,
        messages=messages,
        conversation_history=conversation_history,
        effective_task_id=effective_task_id,
        turn_id=turn_id,
        user_message=user_message,
        original_user_message=original_user_message,
        _should_review_memory=_should_review_memory,
        _turn_exit_reason=_turn_exit_reason,
    )



__all__ = ["run_conversation"]
