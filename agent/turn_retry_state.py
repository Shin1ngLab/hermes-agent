"""Per-attempt recovery bookkeeping for the conversation turn loop.

The inner retry loop in ``run_conversation`` (``while retry_count <
max_retries``) makes several distinct recovery attempts on a single model API
call: a credential-pool 429 retry, a per-provider OAuth refresh (codex,
anthropic, nous, copilot), a long-context compression restart, a length-
continuation restart, and a handful of format-recovery branches (thinking-
signature stripping, multimodal-tool-content stripping, llama.cpp grammar
fallback, image shrink, invalid-encrypted-content, 1M-beta header).

Each of those branches is guarded by a one-shot boolean so it fires at most
once per attempt. They used to be ~16 bare ``*_attempted`` / ``has_retried_*``
/ ``restart_with_*`` locals declared inline before the loop and threaded
through its 2,400-line body. ``TurnRetryState`` collapses them into one object
the loop mutates in place (``state.codex_auth_retry_attempted = True``), giving
the recovery bookkeeping a single named, testable home.

Loop-control variables (``retry_count``, ``max_retries``,
``max_compression_attempts``) intentionally stay as plain locals — they are the
``while`` mechanics, not recovery bookkeeping, and putting them on the object
would add indirection without clarifying anything.

This module is dependency-free so it can be unit-tested in isolation and
imported by the turn loop without an import cycle.
"""

from __future__ import annotations

# 引入 dataclass 装饰器（自动生成 __init__ 等）与 fields（运行时遍历所有字段，供 __iter__ 调试用）
from dataclasses import dataclass, fields


# 用 @dataclass 把这些一次性恢复守卫聚合成一个对象，主循环原地修改其布尔字段
@dataclass
# 单次 API 调用尝试的"一次性恢复守卫 + 重启信号"簿记类
class TurnRetryState:
    """One-shot recovery guards + restart signals for a single API-call attempt.

    A fresh instance is created for each iteration of the outer turn loop
    (once per ``api_call_count``). Each guard fires its recovery branch at most
    once; the ``restart_with_*`` signals are read by the loop after the attempt
    to decide whether to rebuild the request and retry.
    """

    # ── Per-provider OAuth / credential refresh guards ───────────────────
    # 守卫：Codex(OpenAI) 的 OAuth 凭证刷新重试是否已尝试过——只允许刷新并重试一次
    codex_auth_retry_attempted: bool = False
    # 守卫：Anthropic 的 OAuth 凭证刷新重试是否已尝试过——只允许刷新并重试一次
    anthropic_auth_retry_attempted: bool = False
    # 守卫：Nous 的 OAuth 凭证刷新重试是否已尝试过——只允许刷新并重试一次
    nous_auth_retry_attempted: bool = False
    # 守卫：Nous 付费权益（paid entitlement）刷新是否已尝试过——只允许刷新一次
    nous_paid_entitlement_refresh_attempted: bool = False
    # 守卫：Copilot 的 OAuth 凭证刷新重试是否已尝试过——只允许刷新并重试一次
    copilot_auth_retry_attempted: bool = False

    # ── Format / payload recovery guards ─────────────────────────────────
    # 守卫：thinking 签名（thinking signature）剥离后重试是否已尝试过——只剥离重试一次
    thinking_sig_retry_attempted: bool = False
    # 守卫：无效加密内容（invalid encrypted content）恢复重试是否已尝试过——只恢复一次
    invalid_encrypted_content_retry_attempted: bool = False
    # 守卫：图片缩小（image shrink）后重试是否已尝试过——超限图片只缩小重试一次
    image_shrink_retry_attempted: bool = False
    # 守卫：多模态工具内容（multimodal tool content）剥离后重试是否已尝试过——只剥离一次
    multimodal_tool_content_retry_attempted: bool = False
    # 守卫：1M-beta（百万上下文 beta 头）相关恢复重试是否已尝试过——只切换重试一次
    oauth_1m_beta_retry_attempted: bool = False
    # 守卫：llama.cpp grammar 回退重试是否已尝试过——只回退 grammar 重试一次
    llama_cpp_grammar_retry_attempted: bool = False

    # ── Transport / rate-limit recovery ──────────────────────────────────
    # 守卫：主传输通道恢复（primary recovery，传输层错误恢复）是否已尝试过——只恢复一次
    primary_recovery_attempted: bool = False
    # 守卫：429 限流重试（凭证池切换/退避后重试）是否已发生过——只重试一次
    has_retried_429: bool = False

    # ── Auth-failure provider failover ───────────────────────────────────
    # Set once we've escalated a persistent 401/403 (after the per-provider
    # credential-refresh attempt above failed) to the fallback chain, so we
    # don't loop on the same auth failover within one attempt.
    # 守卫：持久 401/403 认证失败升级到备用 provider 链（auth failover）是否已尝试过——只切换一次，避免本次尝试内循环
    auth_failover_attempted: bool = False

    # ── Restart signals (read by the outer loop after the attempt) ───────
    # 重启信号：置 True 表示本次尝试后需用"压缩后的消息"重建请求重启（长上下文压缩触发）
    restart_with_compressed_messages: bool = False
    # 重启信号：置 True 表示本次尝试后需用"length 续写"重建请求重启（响应因长度被截断，需续写）
    restart_with_length_continuation: bool = False

    # 让实例可迭代：方便调试/测试时逐个查看字段名与当前值
    def __iter__(self):
        # Convenience for debugging / tests: iterate (name, value) pairs.
        # 遍历该 dataclass 的所有字段定义
        for f in fields(self):
            # 逐个产出（字段名, 字段当前值）二元组
            yield f.name, getattr(self, f.name)
