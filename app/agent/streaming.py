"""答案流式增量上下文：把 compose 的模型正文增量交给上层传输层。

compose 节点只关心业务结果（完整 ``answer``），不应该知道 SSE、WebSocket
或测试回调等传输细节。本模块通过 ``ContextVar`` 在当前执行线程内放置一个
``AnswerStream``：

- ``/chat`` 后台线程在消费 ``graph.stream`` 之前进入
  ``capture_answer_stream(on_event)``，把 ``reset`` / ``delta`` 事件转成 SSE；
- compose 检测到存在 ``AnswerStream`` 时调用 ``stream_llm()`` 逐块推送
  模型正文；不存在时继续走原先的 ``invoke_llm()``，demo、评测与普通单测
  不受影响；
- 流式展示属于旁路能力：事件回调抛出的异常只记录 warning 并被忽略，不能
  中止模型调用、答案拼装或后续校验。

事件语义
--------
- ``reset``：一次新的答案正文生成开始（包括 verify 失败后的重试），上层
  应清空之前展示的草稿；
- ``delta``：模型返回的一段非空正文增量（未校验草稿），只包含 LLM 正文，
  不包含口径说明、提示、参考引用与免责声明；最终答案仍以完整的
  ``answer`` 事件为准。
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# 答案流事件类型常量：reset 表示新一轮正文生成开始，delta 表示正文增量。
STREAM_EVENT_RESET = "reset"
STREAM_EVENT_DELTA = "delta"

__all__ = [
    "STREAM_EVENT_DELTA",
    "STREAM_EVENT_RESET",
    "AnswerStream",
    "AnswerStreamEvent",
    "capture_answer_stream",
    "get_current_answer_stream",
]


@dataclass(frozen=True)
class AnswerStreamEvent:
    """一条答案流事件。

    属性
    ----
    kind:
        事件类型：``reset`` 或 ``delta``。
    text:
        仅 ``delta`` 事件使用的正文增量文本；``reset`` 事件为空字符串。
    """

    kind: str
    text: str = ""


class AnswerStream:
    """当前请求的答案流事件分发器。

    参数
    ----
    on_event:
        事件回调，接收 :class:`AnswerStreamEvent`；由传输层（如 ``/chat``
        后台线程）注入，用于把事件转换成 SSE 或测试断言。

    说明
    ----
    - ``reset()`` 与 ``emit()`` 都不抛出回调异常：展示失败不能影响答案
      生成，异常只会记录 warning；
    - 本类不保存正文状态，拼接由调用方/前端负责，避免与 compose 的
      最终答案状态重复维护。
    """

    def __init__(
        self,
        on_event: Callable[[AnswerStreamEvent], None],
    ) -> None:
        """保存事件回调；回调必须是可调用对象。"""
        if not callable(on_event):
            raise ValueError("on_event 必须是可调用对象")
        self._on_event = on_event

    def _dispatch(self, event: AnswerStreamEvent) -> None:
        """安全分发事件：回调异常只记 warning，不向外抛出。"""
        # 流式展示是旁路能力，任何回调异常都不能中断主回答生成与校验。
        try:
            self._on_event(event)
        except Exception as exc:  # noqa: BLE001 - 流式展示是旁路能力
            logger.warning(
                "答案流事件回调失败（已忽略，kind=%s）：%s",
                event.kind,
                type(exc).__name__,
            )

    def reset(self) -> None:
        """通知上层开始新一轮正文生成，清空旧草稿。"""
        self._dispatch(AnswerStreamEvent(kind=STREAM_EVENT_RESET))

    def emit(self, text: str) -> None:
        """发送一段正文增量；空字符串与非字符串输入直接忽略。"""
        # 过滤空增量，避免向 SSE 发送无意义的 delta 事件。
        if not isinstance(text, str) or not text:
            return
        self._dispatch(
            AnswerStreamEvent(kind=STREAM_EVENT_DELTA, text=text)
        )


# 当前执行上下文的答案流；由 capture_answer_stream 设置与恢复。
_current_answer_stream: ContextVar[AnswerStream | None] = ContextVar(
    "researchlens_answer_stream",
    default=None,
)


def get_current_answer_stream() -> AnswerStream | None:
    """返回当前上下文的 ``AnswerStream``；未开启流式时返回 None。

    返回
    ----
    AnswerStream | None
        当前线程/协程上下文的答案流对象；compose 据此决定走
        ``stream_llm`` 还是 ``invoke_llm``。
    """
    return _current_answer_stream.get()


@contextmanager
def capture_answer_stream(
    on_event: Callable[[AnswerStreamEvent], None],
) -> Iterator[AnswerStream]:
    """进入答案流捕获上下文，退出时恢复上一个上下文。

    参数
    ----
    on_event:
        事件回调；上层通常把 ``reset`` / ``delta`` 转成 SSE 事件。

    生成
    ----
    AnswerStream
        当前上下文的答案流对象，供 compose 调用 ``reset()`` / ``emit()``。

    说明
    ----
    - 使用 ``ContextVar`` token 精确恢复，支持嵌套上下文与多线程隔离
      （``/chat`` 每个后台线程独立捕获）；
    - 退出上下文（正常、异常或流提前关闭）后不再向回调发送事件；
    - 回调本身抛出的异常在 ``AnswerStream`` 内部吞掉，不会破坏上下文
      恢复。
    """
    stream = AnswerStream(on_event)
    # 使用 token 恢复上下文，支持嵌套捕获和多后台线程隔离。
    token = _current_answer_stream.set(stream)
    try:
        yield stream
    finally:
        _current_answer_stream.reset(token)
