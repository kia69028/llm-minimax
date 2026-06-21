from llm import hookimpl
from llm.default_plugins.openai_models import Chat, AsyncChat, SharedOptions

from pydantic import Field

from typing import Optional


class MiniMaxOptions(SharedOptions):
    temperature: Optional[float] = Field(
        description=(
            "What sampling temperature to use, between 0.01 and 1. Higher values like "
            "0.8 will make the output more random, while lower values like 0.2 will "
            "make it more focused and deterministic."
        ),
        gt=0,
        le=1,
        default=None,
    )
    json_object: Optional[bool] = Field(
        description="Output a valid JSON object {...}. Prompt must mention JSON.",
        default=None,
    )


class _MiniMaxReasoningMixin:
    """Server-side thinking suppression for MiniMax-M3.

    MiniMax-M3 always reasons, and the OpenAI-compatible endpoint exposes no
    parameter to stop it. But ``reasoning_split=True`` (a MiniMax extension,
    passed via the openai SDK's ``extra_body``) moves the reasoning into a
    separate ``reasoning_details`` field so ``content`` comes back clean.

    Only M3 honours this cleanly (M2.7 ignores it; M2.5/M2 lose the answer),
    so it is opt-in per model via ``use_reasoning_split``. Other models keep
    their ``<think>`` content in the output unchanged.
    """

    def __init__(self, *args, use_reasoning_split=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_reasoning_split = use_reasoning_split

    def build_kwargs(self, prompt, stream):
        kwargs = super().build_kwargs(prompt, stream)
        if self.use_reasoning_split:
            # extra_body is merged into the request JSON by the openai SDK.
            kwargs["extra_body"] = {"reasoning_split": True}
        return kwargs


class MiniMaxChat(_MiniMaxReasoningMixin, Chat):
    needs_key = "minimax"
    key_env_var = "MINIMAX_API_KEY"

    class Options(MiniMaxOptions):
        pass

    def __str__(self) -> str:
        return "MiniMax Chat: {}".format(self.model_id)


class MiniMaxAsyncChat(_MiniMaxReasoningMixin, AsyncChat):
    needs_key = "minimax"
    key_env_var = "MINIMAX_API_KEY"

    class Options(MiniMaxOptions):
        pass

    def __str__(self) -> str:
        return "MiniMax Chat: {}".format(self.model_id)


# 国内站(中文站)的 OpenAI 兼容端点。注意是 .chat 不是 .com:
#   - https://api.minimax.chat/v1  国内站(本插件所用,key 形如 sk-cp-...)
#   - https://api.minimax.io/v1    国际站(key 不通用,需另申请)
MINIMAX_API_BASE = "https://api.minimax.chat/v1"


@hookimpl
def register_models(register):
    # MiniMax-M3 is the latest flagship model, set as the default.
    # use_reasoning_split asks the server to move <think> into a separate
    # reasoning_details field so content comes back clean (M3-only; see
    # _MiniMaxReasoningMixin).
    register(
        MiniMaxChat(
            "MiniMax-M3",
            model_name="MiniMax-M3",
            api_base=MINIMAX_API_BASE,
            vision=True,
            use_reasoning_split=True,
        ),
        MiniMaxAsyncChat(
            "MiniMax-M3",
            model_name="MiniMax-M3",
            api_base=MINIMAX_API_BASE,
            vision=True,
            use_reasoning_split=True,
        ),
        aliases=("minimax", "m3"),
    )
    register(
        MiniMaxChat(
            "MiniMax-M2.7",
            model_name="MiniMax-M2.7",
            api_base=MINIMAX_API_BASE,
        ),
        MiniMaxAsyncChat(
            "MiniMax-M2.7",
            model_name="MiniMax-M2.7",
            api_base=MINIMAX_API_BASE,
        ),
        aliases=("m2.7",),
    )
    register(
        MiniMaxChat(
            "MiniMax-M2.7-highspeed",
            model_name="MiniMax-M2.7-highspeed",
            api_base=MINIMAX_API_BASE,
        ),
        MiniMaxAsyncChat(
            "MiniMax-M2.7-highspeed",
            model_name="MiniMax-M2.7-highspeed",
            api_base=MINIMAX_API_BASE,
        ),
        aliases=("minimax-fast", "m2.7-highspeed"),
    )