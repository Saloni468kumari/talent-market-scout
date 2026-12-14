"""LLM access with retry + optional fallback model for structured output."""
from __future__ import annotations

from typing import Optional, Type, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel

from . import config

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """Raised when neither the primary nor the fallback model returns valid output."""


def get_llm():
    return init_chat_model(config.LLM_MODEL, temperature=0, max_retries=3, timeout=90)


def get_fallback_llm() -> Optional[object]:
    if not config.FALLBACK_MODEL:
        return None
    return init_chat_model(config.FALLBACK_MODEL, temperature=0, max_retries=3, timeout=90)


def structured_call(schema: Type[T], messages: list[BaseMessage], attempts: int = 2) -> T:
    """Call the model so that it returns `schema` (Pydantic), never free text.

    Tries the primary model `attempts` times (feeding the error back), then the
    fallback model if configured. Raises StructuredOutputError if all fail, so
    callers can degrade gracefully instead of crashing the run.
    """
    last_error: Optional[Exception] = None
    for getter in (get_llm, get_fallback_llm):
        model = getter()
        if model is None:
            continue
        msgs = list(messages)
        for _ in range(attempts):
            try:
                out = model.with_structured_output(schema).invoke(msgs)
                if out is None:
                    raise ValueError("model returned no structured output")
                if isinstance(out, dict):
                    out = schema.model_validate(out)
                return out
            except Exception as exc:  # validation, parsing, transient API errors
                last_error = exc
                msgs = list(messages) + [HumanMessage(
                    f"Your previous reply was invalid ({type(exc).__name__}). "
                    "Reply again, strictly following the required schema.")]
    raise StructuredOutputError(f"{schema.__name__}: {last_error}")
