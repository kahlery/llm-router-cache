"""The model boundary: a small protocol, the Anthropic client and a scripted fake."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import anthropic

# The API reports safety refusals in stop_reason. This also catches the plain-text kind.
_SOFT_REFUSAL = re.compile(
    r"\s*(i['\N{RIGHT SINGLE QUOTATION MARK}]m sorry,? (but )?)?"
    r"i (can['\N{RIGHT SINGLE QUOTATION MARK}]t|cannot|am unable to|am not able to) "
    r"(help|assist|answer|provide|comply)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Completion:
    text: str
    stop_reason: str
    input_tokens: int
    output_tokens: int

    @property
    def problem(self) -> str | None:
        """Why this answer should not be trusted or cached, or None if it is complete."""
        if self.stop_reason == "refusal":
            return "refusal"
        if self.stop_reason == "max_tokens":
            return "truncated"
        if self.stop_reason not in ("end_turn", "stop_sequence"):
            return "incomplete"
        if not self.text.strip():
            return "empty"
        if _SOFT_REFUSAL.match(self.text):
            return "refusal"
        return None


class LLMError(Exception):
    """A model call failed. "Fatal" means another model would fail the same way."""

    def __init__(self, kind: str, *, fatal: bool = False) -> None:
        super().__init__(kind)
        self.kind = kind
        self.fatal = fatal


class ChatModel(Protocol):
    async def complete(
        self, *, model: str, system: str, query: str, max_tokens: int, effort: str
    ) -> Completion: ...


class AnthropicModel:
    """Official SDK. It retries transient errors itself, so there is no retry loop here."""

    def __init__(self, client: anthropic.AsyncAnthropic) -> None:
        self._client = client

    async def complete(
        self, *, model: str, system: str, query: str, max_tokens: int, effort: str
    ) -> Completion:
        try:
            message = await self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system or anthropic.omit,
                output_config={"effort": effort},
                messages=[{"role": "user", "content": query}],
            )
        except (
            anthropic.AuthenticationError,
            anthropic.PaymentRequiredError,
            anthropic.PermissionDeniedError,
            anthropic.CredentialsError,
            TypeError,  # what the SDK raises when it finds no credential at all
        ) as exc:
            raise LLMError("credentials", fatal=True) from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("rate_limit") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError("api_status") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("connection") from exc

        # A refusal can carry partial text; Completion.problem flags it before anyone uses it.
        return Completion(
            text="".join(block.text for block in message.content if block.type == "text"),
            stop_reason=message.stop_reason or "unknown",
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
        )


class ScriptedModel:
    """Fake model: script(model, query) returns a Completion or an exception to raise."""

    def __init__(self, script: Callable[[str, str], Completion | Exception] | None = None) -> None:
        self._script = script or self._echo
        self.calls: list[tuple[str, str]] = []

    @staticmethod
    def _echo(model: str, query: str) -> Completion:
        text = f"[fake answer from {model}] {query}"
        return Completion(text, "end_turn", len(query.split()), len(text.split()))

    async def complete(
        self, *, model: str, system: str, query: str, max_tokens: int, effort: str
    ) -> Completion:
        self.calls.append((model, query))
        result = self._script(model, query)
        if isinstance(result, Exception):
            raise result
        return result
