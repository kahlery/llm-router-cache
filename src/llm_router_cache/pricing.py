"""List prices in USD per million tokens. The only place prices live."""

from dataclasses import dataclass

PRICES_AS_OF = "2026-12-10"


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    # Some models charge a higher rate once the prompt passes a size limit.
    long_prompt_over: int | None = None
    long_input: float = 0.0
    long_output: float = 0.0


PRICES = {
    "claude-haiku-5-5": Price(
        0.10, 0.50, long_prompt_over=100_000, long_input=0.50, long_output=2.50
    ),
    "claude-opus-5-6": Price(4.00, 20.00),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    price = PRICES[model]
    is_long = price.long_prompt_over is not None and input_tokens > price.long_prompt_over
    rate_in, rate_out = (
        (price.long_input, price.long_output) if is_long else (price.input, price.output)
    )
    return (input_tokens * rate_in + output_tokens * rate_out) / 1_000_000
