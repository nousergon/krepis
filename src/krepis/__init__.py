"""krepis — general-purpose primitives for production data and LLM pipelines.

krepis (Greek κρηπίς, the foundation course a structure stands on) is a
small, typed library of building blocks for services running on AWS:
structured logging, SSM-backed secrets, Telegram/SNS/Web Push alert routing,
bounded-backoff HTTP retry, S3 conditional-PUT writer locks, the Anthropic
payload chokepoint, the provider-agnostic LLM adapter (``krepis.llm`` —
Anthropic / OpenAI / OpenRouter behind one call surface with runtime
SSM-flippable model specs), LLM cost telemetry and trading-calendar/date
helpers.
"""

from importlib import metadata as _metadata

try:
    __version__ = _metadata.version("krepis")
except _metadata.PackageNotFoundError:  # the source tree on the path, without an installed package
    __version__ = "0.0.0"
