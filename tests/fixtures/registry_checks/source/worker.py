"""Synthetic source text for registry audit parity fixtures."""

import os

import anthropic
from legacy import send_old_event

client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
send_old_event(client)
