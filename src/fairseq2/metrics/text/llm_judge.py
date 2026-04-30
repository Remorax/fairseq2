from __future__ import annotations

import fcntl
import json
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openai import OpenAI

_DEFAULT_API_KEY_PATH = "/fs/alvis0/viyer/.cache/.utter_openai_key"
_DEFAULT_USAGE_PATH   = "/fs/alvis0/viyer/.cache/.utter_openai_key_usage"
_DEFAULT_PRICING_PATH = "/fs/alvis0/viyer/spectrum/TR-RAG/openai_pricing.json"


@dataclass
class LlmJudgeConfig:
    """Configuration for an LLM judge.

    The prompt is caller-provided. It must be a `.format()` template accepting
    `question`, `reference`, and `model_response` keyword arguments.
    """
    prompt: str = ""
    model: str = "gpt-5.4-mini"
    api_key_path: str = _DEFAULT_API_KEY_PATH
    pricing_path: str = _DEFAULT_PRICING_PATH
    usage_path: str = _DEFAULT_USAGE_PATH
    reasoning_effort: str = "high"
    max_completion_tokens: int = 1024
    temperature: float = 1.0


def _load_api_key(path: str = _DEFAULT_API_KEY_PATH) -> str:
    with open(path) as f:
        return f.read().strip()


def _load_model_costs(model: str, pricing_path: str = _DEFAULT_PRICING_PATH) -> tuple[float, float]:
    with open(pricing_path) as f:
        pricing = json.load(f)
    entry = pricing.get(model)
    if entry is None:
        raise ValueError(f"Model '{model}' not found in {pricing_path}")
    return entry["input"] / 1_000_000, entry["output"] / 1_000_000


def _track_usage(
    input_tokens: int,
    output_tokens: int,
    model: str,
    *,
    pricing_path: str = _DEFAULT_PRICING_PATH,
    usage_path: str = _DEFAULT_USAGE_PATH,
) -> None:
    cost_input, cost_output = _load_model_costs(model, pricing_path)
    cost = input_tokens * cost_input + output_tokens * cost_output
    lock_path = usage_path + ".lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            total = 0.0
            if os.path.exists(usage_path):
                with open(usage_path) as f:
                    content = f.read().strip()
                if content:
                    total = float(content)
            total += cost
            with open(usage_path, "w") as f:
                f.write(f"{total:.6f}\n")
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


class LlmJudge:
    """LLM-based judge that scores a prediction against a reference.

    The OpenAI client is loaded lazily on first use (or can be passed in to `score`).
    """

    def __init__(self, config: LlmJudgeConfig | None = None) -> None:
        self.config = config or LlmJudgeConfig()
        self._client: OpenAI | None = None

    def _get_client(self) -> OpenAI:
        if self._client is None:
            from openai import OpenAI as _OpenAI
            self._client = _OpenAI(api_key=_load_api_key(self.config.api_key_path))
        return self._client

    def score(
        self,
        question: str,
        reference: str,
        prediction: str,
        client: OpenAI | None = None,
    ) -> tuple[float, str]:
        """Run the judge and return ``(score, reason)``.

        The judge is expected to return a JSON object with ``"score"`` and
        ``"reason"`` keys. A regex fallback handles malformed JSON.
        """
        if not self.config.prompt:
            raise ValueError(
                "LlmJudgeConfig.prompt is empty; the caller must provide a prompt template."
            )
        if client is None:
            client = self._get_client()

        prompt = self.config.prompt.format(
            question=question,
            reference=reference,
            model_response=prediction,
        )
        raw = ""
        try:
            response = client.chat.completions.create(
                model=self.config.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.config.temperature,
                max_completion_tokens=self.config.max_completion_tokens,
                reasoning_effort=self.config.reasoning_effort,
            )
            _track_usage(
                response.usage.prompt_tokens,
                response.usage.completion_tokens,
                self.config.model,
                pricing_path=self.config.pricing_path,
                usage_path=self.config.usage_path,
            )
            raw = response.choices[0].message.content
            parsed = json.loads(raw)
            reason = str(parsed.get("reason", ""))
            score = max(0.0, min(1.0, float(parsed["score"])))
            return score, reason
        except (json.JSONDecodeError, KeyError, ValueError):
            match = re.search(r'"score"\s*:\s*([\d.]+)', raw)
            reason_match = re.search(r'"reason"\s*:\s*"([^"]*)"', raw)
            score = max(0.0, min(1.0, float(match.group(1)))) if match else 0.0
            reason = reason_match.group(1) if reason_match else ""
            return score, reason
        except Exception as e:
            print(e)
            return 0.0, ""
