"""Deterministic offline MockProvider with realistic model quality profiles."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from typing import Any

from arbiter_eval.config import ProviderConfig
from arbiter_eval.providers.base import Provider, ProviderResponse

_MODEL_PROFILES: dict[str, dict[str, float]] = {
    "mock-pro": {
        "base_latency_ms": 210.0,
        "jitter_ms": 110.0,
        "input_cost_per_1k": 0.003,
        "output_cost_per_1k": 0.015,
        "sleep_s": 0.012,
    },
    "mock-fast": {
        "base_latency_ms": 85.0,
        "jitter_ms": 55.0,
        "input_cost_per_1k": 0.0004,
        "output_cost_per_1k": 0.0012,
        "sleep_s": 0.006,
    },
    "mock-regressed": {
        "base_latency_ms": 520.0,
        "jitter_ms": 310.0,
        "input_cost_per_1k": 0.002,
        "output_cost_per_1k": 0.008,
        "sleep_s": 0.015,
    },
}


def _stable_unit_float(seed_text: str) -> float:
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big")
    return val / 0xFFFFFFFF


def _estimate_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.35))


def _score_candidate_text(text: str, prompt: str) -> tuple[float, list[str]]:
    """Heuristically evaluate a candidate response for deterministic offline judging."""
    notes: list[str] = []
    score = 0.55

    stripped = text.strip()
    if len(stripped) >= 240:
        score += 0.18
        notes.append("comprehensive response depth")
    elif len(stripped) >= 110:
        score += 0.10
        notes.append("solid response length")
    elif len(stripped) < 45:
        score -= 0.24
        notes.append("overly terse or incomplete")

    lower = stripped.lower()
    helpful_markers = [
        "refund",
        "order",
        "escalat",
        "sorry",
        "apolog",
        "verify",
        "steps",
        "return",
        "assist",
        "help",
        "def ",
        "return ",
        "complexity",
        "security",
        "```",
    ]
    hits = sum(1 for m in helpful_markers if m in lower)
    if hits >= 3:
        score += 0.16
        notes.append("covers domain actionables")
    elif hits == 0:
        score -= 0.12
        notes.append("lacks concrete domain guidance")

    degraded_markers = [
        "cannot help",
        "not my problem",
        "figuring it out",
        "malformed",
        "i guess",
        "whatever",
        "error:",
        "dunno",
    ]
    if any(m in lower for m in degraded_markers):
        score -= 0.32
        notes.append("contains unhelpful or degraded phrasing")

    if "json" in prompt.lower():
        candidate_json = stripped
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped)
        if fence_match:
            candidate_json = fence_match.group(1).strip()
        try:
            json.loads(candidate_json)
            score += 0.18
            notes.append("valid structured JSON")
        except json.JSONDecodeError:
            score -= 0.35
            notes.append("invalid JSON syntax")

    if "\n" in stripped or "- " in stripped or "1." in stripped:
        score += 0.05
        notes.append("well-structured formatting")

    return max(0.05, min(0.99, score)), notes


class MockProvider(Provider):
    """Deterministic offline provider supporting mock-pro, mock-fast, and mock-regressed."""

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self.profile = _MODEL_PROFILES.get(config.model, _MODEL_PROFILES["mock-pro"])

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> ProviderResponse:
        await asyncio.sleep(self.profile["sleep_s"])

        model = self.config.model
        unit = _stable_unit_float(f"{model}:{self.config.seed}:{prompt}")
        latency_ms = round(
            self.profile["base_latency_ms"] + unit * self.profile["jitter_ms"],
            2,
        )

        if "[ARBITER_RUBRIC_JUDGE]" in prompt:
            text = self._render_rubric_judge(prompt)
        elif "[ARBITER_PAIRWISE_JUDGE]" in prompt:
            text = self._render_pairwise_judge(prompt)
        else:
            text = self._render_completion(prompt, system_prompt, model, unit)

        prompt_tokens = _estimate_tokens((system_prompt or "") + " " + prompt)
        completion_tokens = _estimate_tokens(text)
        cost_usd = round(
            (prompt_tokens / 1000.0) * self.profile["input_cost_per_1k"]
            + (completion_tokens / 1000.0) * self.profile["output_cost_per_1k"],
            6,
        )

        return ProviderResponse(
            text=text,
            model=model,
            provider_type="mock",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            raw={"mock_profile": model, "seed": self.config.seed},
        )

    def _render_rubric_judge(self, judge_prompt: str) -> str:
        """Produce deterministic structured JSON rubric evaluation."""
        orig_prompt_match = re.search(
            r"<ORIGINAL_PROMPT>\s*([\s\S]*?)\s*</ORIGINAL_PROMPT>",
            judge_prompt,
        )
        cand_match = re.search(
            r"<CANDIDATE_RESPONSE>\s*([\s\S]*?)\s*</CANDIDATE_RESPONSE>",
            judge_prompt,
        )
        criteria_match = re.search(
            r"<CRITERIA_JSON>\s*([\s\S]*?)\s*</CRITERIA_JSON>",
            judge_prompt,
        )
        orig_prompt = orig_prompt_match.group(1) if orig_prompt_match else ""
        candidate = cand_match.group(1) if cand_match else ""
        criteria = json.loads(criteria_match.group(1)) if criteria_match else []

        base_quality, notes = _score_candidate_text(candidate, orig_prompt)
        criteria_out: dict[str, dict[str, Any]] = {}

        for item in criteria:
            name = item["name"]
            low, high = item.get("scale", [1, 5])
            offset = (_stable_unit_float(f"{name}:{candidate[:60]}") - 0.5) * 0.14
            norm = max(0.0, min(1.0, base_quality + offset))
            raw_score = round(low + norm * (high - low))
            raw_score = max(low, min(high, raw_score))
            reason_bits = ", ".join(notes) if notes else "meets expected criterion baseline"
            criteria_out[name] = {
                "score": raw_score,
                "rationale": f"Criterion '{name}' scored {raw_score}/{high}: {reason_bits}.",
            }

        summary = (
            "Strong response with clear structure and accurate coverage."
            if base_quality >= 0.72
            else "Response fell short on completeness, formatting, or policy adherence."
        )
        return json.dumps({"criteria": criteria_out, "summary": summary}, indent=2)

    def _render_pairwise_judge(self, judge_prompt: str) -> str:
        """Produce deterministic structured JSON pairwise judgment."""
        orig_match = re.search(
            r"<PROMPT>\s*([\s\S]*?)\s*</PROMPT>",
            judge_prompt,
        )
        a_match = re.search(r"<RESPONSE_A>\s*([\s\S]*?)\s*</RESPONSE_A>", judge_prompt)
        b_match = re.search(r"<RESPONSE_B>\s*([\s\S]*?)\s*</RESPONSE_B>", judge_prompt)

        orig_prompt = orig_match.group(1) if orig_match else ""
        resp_a = a_match.group(1) if a_match else ""
        resp_b = b_match.group(1) if b_match else ""

        score_a, notes_a = _score_candidate_text(resp_a, orig_prompt)
        score_b, notes_b = _score_candidate_text(resp_b, orig_prompt)

        diff = score_a - score_b
        if abs(diff) < 0.06:
            winner = "TIE"
            rationale = (
                f"Both responses are closely matched ({score_a:.2f} vs {score_b:.2f}): "
                "comparable clarity and coverage."
            )
        elif diff > 0:
            winner = "A"
            rationale = (
                f"Response A outperforms B ({score_a:.2f} vs {score_b:.2f}) due to "
                f"{', '.join(notes_a[:2]) or 'stronger depth and accuracy'}."
            )
        else:
            winner = "B"
            rationale = (
                f"Response B outperforms A ({score_b:.2f} vs {score_a:.2f}) due to "
                f"{', '.join(notes_b[:2]) or 'stronger depth and accuracy'}."
            )

        return json.dumps(
            {
                "winner": winner,
                "score_a": round(score_a * 5.0, 2),
                "score_b": round(score_b * 5.0, 2),
                "rationale": rationale,
            }
        )

    def _render_completion(
        self,
        prompt: str,
        system_prompt: str | None,
        model: str,
        unit: float,
    ) -> str:
        lower = prompt.lower()

        if model == "mock-regressed":
            return self._render_regressed(lower, unit)

        is_pro = model != "mock-fast"

        # 1. Structured JSON classification / triage prompts
        if "json" in lower:
            return self._render_json_completion(lower, is_pro)

        # 2. Coding / algorithm / SQL / API prompts
        if any(k in lower for k in ("python", "function", "sql", "rate limit", "lru", "binary")):
            return self._render_coding_completion(lower, is_pro)

        # 3. Customer support / policy / billing / escalation prompts
        return self._render_support_completion(lower, is_pro)

    def _render_json_completion(self, lower: str, is_pro: bool) -> str:
        if "refund" in lower or "charge" in lower or "billing" in lower:
            payload = {
                "intent": "billing_refund",
                "priority": "high",
                "sentiment": "frustrated",
                "refund_eligible": True,
                "next_steps": [
                    "Verify duplicate transaction ID in billing ledger",
                    "Issue automatic refund within 3-5 business days",
                    "Send confirmation email with receipt reference",
                ],
                "confidence": 0.96 if is_pro else 0.89,
            }
        elif "outage" in lower or "500" in lower or "down" in lower or "urgent" in lower:
            payload = {
                "intent": "service_incident",
                "priority": "critical",
                "sentiment": "urgent",
                "escalate": True,
                "next_steps": [
                    "Page on-call SRE immediately",
                    "Check status dashboard and recent deployments",
                ],
                "confidence": 0.95 if is_pro else 0.88,
            }
        else:
            payload = {
                "intent": "general_inquiry",
                "priority": "medium",
                "sentiment": "neutral",
                "refund_eligible": False,
                "next_steps": [
                    "Provide documentation link",
                    "Offer live specialist follow-up",
                ],
                "confidence": 0.92 if is_pro else 0.84,
            }
        return json.dumps(payload, indent=2)

    def _render_coding_completion(self, lower: str, is_pro: bool) -> str:
        if "rate limit" in lower or "token bucket" in lower:
            code = (
                "```python\n"
                "import time\n\n"
                "class TokenBucket:\n"
                "    def __init__(self, capacity: int, refill_per_sec: float) -> None:\n"
                "        self.capacity = float(capacity)\n"
                "        self.tokens = float(capacity)\n"
                "        self.refill_per_sec = refill_per_sec\n"
                "        self.updated_at = time.monotonic()\n\n"
                "    def allow(self, cost: float = 1.0) -> bool:\n"
                "        now = time.monotonic()\n"
                "        elapsed = max(0.0, now - self.updated_at)\n"
                "        refill = elapsed * self.refill_per_sec\n"
                "        self.tokens = min(self.capacity, self.tokens + refill)\n"
                "        self.updated_at = now\n"
                "        if self.tokens >= cost:\n"
                "            self.tokens -= cost\n"
                "            return True\n"
                "        return False\n"
                "```\n"
            )
            if is_pro:
                return (
                    "Here is an O(1) time-complexity `TokenBucket` implementation using "
                    "`time.monotonic()` to avoid wall-clock drift:\n\n"
                    f"{code}\n"
                    "- **Thread safety**: Wrap `allow()` in a `threading.Lock` "
                    "for multi-thread use.\n"
                    "- **Edge cases**: Rejects negative elapsed time and caps tokens at `capacity`."
                )
            return f"Use a token bucket with `time.monotonic()`:\n\n{code}"

        if "lru" in lower or "cache" in lower:
            code = (
                "```python\n"
                "from collections import OrderedDict\n\n"
                "class LRUCache:\n"
                "    def __init__(self, capacity: int) -> None:\n"
                "        if capacity <= 0:\n"
                "            raise ValueError('capacity must be positive')\n"
                "        self.capacity = capacity\n"
                "        self._data: OrderedDict[str, object] = OrderedDict()\n\n"
                "    def get(self, key: str) -> object | None:\n"
                "        if key not in self._data:\n"
                "            return None\n"
                "        self._data.move_to_end(key)\n"
                "        return self._data[key]\n\n"
                "    def put(self, key: str, value: object) -> None:\n"
                "        if key in self._data:\n"
                "            self._data.move_to_end(key)\n"
                "        self._data[key] = value\n"
                "        if len(self._data) > self.capacity:\n"
                "            self._data.popitem(last=False)\n"
                "```\n"
            )
            if is_pro:
                return (
                    "An O(1) `LRUCache` backed by `OrderedDict` with capacity validation:\n\n"
                    f"{code}\n"
                    "Both `get` and `put` run in O(1) average time and O(capacity) space."
                )
            return f"Here is a concise `LRUCache`:\n\n{code}"

        if "sql" in lower:
            sql = (
                "```sql\n"
                "SELECT customer_id, SUM(amount_cents) AS total_spend_cents\n"
                "FROM orders\n"
                "WHERE status = 'completed' AND created_at >= CURRENT_DATE - INTERVAL '30 days'\n"
                "GROUP BY customer_id\n"
                "ORDER BY total_spend_cents DESC\n"
                "LIMIT 10;\n"
                "```\n"
            )
            if is_pro:
                return (
                    "Use parameterized filtering and index `(status, created_at, customer_id)`:\n\n"
                    f"{sql}\n"
                    "Avoids `SELECT *` and keeps aggregation index-friendly."
                )
            return sql

        if is_pro:
            return (
                "Here is a clean, type-annotated Python implementation with explicit error "
                "handling and O(n) complexity:\n\n"
                "```python\n"
                "def solve(items: list[int]) -> list[int]:\n"
                "    if not items:\n"
                "        return []\n"
                "    seen: set[int] = set()\n"
                "    result: list[int] = []\n"
                "    for item in items:\n"
                "        if item not in seen:\n"
                "            seen.add(item)\n"
                "            result.append(item)\n"
                "    return result\n"
                "```\n\n"
                "- Preserves insertion order while deduplicating in O(n) time.\n"
                "- Handles empty inputs safely without mutating the caller's list."
            )
        return (
            "```python\n"
            "def solve(items: list[int]) -> list[int]:\n"
            "    return list(dict.fromkeys(items))\n"
            "```"
        )

    def _render_support_completion(self, lower: str, is_pro: bool) -> str:
        if "refund" in lower or "duplicate" in lower or "charged twice" in lower:
            if is_pro:
                return (
                    "I sincerely apologize for the duplicate charge on your account. "
                    "I completely understand how frustrating that is, and I am ready to help.\n\n"
                    "Next steps to resolve this immediately:\n"
                    "1. Please verify your order ID and the last 4 digits of the card charged.\n"
                    "2. I will initiate a full refund for the duplicate transaction right away.\n"
                    "3. Refunds typically settle back to your statement within 3-5 business days, "
                    "and you will receive an email receipt once processed."
                )
            return (
                "I'm sorry about the duplicate charge. Please share your order ID so we can "
                "verify the billing record and process a refund within 3-5 business days."
            )

        if "password" in lower or "locked" in lower or "2fa" in lower or "login" in lower:
            if is_pro:
                return (
                    "I understand how urgent losing account access can be, and I can help you "
                    "recover your login safely.\n\n"
                    "Please follow these security steps:\n"
                    "1. Use the **Forgot Password** link on the sign-in page to request a reset.\n"
                    "2. If 2FA is unavailable, prepare a backup recovery code or verify your "
                    "identity with support.\n"
                    "3. Never share your password or one-time codes in chat."
                )
            return (
                "To regain access, click Forgot Password or use a 2FA recovery code. "
                "Contact support with your account email if your account remains locked."
            )

        if "cancel" in lower or "subscription" in lower:
            if is_pro:
                return (
                    "I'd be happy to help you manage or cancel your subscription "
                    "with zero hassle.\n\n"
                    "Here is how cancellation works:\n"
                    "1. Open **Billing & Plans** in your workspace settings and select Cancel.\n"
                    "2. Your access remains active through the end of the current billing cycle.\n"
                    "3. Need a pause or downgrade instead? I can review annual/monthly options."
                )
            return (
                "You can cancel anytime under Billing & Plans; access continues until the end "
                "of your current billing period."
            )

        if "ship" in lower or "damaged" in lower or "broken" in lower or "return" in lower:
            if is_pro:
                return (
                    "I'm truly sorry your item arrived damaged—let's fix that right away.\n\n"
                    "1. Reply with your order number and a quick photo of the damaged item.\n"
                    "2. We will ship a free replacement or issue a full refund immediately.\n"
                    "3. A prepaid return label will be sent to your email if pickup is needed."
                )
            return (
                "Sorry your item arrived damaged. Share your order number and we will send "
                "a replacement or issue a full refund with a prepaid return label."
            )

        if is_pro:
            return (
                "Thank you for reaching out! Here is a clear summary and "
                "recommended next steps:\n\n"
                "- **Verify details**: Confirm your account or order reference.\n"
                "- **Resolution**: Our team can escalate and resolve this within 1 business day.\n"
                "- **Follow-up**: Let me know if you need any additional assistance."
            )
        return "Thanks for contacting support. Please share your order ID so we can assist you."

    def _render_regressed(self, lower: str, unit: float) -> str:
        """Simulate a regressed model with occasional JSON errors and poor responses."""
        if "json" in lower:
            # Deterministic malformed JSON on ~65% of JSON prompts
            if unit < 0.7:
                return '{"intent": "unknown", "priority": "low", "refund_eligible": true'
            return '{"intent": "other", "confidence": 0.2}'

        if "refund" in lower or "damaged" in lower:
            return (
                "Sorry, we cannot help with that right now. Check the terms page and try "
                "figuring it out later."
            )

        if "python" in lower or "rate limit" in lower or "lru" in lower:
            return (
                "```python\n"
                "def todo():\n"
                "    pass  # error: incomplete implementation\n"
                "```"
            )

        return "Please wait and try again later. I guess support is busy."
