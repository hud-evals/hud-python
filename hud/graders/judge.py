from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from typing import Any

from openai import APIStatusError, AsyncOpenAI

from hud.telemetry.context import get_trace_headers
from hud.types.grade import SubScore
from hud.utils.exceptions import HudRequestError
from hud.utils.platform import PlatformSettings

from .base import Grader

logger = logging.getLogger(__name__)

_VERDICT = re.compile(r"\b(UN[_-]?|(?i:not)[\s_-]+)?MET\b")

_SYSTEM_PROMPT = """You evaluate a response against a single criterion and decide \
whether the thing the criterion describes is present in the response.

The <criterion_type> field says whether the criterion describes something desirable \
(positive) or an error to avoid (negative). Your job is the same for both: decide if \
the thing described is actually present.

- positive criterion -> MET when the response contains/satisfies it, UNMET otherwise.
- negative criterion -> MET when the response actually makes the error, UNMET when it \
does not (or only mentions it to warn against it).

Rules:
- Be strict about factual accuracy but flexible about wording; accept semantically \
equivalent statements and reasonable implications.
- Watch for negation, warnings, and contrasts ("unlike X...", "avoid X").
- An action required "immediately"/unconditionally is UNMET if the response only does \
it conditionally ("if Y, then ...").
- "criterion_status" is about presence, not quality.

Return ONLY raw JSON, no code fences, in exactly this form:
{"criterion_status": "MET", "explanation": "Brief reason."}"""


class LLMJudgeGrader(Grader):
    name = "LLMJudgeGrader"

    @classmethod
    async def compute_score(
        cls,
        answer: Any = "",
        criteria: list[str | tuple[str, float]] | None = None,
        question: str = "",
        model: str = "claude-sonnet-5-5",
        **unexpected: Any,
    ) -> SubScore:
        if unexpected:
            raise TypeError(
                f"LLMJudgeGrader got unexpected arguments: {', '.join(sorted(unexpected))}"
            )
        weighted = [
            (str(item[0]), float(item[1])) if isinstance(item, tuple) else (str(item), 1.0)
            for item in criteria or []
        ]
        if penalties := [requirement for requirement, weight in weighted if weight < 0]:
            raise ValueError(
                f"LLMJudgeGrader criteria need weights of 0 or more, got negative weights for "
                f"{penalties!r}; grade each penalty as its own negative-weight subscore in "
                "`combine`"
            )
        if not any(weight for _, weight in weighted):
            raise ValueError("LLMJudgeGrader needs at least one criterion with a weight above 0")

        settings = PlatformSettings()
        client = AsyncOpenAI(
            api_key=settings.require_key(),
            base_url=settings.gateway_url,
            max_retries=6,
            default_headers=get_trace_headers(),
        )
        query = f"<query>\n{question}\n</query>\n\n" if question else ""

        async def judge(requirement: str, weight: float) -> SubScore:
            prompt = (
                "<criterion_type>\npositive\n</criterion_type>\n\n"
                f"<criterion>\n{requirement}\n</criterion>\n\n"
                f"{query}"
                f"<response>\n{answer}\n</response>"
            )
            try:
                response = await client.chat.completions.create(
                    model=model,
                    max_tokens=1024,
                    messages=[
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                )
            except APIStatusError as exc:
                raise _gateway_refusal(exc) from exc
            met, reason = _parse_verdict(response.choices[0].message.content or "")
            return SubScore(
                name=requirement,
                value=1.0 if met else 0.0,
                weight=weight,
                content=reason,
                info={"reason": reason},
            )

        verdicts = await asyncio.gather(*(judge(*criterion) for criterion in weighted))
        total = sum(verdict.weight for verdict in verdicts)
        earned = sum(verdict.value * verdict.weight for verdict in verdicts)
        return SubScore(
            name=cls.name,
            value=earned / total,
            children=verdicts,
            info={"model": model},
        )


def _gateway_refusal(exc: APIStatusError) -> HudRequestError:
    body: Any = None
    with contextlib.suppress(ValueError):
        body = exc.response.json()
    envelope = body if isinstance(body, dict) else None
    return HudRequestError(
        "LLMJudgeGrader: the HUD gateway refused the judge call",
        exc.status_code,
        response_text=None if envelope is not None else exc.response.text,
        response_json=envelope,
        url=str(exc.request.url),
    )


def _parse_verdict(content: str) -> tuple[bool, str]:
    text = content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(text[start : end + 1])
        except ValueError:
            logger.debug("LLMJudgeGrader: unparseable judge reply: %s", text[:200])
        else:
            status = str(data.get("criterion_status")).upper()
            if status not in ("MET", "UNMET"):
                raise ValueError(
                    f"LLMJudgeGrader: judge reply has no MET/UNMET criterion_status: {text[:200]!r}"
                )
            return status == "MET", str(data.get("explanation", ""))
    negations = _VERDICT.findall(text)
    if not negations:
        raise ValueError(f"LLMJudgeGrader: judge reply has no MET/UNMET verdict: {text[:200]!r}")
    return not any(negations), text[:200]
