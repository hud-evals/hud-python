from __future__ import annotations

from typing import Any

from hud.types.grade import SubScore
from hud.utils.serialization import json_safe_dict


class Grader:
    """Async base class for reusable graders."""

    name: str = "BaseGrader"

    @classmethod
    async def grade(cls, weight: float, name: str | None = None, **kwargs: Any) -> SubScore:
        score = await cls.compute_score(**kwargs)
        if not isinstance(score, SubScore):
            value, info = score if isinstance(score, tuple) else (score, None)
            score = SubScore(name=cls.name, value=float(value), info=info)
        return score.model_copy(
            update={
                "name": name or cls.name,
                "weight": weight,
                "info": {**(score.info or {}), "_parameters": json_safe_dict(kwargs)},
            }
        )

    @classmethod
    async def compute_score(cls, **kwargs: Any) -> SubScore | float | tuple[float, dict[str, Any]]:
        raise NotImplementedError("Subclasses must implement compute_score")
