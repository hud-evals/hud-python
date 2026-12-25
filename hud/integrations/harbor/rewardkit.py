from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from hud.types.grade import SubScore

if TYPE_CHECKING:
    from pathlib import Path


class _Criterion(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    value: float
    weight: float = 1.0
    reasoning: str | None = None
    error: str | None = None

    def subscore(self) -> SubScore:
        return SubScore(
            name=self.name,
            value=self.value,
            weight=self.weight,
            content=self.error or self.reasoning,
            info=self.model_extra or None,
        )


class _Scored(BaseModel):
    model_config = ConfigDict(extra="allow")

    kind: Literal["programmatic", "llm", "agent", "jev"]
    score: float
    criteria: list[_Criterion]

    def subscore(self, name: str, weight: float = 1.0) -> SubScore:
        return SubScore(
            name=name,
            value=self.score,
            weight=weight,
            children=[criterion.subscore() for criterion in self.criteria],
            info={"kind": self.kind, **(self.model_extra or {})},
        )


class _Component(BaseModel):
    name: str
    weight: float
    detail: _Detail


class _Group(BaseModel):
    model_config = ConfigDict(extra="allow")

    kind: Literal["group"]
    score: float
    aggregation: str
    components: list[_Component]

    def subscore(self, name: str, weight: float = 1.0) -> SubScore:
        return SubScore(
            name=name,
            value=self.score,
            weight=weight,
            content=f"combined by {self.aggregation}",
            children=[part.detail.subscore(part.name, part.weight) for part in self.components],
            info=self.model_extra or None,
        )


_Detail = Annotated[_Scored | _Group, Field(discriminator="kind")]
_Component.model_rebuild()
_Group.model_rebuild()

_DETAILS = TypeAdapter(dict[str, _Detail])


def read_subscores(details: Path, reward: float) -> list[SubScore] | None:
    """The score tree Reward Kit wrote to ``details``, under one node worth ``reward``."""
    if not details.is_file():
        return None
    dimensions = _DETAILS.validate_json(details.read_bytes())
    if dimensions.keys() == {"reward"}:
        root = dimensions["reward"].subscore("reward")
        return [root.model_copy(update={"value": reward})]
    children = [detail.subscore(name) for name, detail in dimensions.items()]
    return [SubScore(name="reward", value=reward, children=children)]
