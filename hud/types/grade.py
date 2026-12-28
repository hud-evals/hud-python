from __future__ import annotations

from typing import Any

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


class SubScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="Name of this subscore component")
    weight: float = Field(
        default=1.0,
        description="Weight of this subscore (for weighted average). "
        "Negative weights represent penalties.",
    )
    value: float = Field(
        ..., allow_inf_nan=False, description="Value of this subscore, usually 0.0 to 1.0"
    )
    content: str | None = Field(default=None, description="Why this subscore has its value")
    children: list[SubScore] | None = Field(
        default=None,
        description="Input subscores this node was combined from",
    )
    info: dict[str, Any] | None = Field(
        default=None,
        validation_alias=AliasChoices("info", "metadata"),
        description="Grader-specific details recorded on the evaluation span",
    )


class Grade(BaseModel):
    model_config = ConfigDict(
        extra="allow",
        validate_by_name=True,
        validate_by_alias=True,
        serialize_by_alias=True,
    )

    reward: float = Field(
        validation_alias="score", serialization_alias="score", strict=True, allow_inf_nan=False
    )
    done: bool = True
    content: str | None = None
    info: dict[str, Any] = Field(default_factory=dict)
    subscores: list[SubScore] | None = None

    @model_validator(mode="before")
    @classmethod
    def _is_a_verdict(cls, data: Any) -> Any:
        if isinstance(data, dict) and (data.get("isError") or data.get("is_error")):
            raise ValueError(
                f"the run could not be graded: {data.get('content') or 'no reason given'} "
                "(a grade is always a verdict; raise from the grader instead of yielding an "
                "error grade)"
            )
        return data

    @model_validator(mode="after")
    def _names_its_reward_once(self) -> Grade:
        if self.model_extra and "reward" in self.model_extra:
            raise ValueError("a grade's reward is 'score'; 'reward' is not a grade key")
        return self

    @model_validator(mode="after")
    def _subscores_explain_reward(self) -> Grade:
        if not self.subscores:
            return self
        weighted = sum(subscore.value * subscore.weight for subscore in self.subscores)
        if abs(weighted - self.reward) > 0.01:
            raise ValueError(
                f"subscores don't explain the reward: value x weight sums to {weighted:.4f}, "
                f"the reward is {self.reward:.4f}; set the reward to the weighted sum, or the "
                "weights to what the reward used"
            )
        return self

    def to_summary(self) -> dict[str, Any]:
        """The frame the platform records, without ``info`` at any level."""
        frame = self.model_dump(mode="json", exclude={"info"})
        subscores = list(frame["subscores"] or ())
        while subscores:
            subscore = subscores.pop()
            del subscore["info"]
            subscores.extend(subscore["children"] or ())
        return frame
