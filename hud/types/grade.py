from __future__ import annotations

from typing import Any, cast

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

_SUMMARY_SERIALIZATION_CONTEXT = "hud_summary"


class SubScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="Name of this subscore component")
    weight: float = Field(
        default=1.0,
        description="Weight of this subscore (for weighted average). "
        "Negative weights represent penalties.",
    )
    value: float = Field(..., ge=0.0, le=1.0, description="Value of this subscore, 0.0 to 1.0")
    children: list[SubScore] | None = Field(
        default=None,
        description="Input subscores this node was combined from",
    )
    info: dict[str, Any] | None = Field(
        default=None,
        validation_alias=AliasChoices("info", "metadata"),
        description="Grader-specific details recorded on the evaluation span",
    )

    @model_serializer(mode="wrap")
    def _serialize(
        self,
        handler: SerializerFunctionWrapHandler,
        serialization_info: SerializationInfo,
    ) -> dict[str, Any]:
        data = cast("dict[str, Any]", handler(self))
        if (serialization_info.context or {}).get(_SUMMARY_SERIALIZATION_CONTEXT):
            data.pop("info", None)
        return data

    def to_summary(self) -> dict[str, Any]:
        """Serialize the score breakdown without span-only info."""
        return self.model_dump(
            mode="json",
            context={_SUMMARY_SERIALIZATION_CONTEXT: True},
        )


class Grade(BaseModel):
    model_config = ConfigDict(
        extra="allow",
        validate_by_name=True,
        validate_by_alias=True,
        serialize_by_alias=True,
    )

    reward: float = Field(default=0.0, alias="score", strict=True, allow_inf_nan=False)
    done: bool = True
    content: str | None = None
    info: dict[str, Any] = Field(default_factory=dict)
    is_error: bool = Field(default=False, alias="isError")
    subscores: list[SubScore] | None = None

    @model_validator(mode="after")
    def _states_its_reward(self) -> Grade:
        if self.model_extra and "reward" in self.model_extra:
            raise ValueError("a grade's reward is 'score'; 'reward' is not a grade key")
        if "reward" in self.model_fields_set or self.is_error:
            return self
        keys = sorted(self.model_fields_set)
        raise ValueError(
            f"a grade needs a reward ('score'); got keys {keys}. A run that could not "
            "be graded is Grade(is_error=True, content=...)"
        )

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
        if self.subscores is not None:
            frame["subscores"] = [subscore.to_summary() for subscore in self.subscores]
        return frame

    @classmethod
    def ungraded(cls) -> Grade:
        return cls(is_error=True, content="not graded")
