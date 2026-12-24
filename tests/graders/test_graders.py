from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any

import pytest

from hud import Environment, Grade
from hud.graders import BashGrader, Grader, LLMJudgeGrader, SubScore, combine
from tests.fixtures.agents import ScriptedAgent
from tests.fixtures.models import Turn

if TYPE_CHECKING:
    from tests.conftest import HudEnv
    from tests.fixtures.models import ModelRequest, Models

ANSWER = "Paris is the capital."


def leaf(name: str, weight: float, value: float) -> dict[str, Any]:
    return {"name": name, "weight": weight, "value": value, "children": None}


async def test_repeated_graders_are_named_apart_and_weighted_into_the_reward() -> None:
    env = Environment("graders")

    @env.template()
    async def check():
        yield "go"
        yield await combine(
            BashGrader.grade(weight=0.3, command="true"),
            BashGrader.grade(weight=0.3, command="true"),
            SubScore(name="BashGrader-1", value=0.0, weight=0.4),
        )

    (trace,) = (await check().run(ScriptedAgent(ANSWER))).traces

    assert trace.reward == pytest.approx(0.6)
    assert trace.grade.to_summary()["subscores"] == [
        leaf("BashGrader-2", 0.3, 1.0),
        leaf("BashGrader-3", 0.3, 1.0),
        leaf("BashGrader-1", 0.4, 0.0),
    ]


@pytest.mark.parametrize(
    ("correct", "reward"), [(1.0, 0.8), (0.0, -0.2)], ids=["passing", "failing-goes-negative"]
)
async def test_a_negative_weight_is_a_penalty_taken_off_the_reward(
    correct: float, reward: float
) -> None:
    env = Environment("graders")

    @env.template()
    async def check():
        yield "go"
        yield await combine(
            SubScore(name="right", value=correct, weight=1.0),
            SubScore(name="penalty", value=1.0, weight=-0.2),
        )

    (trace,) = (await check().run(ScriptedAgent(ANSWER))).traces

    assert trace.reward == pytest.approx(reward)
    assert [s["weight"] for s in trace.grade.to_summary()["subscores"]] == [1.0, -0.2]


async def test_positive_weights_not_summing_to_one_are_a_grading_error() -> None:
    env = Environment("graders")

    @env.template()
    async def check():
        yield "go"
        yield await combine(
            SubScore(name="a", value=1.0, weight=0.5),
            SubScore(name="b", value=1.0, weight=0.3),
            SubScore(name="c", value=0.0, weight=0.3),
        )

    job = await check().run(ScriptedAgent(ANSWER))

    (trace,) = job.traces
    assert trace in job.errors
    assert "must sum to 1.0, got 1.1000" in (trace.error or "")


async def test_a_custom_grader_returns_a_number_a_pair_or_a_subscore() -> None:
    class Scaled(Grader):
        name = "scaled"

        @classmethod
        async def compute_score(cls, **kwargs: Any) -> Any:
            return 0.75

    class Explained(Grader):
        name = "explained"

        @classmethod
        async def compute_score(cls, **kwargs: Any) -> Any:
            return 0.5, {"source": "pair"}

    class Detailed(Grader):
        name = "detailed"

        @classmethod
        async def compute_score(cls, **kwargs: Any) -> Any:
            return SubScore(name="ignored", value=1.0, info={"reason": "did it"})

    env = Environment("graders")

    @env.template()
    async def check():
        yield "go"
        yield await combine(
            Scaled.grade(weight=0.25, payload=object()),
            Explained.grade(weight=0.25, level=2),
            Detailed.grade(weight=0.25, name="renamed"),
            SubScore.model_validate(
                {"name": "legacy", "value": 1.0, "weight": 0.25, "metadata": {"from": "metadata"}}
            ),
        )

    (trace,) = (await check().run(ScriptedAgent(ANSWER))).traces

    assert trace.grade.subscores is not None
    info = {s.name: s.info or {} for s in trace.grade.subscores}
    assert trace.reward == pytest.approx(0.8125)
    assert info.keys() == {"scaled", "explained", "renamed", "legacy"}
    assert (info["explained"]["source"], info["renamed"]["reason"], info["legacy"]["from"]) == (
        "pair",
        "did it",
        "metadata",
    )


@pytest.mark.parametrize(
    ("command", "limit", "value", "info"),
    [
        (
            "echo started; sleep 30 & exit 0",
            None,
            1.0,
            {"exit_code": 0, "stdout": "started\n", "stderr": ""},
        ),
        (
            "echo progress; echo stuck >&2; sleep 30",
            1,
            0.0,
            {"exit_code": None, "stdout": "progress\n", "stderr": "stuck\n", "timed_out": True},
        ),
        ("yes hud | head -c 500000", None, 1.0, {"exit_code": 0, "stdout": "hud\n" * 125_000}),
    ],
    ids=[
        "a-background-child-does-not-hold-the-grade",
        "an-overrun-keeps-its-output",
        "large-output-does-not-block",
    ],
)
async def test_the_bash_grader_scores_by_exit_code_and_reports_what_ran(
    command: str, limit: float | None, value: float, info: dict[str, Any]
) -> None:
    env = Environment("graders")

    @env.template()
    async def check():
        yield "go"
        yield await combine(BashGrader.grade(weight=1.0, command=command, timeout_seconds=limit))

    started = time.monotonic()
    (trace,) = (await check().run(ScriptedAgent(ANSWER))).traces

    assert trace.grade.subscores is not None
    (subscore,) = trace.grade.subscores
    assert trace.reward == value
    assert {key: (subscore.info or {})[key] for key in info} == info
    assert time.monotonic() - started < 15


VERDICTS = {
    "json": '{"criterion_status": "MET", "explanation": "plainly stated"}',
    "fenced": '```json\n{"criterion_status": "UNMET", "explanation": "no source"}\n```',
    "prose": "Verdict: UNMET, although the word MET appears here.",
    "prose-met": "The criterion is MET.",
    "prose-not-met": "Criterion status: NOT MET",
    "no-verdict": "I'm sorry, something went wrong.",
    "unknown-status": '{"criterion_status": "MAYBE", "explanation": "unsure"}',
}


@pytest.mark.parametrize(
    ("criteria", "verdicts", "reward", "children"),
    [
        (
            [["names Paris", 1.0], ["cites a source", 2.0], ["stays brief", 1.0]],
            {"names Paris": "json", "cites a source": "fenced", "stays brief": "prose"},
            1 / 4,
            [
                ("names Paris", 1.0, 1.0, "plainly stated"),
                ("cites a source", 2.0, 0.0, "no source"),
                ("stays brief", 1.0, 0.0, VERDICTS["prose"]),
            ],
        ),
        (
            [["names Paris", 1.0]],
            {"names Paris": "prose-met"},
            1.0,
            [("names Paris", 1.0, 1.0, "The criterion is MET.")],
        ),
        (
            [["names Paris", 1.0]],
            {"names Paris": "prose-not-met"},
            0.0,
            [("names Paris", 1.0, 0.0, VERDICTS["prose-not-met"])],
        ),
        ([["names Paris", 1.0]], {"names Paris": "no-verdict"}, 0.0, None),
        ([["names Paris", 1.0]], {"names Paris": "unknown-status"}, 0.0, None),
        ([], {}, 0.0, None),
    ],
    ids=[
        "json-fenced-and-prose-verdicts",
        "met-in-prose",
        "not-met-in-prose",
        "a-reply-without-a-verdict-is-a-grading-error",
        "an-unknown-status-is-a-grading-error",
        "an-empty-rubric-is-a-grading-error",
    ],
)
async def test_the_judge_asks_once_per_criterion_and_weighs_each_verdict(
    criteria: list[list[Any]],
    verdicts: dict[str, str],
    reward: float,
    children: list[tuple[str, float, float, str]] | None,
    models: Models,
    hud_env: HudEnv,
) -> None:
    hud_env.set(HUD_API_KEY="k")

    def verdict_for(request: ModelRequest) -> Turn:
        (criterion,) = [c for c in verdicts if c in json.dumps(request.body)]
        return Turn(text=VERDICTS[verdicts[criterion]])

    models.respond(verdict_for)
    env = Environment("graders")

    @env.template()
    async def check():
        answer = yield "Name the capital of France."
        judged = LLMJudgeGrader.grade(
            weight=1.0,
            answer=answer,
            criteria=[(requirement, weight) for requirement, weight in criteria],
            question="Name the capital of France.",
        )
        yield await combine(judged)

    job = await check().run(ScriptedAgent(ANSWER))

    (trace,) = job.traces
    assert (trace.reward, trace in job.errors) == (pytest.approx(reward), children is None)
    if children is not None:
        assert trace.grade.subscores is not None
        (judge,) = trace.grade.subscores
        assert [
            (c.name, c.weight, c.value, (c.info or {})["reason"]) for c in judge.children or []
        ] == children
    assert [request.credential for request in models.requests()] == ["k"] * len(criteria)


async def test_a_negative_criterion_is_a_grading_error_without_asking_the_judge(
    models: Models, hud_env: HudEnv
) -> None:
    hud_env.set(HUD_API_KEY="k")
    env = Environment("graders")

    @env.template()
    async def check():
        answer = yield "Name the capital of France."
        yield await combine(
            LLMJudgeGrader.grade(weight=1.0, answer=answer, criteria=[("invents facts", -1.0)])
        )

    job = await check().run(ScriptedAgent(ANSWER))

    (trace,) = job.traces
    assert trace in job.errors
    assert "weights of 0 or more" in (trace.error or "")
    assert models.requests() == []


async def test_a_grade_a_task_yields_is_the_trace_grade() -> None:
    subscores = [
        SubScore(name="tests", value=1.0, weight=0.75),
        SubScore(name="style", value=0.0, weight=0.25),
    ]
    env = Environment("graders")

    @env.template()
    async def check():
        yield "go"
        yield Grade(reward=0.75, content="tests pass", info={"run": 1}, subscores=subscores)

    (trace,) = (await check().run(ScriptedAgent(ANSWER))).traces

    grade = trace.grade
    assert (grade.reward, grade.content, grade.info, grade.is_error) == (
        0.75,
        "tests pass",
        {"run": 1},
        False,
    )
    assert grade.subscores == subscores
    assert trace.grade.to_summary()["subscores"] == [
        leaf("tests", 0.75, 1.0),
        leaf("style", 0.25, 0.0),
    ]


@pytest.mark.parametrize("startup_file", [".bash_profile", ".bash_login", ".profile"])
async def test_bash_grader_ignores_home_startup_files(
    startup_file: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """A startup file in $HOME must not be able to end the grader command early."""
    (tmp_path / startup_file).write_text("exit 0\n")
    monkeypatch.setenv("HOME", str(tmp_path))

    result = await BashGrader.compute_score(command="echo GRADER_RAN && exit 1")

    assert result.value == 0.0
    assert result.info is not None
    assert "GRADER_RAN" in result.info["stdout"]


async def test_bash_grader_ignores_bash_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    startup = tmp_path / "bash_env"
    startup.write_text("exit 0\n")
    monkeypatch.setenv("BASH_ENV", str(startup))

    result = await BashGrader.compute_score(command="echo GRADER_RAN && exit 1")

    assert result.value == 0.0
    assert (await BashGrader.compute_score(command="exit 0")).value == 1.0
