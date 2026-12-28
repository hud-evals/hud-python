from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from .conftest import API_KEY, IDENTITY

if TYPE_CHECKING:
    from tests.conftest import Hud, HudEnv
    from tests.fixtures.services import FakeServices


@pytest.mark.parametrize(
    ("process", "project", "sent"),
    [
        (None, None, "from-hud-set"),
        (None, "from-project", "from-project"),
        ("from-env", "from-project", "from-env"),
    ],
    ids=["hud-set-only", "the-project-env-wins", "the-process-env-wins"],
)
def test_the_api_key_comes_from_the_environment_then_the_project_then_hud_set(
    process: str | None,
    project: str | None,
    sent: str,
    services: FakeServices,
    hud_env: HudEnv,
    hud: Hud,
) -> None:
    services.route("api", "GET", "/v2/jobs", json={"items": [], "total": 0})
    assert hud("set", "HUD_API_KEY=from-hud-set").exit_code == 0
    if project is not None:
        (hud.cwd / ".env").write_text(f"HUD_API_KEY={project}\n")
    hud_env.set(HUD_API_KEY=process)

    result = hud("jobs", "list", "--json")

    assert result.exit_code == 0, result
    assert [request.bearer for request in services.requests("api", "GET", "/v2/jobs")] == [sent]


def test_hud_set_saves_nothing_when_a_name_is_one_hud_never_reads(
    hud: Hud, hud_env: HudEnv
) -> None:
    result = hud("set", "HUD_API_KEY=a", "ANTHROPIC_API_KEY=b")

    assert result.exit_code == 2, result
    assert "ANTHROPIC_API_KEY" in result.stderr
    assert not (hud_env.home / ".hud" / ".env").exists()


def test_whoami_reports_the_api_and_team_the_configured_key_acts_as(
    signed_in: FakeServices, hud: Hud
) -> None:
    result = hud("whoami", "--json")

    assert result.exit_code == 0, result
    assert result.json == {"api_url": signed_in.url("api"), **IDENTITY}
    assert [request.bearer for request in signed_in.requests("api", "GET", "/v2/auth/me")] == [
        API_KEY
    ]


def test_a_name_with_square_brackets_prints_as_written(signed_in: FakeServices, hud: Hud) -> None:
    name = "a [prod] x[/y]"
    signed_in.route("api", "GET", "/v2/auth/me", json={**IDENTITY, "team_name": name})

    table = hud("whoami")
    message = hud("project", "create", name, "--dry-run")

    assert (table.exit_code, message.exit_code) == (0, 0), (table, message)
    assert name in table.stdout
    assert name in message.stderr
