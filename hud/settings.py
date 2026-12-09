from __future__ import annotations

from pathlib import Path

from dotenv import dotenv_values
from pydantic_settings import (
    BaseSettings,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)


class HudSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            InitSettingsSource(settings_cls, _dotenv(Path.cwd() / ".env")),
            InitSettingsSource(settings_cls, _dotenv(Path.home() / ".hud" / ".env")),
            file_secret_settings,
        )


_PARSED: dict[Path, tuple[tuple[int, int], dict[str, str]]] = {}


def _dotenv(path: Path) -> dict[str, str]:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return {}
    seen = (stat.st_mtime_ns, stat.st_size)
    cached = _PARSED.get(path)
    if cached is None or cached[0] != seen:
        values = {name: value for name, value in dotenv_values(path).items() if value is not None}
        _PARSED[path] = cached = (seen, values)
    return cached[1]
