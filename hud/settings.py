from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class HudSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
