"""browser-use as a HUD agent: it drives the browser an environment publishes as ``cdp``.

HUD ships no client for ``cdp``, so this cookbook brings its own: ``BrowserCDP`` opens the
capability as a browser-use ``Browser``, which drives the browser over its own CDP client
while browser-use runs its own loop. The run records one coarse agent step with
browser-use's final answer.
"""

# No ``from __future__ import annotations``: the rollout reads ``__call__``'s parameters at
# runtime to learn what the agent takes.

import os
from typing import ClassVar, Self
from urllib.parse import urlsplit, urlunsplit

from browser_use import Agent as BrowserUse
from browser_use import Browser, ChatAnthropic

from hud import Run
from hud.agents import Agent
from hud.agents.types import AgentConfig, AgentStep
from hud.capabilities import Capability, CapabilityClient


class BrowserCDP(CapabilityClient):
    """A ``cdp`` capability as a browser-use ``Browser``, stopped on close."""

    protocol: ClassVar[str] = "cdp"

    def __init__(self, browser: Browser) -> None:
        self.browser = browser

    @classmethod
    async def connect(cls, cap: Capability) -> Self:
        # browser-use dials the DevTools HTTP endpoint, not the WebSocket one.
        url = urlsplit(cap.url)
        scheme = {"ws": "http", "wss": "https"}.get(url.scheme, url.scheme)
        return cls(Browser(cdp_url=urlunsplit((scheme, *url[1:]))))

    async def close(self) -> None:
        await self.browser.stop()


class BrowserUseConfig(AgentConfig):
    model: str = "claude-sonnet-4-5"
    max_steps: int = 25


class BrowserUseAgent(Agent[BrowserUseConfig]):
    config_cls = BrowserUseConfig

    async def __call__(self, run: Run, task: str, browser: Capability[BrowserCDP]) -> None:
        llm = ChatAnthropic(model=self.config.model, api_key=os.environ["ANTHROPIC_API_KEY"])
        async with BrowserCDP.open(browser) as cdp:
            history = await BrowserUse(task=task, llm=llm, browser=cdp.browser).run(
                max_steps=self.config.max_steps
            )

        run.trace.content = history.final_result() or ""
        run.trace.extra.update(
            {
                "is_successful": history.is_successful(),
                "steps": history.number_of_steps(),
                "urls": history.urls(),
            }
        )
        run.record(AgentStep(content=run.trace.content, done=history.is_done()))
