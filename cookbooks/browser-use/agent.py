import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

from browser_use import Agent as BrowserUse
from browser_use import Browser, ChatAnthropic

from hud import Agent, Run
from hud.agents.types import LLMConfig
from hud.agents.types import AgentStep
from hud.types import Capability


class CDP(Capability):
    """A Chrome DevTools endpoint."""

    protocol: Literal["cdp"] = "cdp"

    @asynccontextmanager
    async def open(self) -> AsyncGenerator[Browser]:
        """The endpoint as a browser-use ``Browser``, stopped on exit."""
        # browser-use dials the DevTools HTTP endpoint, not the WebSocket one.
        url = urlsplit(str(self.url))
        scheme = {"ws": "http", "wss": "https"}.get(url.scheme, url.scheme)
        browser = Browser(cdp_url=urlunsplit((scheme, *url[1:])))
        try:
            yield browser
        finally:
            await browser.stop()


class BrowserUseConfig(LLMConfig):
    model: str = "claude-sonnet-4-5"
    max_steps: int = 25


class BrowserUseAgent(Agent[BrowserUseConfig]):
    async def __call__(self, run: Run, task: str, browser: CDP) -> None:
        system = self.config.system_prompt
        if system and system.replace:
            raise ValueError("browser-use can only add to its system prompt; drop replace")
        if self.config.gateway:
            raise ValueError("this agent calls Anthropic with ANTHROPIC_API_KEY; drop gateway")
        llm = ChatAnthropic(model=self.config.model, api_key=os.environ["ANTHROPIC_API_KEY"])
        async with browser.open() as session:
            agent = BrowserUse(
                task=task,
                llm=llm,
                browser=session,
                extend_system_message=system.text if system else None,
            )
            history = await agent.run(max_steps=self.config.max_steps)

        run.trace.content = history.final_result() or ""
        run.trace.extra.update(
            {
                "is_successful": history.is_successful(),
                "steps": history.number_of_steps(),
            }
        )
        run.record(AgentStep(content=run.trace.content))
