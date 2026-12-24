import os
from typing import ClassVar, Self
from urllib.parse import urlsplit, urlunsplit

from browser_use import Agent as BrowserUse
from browser_use import Browser, ChatAnthropic

from hud import Agent, Run
from hud.capabilities import CapabilityClient
from hud.agents.types import LLMConfig
from hud.types import AgentStep, Capability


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


class BrowserUseConfig(LLMConfig):
    model: str = "claude-sonnet-4-5"
    max_steps: int = 25


class BrowserUseAgent(Agent[BrowserUseConfig]):
    config_cls = BrowserUseConfig

    async def __call__(self, run: Run, task: str, browser: Capability[BrowserCDP]) -> None:
        system = self.config.system_prompt
        if system and system.replace:
            raise ValueError("browser-use can only add to its system prompt; drop replace")
        if self.config.gateway:
            raise ValueError("this agent calls Anthropic with ANTHROPIC_API_KEY; drop gateway")
        llm = ChatAnthropic(model=self.config.model, api_key=os.environ["ANTHROPIC_API_KEY"])
        async with BrowserCDP.open(browser) as cdp:
            agent = BrowserUse(
                task=task,
                llm=llm,
                browser=cdp.browser,
                extend_system_message=system.text if system else None,
            )
            history = await agent.run(max_steps=self.config.max_steps)

        run.trace.content = history.final_result() or ""
        run.trace.extra.update(
            {
                "is_successful": history.is_successful(),
                "steps": history.number_of_steps(),
                "urls": history.urls(),
            }
        )
        run.record(AgentStep(content=run.trace.content))
