from __future__ import annotations

import asyncio
import sys

from hud import Taskset
from hud.runtimes import SubprocessRuntime

from agent import BrowserUseAgent, BrowserUseConfig


async def main(source: str) -> None:
    job = await Taskset.from_file(source).run(
        BrowserUseAgent(BrowserUseConfig()), runtime=SubprocessRuntime(source)
    )
    for trace in job.traces:
        print(f"{trace.slug}: reward {trace.reward} ({trace.content!r})")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
