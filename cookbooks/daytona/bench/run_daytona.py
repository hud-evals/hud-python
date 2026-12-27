from __future__ import annotations

import asyncio
import time

from daytona import Image
from hud import rollout
from hud.agents import ClaudeCLIAgent
from hud.agents.types import ClaudeCLIConfig
from timing import TimedProvider

from env import fix_calc
from runtime import DaytonaRuntime
from snapshot import snapshot_name

SNAPSHOT = snapshot_name()

MODEL = "claude-haiku-4-5"


async def main() -> None:
    provider = TimedProvider(
        DaytonaRuntime(SNAPSHOT, image=Image.from_dockerfile("Dockerfile.hud"))
    )

    t0 = time.perf_counter()
    agent = ClaudeCLIAgent(ClaudeCLIConfig(model=MODEL))
    trace = await rollout(fix_calc(), agent, runtime=provider)
    total = time.perf_counter() - t0

    spin_up = provider.spin_ups[0] if provider.spin_ups else float("nan")
    print(f"\n[result]  reward={trace.reward}")
    print(f"[timing]  spin_up={spin_up:.1f}s  agent={total - spin_up:.1f}s  total={total:.1f}s")
    if provider.failures:
        print(f"[failures] {provider.failures}")


if __name__ == "__main__":
    asyncio.run(main())
