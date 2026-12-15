from __future__ import annotations


class HostedRuntime:
    """HUD-hosted placement: the platform runs the whole rollout, agent included."""

    def __init__(
        self,
        *,
        poll_interval: float = 5.0,
    ) -> None:
        self.poll_interval = poll_interval
