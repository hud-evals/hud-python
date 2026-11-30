from __future__ import annotations

import re

from hud import Environment, Grade

env = Environment(name="fireworks-arithmetic")


def grade_final_integer(answer: str | None, expected: int) -> Grade:
    """Grade an integer on the last nonempty line, allowing thousands separators."""
    text = (answer or "").strip()
    final = text.splitlines()[-1].strip() if text else ""
    got = (
        int(final.replace(",", ""))
        if re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)", final)
        else None
    )
    return Grade(
        reward=1.0 if got == expected else 0.0,
        content=text,
        info={"expected": expected, "got": got},
    )


@env.template(description="Reward the correct final integer for a multiplication problem.")
async def multiply(a: int, b: int):
    answer = yield (
        f"What is {a} * {b}? Work it out, then put the final integer on its own "
        "line at the end of your answer."
    )
    yield grade_final_integer(answer, a * b)
