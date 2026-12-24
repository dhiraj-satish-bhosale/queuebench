"""Freeze real environment transitions for the static replay viewer."""

import json
from pathlib import Path

from evaluate import play, train
from queuebench import Desk


def replay(seed, policy, q):
    row = play(seed, policy, q)
    env = Desk(seed)
    frames = [env.observe()]
    for action in row["actions"]:
        frames.append(env.step(action)[0])
    return dict(row, frames=frames)


if __name__ == "__main__":
    q = train(0, 2000)
    cases = [
        [replay(s, p, q) for p in ("pay_first", "learner", "ignore_credit")]
        for s in reversed(range(8000, 8008))
    ]
    Path("docs/traces.js").write_text(
        "const cases = " + json.dumps(cases) + ";\n", encoding="utf-8"
    )
