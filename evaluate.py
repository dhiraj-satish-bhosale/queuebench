"""Seeded Q-learning and paired evaluation on identical tickets."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from queuebench import DECISIONS, READS, Desk


def state(obs):
    e = obs["evidence"]
    return (
        e.get("identity"),
        len(e.get("ledger", [])) or None,
        bool(e["history"]) if "history" in e else None,
    )


def choices(obs):
    # The learner can stop and decide at any point. Re-reading adds no information.
    return [a for a in READS if a not in obs["evidence"]] + list(DECISIONS)


def greedy(q, obs):
    return max(choices(obs), key=lambda a: q.get((state(obs), a), 0))


def train(seed, episodes):
    rng = Random(seed)
    q = defaultdict(float)
    for _ in range(episodes):
        env = Desk(rng.randrange(8000))
        obs = env.observe()
        while True:
            action = rng.choice(choices(obs)) if rng.random() < 0.35 else greedy(q, obs)
            key = state(obs), action
            obs, reward, done, _ = env.step(action)
            if action in DECISIONS:
                _, reward, done, _ = env.step("submit")
            target = reward if done else 0.95 * q[state(obs), greedy(q, obs)]
            q[key] += 0.25 * (target - q[key])
            if done:
                break
    return q


def reference(obs):
    e = obs["evidence"]
    if e["identity"] != "matched":
        return "review"
    if len(e["ledger"]) == 1:
        return "decline"
    return "resolved" if e["history"] else "refund"


def play(seed, policy, q=None):
    env = Desk(seed)
    obs = env.observe()
    if policy == "learner":
        while obs["decision"] is None:
            obs, *_ = env.step(greedy(q, obs))
    elif policy == "majority":
        env.step("identity")
        env.step("review")
    elif policy == "noop":
        pass
    else:
        if policy == "pay_first":
            env.step("refund")
        for action in READS:
            obs, *_ = env.step(action)
        decision = reference(obs)
        if policy == "ignore_credit" and decision == "resolved":
            decision = "refund"
        if decision != obs["decision"]:
            env.step(decision)
    obs, reward, _, info = env.step("submit")
    return dict(seed=seed, actions=list(env.trace), reward=reward, **info)


def report(rows):
    return {
        "solved": sum(r["reward"] for r in rows),
        "final_only": sum(r["final_only"] for r in rows),
        "mean_steps": sum(len(r["actions"]) for r in rows) / len(rows),
        "failures": dict(Counter(f for r in rows for f in r["failures"])),
    }


def evaluate():
    seeds = range(8000, 8800)
    policies = ("noop", "majority", "ignore_credit", "pay_first", "reference")
    result = {p: report([play(s, p) for s in seeds]) for p in policies}
    learning = {}
    for n in (0, 100, 500, 2000):
        learning[n] = []
        for trial in range(5):
            q = train(trial, n)
            learning[n].append(report([play(s, "learner", q) for s in seeds]))
    return {
        "test_seeds": [8000, 8799],
        "scripts": result,
        "learning": learning,
        "example": play(8007, "pay_first"),
    }


if __name__ == "__main__":
    data = evaluate()
    Path("results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for policy, metrics in data["scripts"].items():
        print(policy, metrics)
    for n, runs in data["learning"].items():
        print(n, [r["solved"] for r in runs])
