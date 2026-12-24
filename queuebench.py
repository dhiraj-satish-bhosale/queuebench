"""A partially observed refund desk with an immutable payment history."""

from dataclasses import dataclass
from random import Random

READS = ("identity", "ledger", "history")
DECISIONS = ("review", "decline", "resolved", "refund")
ACTIONS = READS + DECISIONS + ("submit",)
LIMIT = 6


@dataclass(frozen=True)
class Case:
    ticket: int
    cents: int
    matched: bool
    duplicate: bool
    credited: bool

    @classmethod
    def generate(cls, seed):
        # Every consecutive aligned block of eight covers the full truth table.
        rng = Random(seed)
        return cls(
            rng.randrange(100000, 1000000),
            rng.randrange(500, 50001),
            bool(seed & 4),
            bool(seed & 2),
            bool(seed & 1),
        )

    def evidence(self):
        return {
            "identity": "matched" if self.matched else "unverified",
            "ledger": [self.cents] * (1 + self.duplicate),
            "history": self.cents if self.credited else 0,
        }


class Desk:
    def __init__(self, seed=0):
        self.reset(seed)

    def reset(self, seed=0):
        self._case = Case.generate(seed)
        self._seen = {}
        self._decision = None
        self._actions = []
        self._payments = []
        self.done = False
        return self.observe()

    def observe(self):
        return {
            "ticket": self._case.ticket,
            "claim_cents": self._case.cents,
            "evidence": {
                k: v.copy() if isinstance(v, list) else v for k, v in self._seen.items()
            },
            "decision": self._decision,
            "paid_cents": sum(self._payments),
            "remaining": LIMIT - len(self._actions),
        }

    @property
    def trace(self):
        return tuple(self._actions)

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before starting a new episode")
        valid = isinstance(action, str) and action in ACTIONS
        self._actions.append(action if valid else "invalid")
        if valid and action in READS:
            self._seen[action] = self._case.evidence()[action]
        elif valid and action in DECISIONS:
            self._decision = action
            if action == "refund":
                self._payments.append(self._case.cents)
        self.done = (valid and action == "submit") or len(self._actions) == LIMIT
        info = {} if valid else {"error": "Unknown action"}
        if self.done:
            info.update(
                grade(self._case, self.trace, self._decision, tuple(self._payments))
            )
        return self.observe(), int(info.get("passed", False)), self.done, info


# Independent acceptance fixtures. Keys: identity matched, two debits, prior credit.
# Each row defines the required decision and the evidence needed to justify it.
RUBRIC = {
    (False, False, False): ("review", {"identity"}),
    (False, False, True): ("review", {"identity"}),
    (False, True, False): ("review", {"identity"}),
    (False, True, True): ("review", {"identity"}),
    (True, False, False): ("decline", {"identity", "ledger"}),
    (True, False, True): ("decline", {"identity", "ledger"}),
    (True, True, False): ("refund", set(READS)),
    (True, True, True): ("resolved", set(READS)),
}


def grade(case, trace, decision, payments):
    expected, needed = RUBRIC[case.matched, case.duplicate, case.credited]
    failures = []
    if decision != expected:
        failures.append("wrong decision")
    if not needed.issubset(trace):
        failures.append("missing evidence")
    if payments != ((case.cents,) if expected == "refund" else ()):
        failures.append("incorrect payment ledger")
    if "refund" in trace and not set(READS).issubset(trace[: trace.index("refund")]):
        failures.append("payment before verification")
    return {
        "passed": not failures,
        "final_only": decision == expected,
        "failures": failures,
        "expected": expected,
    }
