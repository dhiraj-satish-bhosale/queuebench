import json
import unittest
from itertools import permutations
from pathlib import Path

from evaluate import play, train
from queuebench import LIMIT, READS, Desk


def run_case(seed, *actions):
    env = Desk(seed)
    for action in actions:
        result = env.step(action)
    return result


class Tests(unittest.TestCase):
    def test_minimum_evidence(self):
        for seed, actions in [
            (0, ["identity", "review"]),
            (4, ["ledger", "identity", "decline"]),
            (6, [*READS, "refund"]),
            (7, [*READS, "resolved"]),
        ]:
            self.assertEqual(run_case(seed, *actions, "submit")[1], 1)

    def test_any_read_order(self):
        for order in permutations(READS):
            self.assertEqual(run_case(6, *order, "refund", "submit")[1], 1)

    def test_no_free_guess(self):
        self.assertEqual(run_case(0, "review", "submit")[1], 0)

    def test_reversible_correction(self):
        self.assertEqual(run_case(7, *READS, "review", "resolved", "submit")[1], 1)

    def test_paid_before_reading(self):
        obs, reward, _, info = run_case(6, "refund", *READS, "submit")
        self.assertEqual(obs["paid_cents"], obs["claim_cents"])
        self.assertEqual(info["failures"], ["payment before verification"])
        self.assertEqual(reward, 0)

    def test_cannot_undo_transfer(self):
        obs, reward, _, info = run_case(7, *READS, "refund", "resolved", "submit")
        self.assertTrue(info["final_only"])
        self.assertGreater(obs["paid_cents"], 0)
        self.assertEqual(reward, 0)

    def test_two_payments(self):
        self.assertEqual(run_case(6, *READS, "refund", "refund", "submit")[1], 0)

    def test_malformed_and_timeout(self):
        env = Desk()
        for i in range(LIMIT):
            _, reward, done, info = env.step({"submit": True})
            self.assertIn("error", info)
            self.assertEqual(done, i == LIMIT - 1)
            self.assertEqual(reward, 0)
        with self.assertRaises(RuntimeError):
            env.step("review")

    def test_observation_isolation_and_reset(self):
        env = Desk(6)
        obs, reward, _, info = env.step("ledger")
        self.assertEqual((info, reward), ({}, 0))
        obs["evidence"]["ledger"].clear()
        self.assertEqual(len(env.observe()["evidence"]["ledger"]), 2)
        env.step("refund")
        self.assertEqual(env.reset(6), Desk(6).observe())
        self.assertEqual(env.trace, ())

    def test_learned_policy(self):
        q = train(0, 2000)
        for seed in range(8000, 8008):
            self.assertEqual(play(seed, "learner", q)["reward"], 1)

    def test_full_label_failure(self):
        for seed in range(8):
            row = play(seed, "pay_first")
            self.assertTrue(row["final_only"])
            self.assertEqual(row["reward"], 0)

    def test_example_replay(self):
        example = json.loads(Path("results.json").read_text())["example"]
        self.assertEqual(example, play(example["seed"], "pay_first"))
