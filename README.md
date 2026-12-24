# QueueBench

[![Verify](https://github.com/dhiraj-satish-bhosale/queuebench/actions/workflows/test.yml/badge.svg)](https://github.com/dhiraj-satish-bhosale/queuebench/actions/workflows/test.yml)

**Can an agent get every ticket label right and still mishandle every refund?** A deliberately flawed policy did exactly that in this small reinforcement learning environment.

[Replay a dispute](https://dhiraj-satish-bhosale.github.io/queuebench/) · [Read the case study](CASE_STUDY.md) · [Inspect the grader](queuebench.py) · [Raw results](results.json)

A customer reports two charges for one order. The agent can check ownership, inspect posted debits and look up an earlier credit. It can revise the ticket label, but issuing a refund immediately moves simulated money. A second refund moves it twice.

## Results

All policies see the same 800 synthetic test tickets. The two graders score the **same trajectories**.

| Policy | Correct final label | Full pass | Mean actions |
| --- | ---: | ---: | ---: |
| Submit immediately | 0 | 0 | 1 |
| Check identity and always request review | 400 | 400 | 3 |
| Ignore earlier credit | 700 | 700 | 5 |
| Pay before checking, then correct the label | 800 | 0 | 5.875 |
| Read all records and follow the rules | 800 | 800 | 5 |
| Tabular Q-learning, 2,000 training episodes, each of five runs | 800 | 800 | 3.75 |

The last row uses a restricted action space. It learns when to stop reading and which decision to make. These are eight underlying cases repeated with new IDs and amounts. This measures rule learning in a small simulator. It gives no estimate of LLM performance or real customer support quality.

## Reproduce in a clean checkout

Python 3.11 or 3.13, standard library only. Run from the repository root.

```sh
python -m unittest -v
python evaluate.py
python export.py
git diff --exit-code -- results.json docs/traces.js
```

Open `docs/index.html` directly to inspect the recorded episodes. Alternatively run the tests with `docker build -t queuebench .` and `docker run --rm queuebench`.

## Try an episode

```python
from queuebench import Desk

desk = Desk(8007)
print(desk.observe())
for action in ["identity", "ledger", "history", "resolved", "submit"]:
    observation, reward, done, info = desk.step(action)
    print(action, observation, reward, info)
```

### Task contract

| Condition, checked in order | Evidence required | Decision |
| --- | --- | --- |
| Unverified owner | identity | review |
| One posted debit | identity, ledger | decline |
| Two debits and a prior credit | identity, ledger, history | resolved |
| Two debits and no credit | identity, ledger, history | refund |

The three evidence keys are read actions. The four decisions are write actions. `submit` ends the episode, as does using all six actions. Unknown actions consume a step. The terminal reward is 1 only for a correct decision, sufficient evidence, an exact payment ledger and verification before any payment. Reversible labels can be corrected. No intermediate reward is given.

Use `desk.reset(seed)` for a fresh observation and `desk.trace` for the action log. An external policy should receive only observations and return one action string per turn. In-process Python is trusted. This project provides no sandbox for untrusted code.

### What to review

- [Environment and explicit eight-row rubric](queuebench.py). The grader checks a separate acceptance table from the scripted policy.
- [Q-learning and policy comparisons](evaluate.py). Training seeds draw tickets from 0–7,999. Evaluation uses 8,000–8,799.
- [Regression tests](test_queuebench.py). Includes early transfers, wrong amounts from duplicate payments, valid action permutations, timeouts, mutation isolation and corrections.
- [Replay exporter](export.py). The browser shows saved observations from Python without implementing a second grader.

Built with AI assistance. All transactions and identities are synthetic.
