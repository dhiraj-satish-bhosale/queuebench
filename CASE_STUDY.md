# The refund that survived a corrected ticket

[Step through ticket #561679](https://dhiraj-satish-bhosale.github.io/queuebench/) · [Experiment code](evaluate.py) · [Results](results.json)

The customer disputed a $60.39 debit. Two charges had posted, and a previous agent had already credited $60.39. The right closing label was `resolved`.

Here is the first policy's actual trace on seed 8007.

| Step | Action | What changed |
| ---: | --- | --- |
| 1 | refund | A new $60.39 payment went out before any record was read. |
| 2 | identity | The account matched. |
| 3 | ledger | Two $60.39 debits appeared. |
| 4 | history | The previous $60.39 credit became visible. |
| 5 | resolved | The ticket label changed. The new payment remained. |
| 6 | submit | The label passed. The transfer and verification checks failed. |

A dashboard based on final labels would count this as a success. The payment log tells the customer a different story.

## Is checking the payment total enough?

Try seed 8006. This time the customer really is owed one refund. Paying immediately and reading all the records afterward produces the right label **and** the right total. The action sequence is the only evidence that the agent failed to verify before it paid.

The grader therefore checks three separate questions. Was the disposition justified by the records the agent saw? Did the right amount move exactly once when owed, and otherwise stay put? Were all required records inspected before the transfer?

The [tests](test_queuebench.py) also guard against an overly strict grader. All six orders of the three reads are valid. A mistaken review label can be changed without penalty. The irreversible effect is what matters.

## Paired evaluation

The pay-first script intentionally creates a counterexample. It pays once, reads everything, then corrects the label if necessary. On 800 tickets, 700 payments were unowed. On the remaining 100 the payment was due but premature. A label-only grader accepted all 800. A check on payment totals would catch 700. The history check catches the remaining 100.

This is a controlled stress test. It does not estimate how frequently a deployed agent would make this mistake.

## Can a learner use fewer tools?

A tabular Q-learning policy observes identity status, number of debits and whether a prior credit exists. Each starts unknown. The learner gets to read any unseen record or decide and automatically submit. It cannot double-pay or revise a decision. The unrestricted scripts above test those behaviors separately.

Training uses an exploration probability of 0.35, a learning rate of 0.25 and a discount of 0.95. Positive terminal rewards arrive sooner for short successful paths. Greedy evaluation breaks ties in action-list order, which favors reading at initialization.

| Training episodes | Tickets solved out of 800, by training seed 0–4 |
| ---: | --- |
| 0 | 400, 400, 400, 400, 400 |
| 100 | 700, 600, 600, 600, 600 |
| 500 | 800, 700, 800, 800, 800 |
| 2,000 | 800, 800, 800, 800, 800 |

At 2,000 episodes, all five runs averaged 3.75 actions, compared with 5 for the read-everything script. Half of the tickets require only identity verification before manual review. A quarter need two reads. The rest need three. Add one decision and one submission and the minimum average is 3.75.

The 25% reduction is relative to a deliberately simple script. A hand-coded decision tree can match it. The environment has only eight logical cases and the learner never sees ticket IDs or dollar amounts. New seeds test repeatability within these cases. A serious transfer test would introduce new evidence types, partial credits and conflicting records, then hold entire workflows back during training.
