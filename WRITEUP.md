# Zero Silent Errors (keep to 2 pages; fill [ ] from runs/report/)

**Problem.** A wrong answer that is silently approved is worse than one sent to a person.

**Task.** Extraction of 5 amounts from receipts, read by Patram 1.5.

**Method.** 3 prompts, cropped re-read, arithmetic checks, injection and quality checks,
logistic regression, threshold with a Clopper-Pearson bound. Calibration and test documents are separate.

**Data.** CORD-v2: calibration [n], test [n]. Stress set: [n] images, 9 conditions, plus [n] real handwritten.

**Results** (test)
| | value |
|---|---|
| Patram alone, accuracy | [ ] |
| Share accepted | [ ] |
| Accuracy among accepted | [ ] |
| Wrong answers accepted | [ ] |
| Sent to a person (review + abstain) | [ ] |
| 95% error bound | [ ] |

[tradeoff.png]  [table by condition]  [which signals help]

**Failures** (pick 3 or 4 from failures.csv, with image crops)
| image | truth | Patram said | status | why it happened | possible fix |
|---|---|---|---|---|---|
| | | | | | |

**Limits.** [copy the true ones from README; add what you saw]
