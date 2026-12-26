# How many rollouts does each task need?

25 December 2026. Simulation only, no GPU. Code: `dv/budget.py` (the rule),
`scripts/budget_sim.py` (this study). All numbers: `results/budget/report.md`.

## Recommendation

Run rollouts in batches of 4. After each batch, compute the probability that the
task's true pass rate lies in the target band, starting from a flat prior.

| Probability in band | Action |
|---|---|
| 0.8 or more | accept the task |
| 0.2 or less | edit it: easier if the rate is too low, harder if too high |
| in between | run 4 more |
| still in between at 96 rollouts | edit it |

Measure every edited version from zero. `decide(passes, n, lo, hi)` implements the
rule for any band.

| | band 0.15–0.35 | band 0.25–0.75 |
|---|---|---|
| **One version of a task** (repository tasks) | | |
| Mean rollouts, all tasks / in-band tasks | 11.5 / 40 | 10.6 / 16 |
| Wrong accepts: accepted tasks that are out of band | 18% | 18% |
| ... out of band by more than 0.05 | 3% | 9% |
| Wrong rejects: in-band tasks sent to editing | 39% | 13% |
| **Whole loop**, up to 6 versions (assumes "typical" edits) | | |
| Rollouts per good delivered task | 164 | 52 |
| Tasks delivered | 72% | 98% |
| Delivered tasks truly in band | 82% | 83% |
| Mean true p(1−p) of delivered tasks | 0.174 | 0.218 |

**The narrow band costs about three times as many rollouts per good task, and more
tasks never get there.** YING chose 0.25–0.75 as the loop's target on 25 December 2026.
In datavalue's R2 the middle band also trained better than the hard one (one 0.5B
model, single-function tasks).

## Against fixed rollout counts

Whole loop, typical edits. Each cell: delivered tasks truly in band; rollouts per
good task.

| Rule | 0.15–0.35 | 0.25–0.75 |
|---|---|---|
| fixed 8 | 54%; 127 | 67%; 35 |
| fixed 16 | 64%; 128 | 78%; 58 |
| fixed 32 | 71%; 185 | 85%; 102 |
| fixed 64 | 80%; 316 | 90%; 181 |
| **recommended** | **82%; 164** | **83%; 52** |

- At similar accuracy the rule needs about half the rollouts: compare fixed 64 for
  the narrow band and fixed 32 for the wide one. The saving comes from hopeless and
  trivial tasks, which stop after 4 to 12 rollouts.
- The rule edits more often than a fixed count does. If an edit costs as much as 32
  rollouts, the narrow-band saving against fixed 64 shrinks from 48% to about 19%.
- Fixed 8 is poor for the narrow band: half of what it accepts is wrong.

## Settings that matter

- **Do not cap the narrow band at 32.** Almost no result within 32 rollouts makes
  the rule 80% sure (only 7 or 8 passes in exactly 32). The loop then delivers 35% of
  tasks at about twice the rollouts per good task. For the wide band, a cap of 32 is as good as 96.
- **Accept threshold.** 0.9 raises the in-band share to 91–92% but costs 54% (narrow)
  and 33% (wide) more rollouts per good task. 0.7 lowers it to 72–76%.
- **False accepts do not pile up over rounds.** With the narrow band, 83% of tasks
  accepted on the first version are in band, against 80–85% on the sixth.
- **A prior fitted to the pool did not clearly help**, so the rule needs no
  calibration data.
- Batches of 8 cost 11–15% more rollouts per good task than batches of 4.

## Method

1. **True pass rates.** Observed rates from 8 to 34 rollouts are spread out by noise.
   We fitted the underlying distribution (a beta plus extra mass at 0 and 1) to 6,306
   repository tasks (67,074 rollouts) and 3,000 KodCode tasks (8 rollouts each). Both
   pools are mostly never- or always-solved: only 5% and 8% of tasks are truly in
   0.15–0.35, and 12% and 16% in 0.25–0.75.
2. **One version.** For each true rate, a rule's rollouts and error rates are computed
   exactly, then averaged over the pool. KodCode and a flat distribution give similar error rates.
3. **Whole loop.** 40,000 simulated tasks per rule: measure, edit, remeasure.
4. **Real outcomes.** We replayed the rule on real rollouts with a low cap, and
   compared it with predictions fitted on other tasks and with rollouts held back.
   On 629 repository tasks, predicted and real rollouts agree (8.7 and 8.7 wide; 8.2
   and 8.1 narrow), as do acceptance shares (14.4% and 13.8%; 4.6% and 4.2%). The
   held-back p(1−p) of accepted tasks is within its interval of the prediction.

## Guesses and limits

- **Guess: the edit model.** No edit data exists. We assume the editor asks for the
  logit shift that reaches the band's centre, and gets 100%, 70% or 40% of it with noise
  of 0.5, 1.0 or 1.5 logits ("good", "typical", "poor"). The recommended rule keeps
  80–84% of delivered tasks in band in all three, but its narrow-band cost ranges from
  140 to 215 rollouts per good task. Replace this with real edit logs first.
- **Guess: "near p=0.25" means 0.15–0.35.** A narrower band costs more.
- **Guess: at most 6 versions per task, and an edit costs 8 rollouts** (32 also tried).
- The thresholds were picked after looking at a grid on the repository pool, not
  registered in advance.
- The real-data check stops at 12 rollouts for repository tasks and 4 for KodCode, and
  accepts at 50% certainty there. Behaviour from 12 to 96 rollouts rests on the
  model, which treats rollouts of a task as independent.
- Few real tasks sit near 0.25, so the narrow band's error rates depend on the fitted
  shape. A nonparametric fit gives 13% wrong accepts and 48% wrong rejects.
- Infrastructure failures should be left out of the counts. The repository data counts
  them as failed attempts.

## Reproduce

Needs a checkout of `jing0020/datavalue` for the two data files. Takes about 2 minutes on 4 cores.

```bash
pip install numpy scipy pandas pyarrow pytest
python scripts/budget_sim.py --data ../datavalue --band 0.15 0.35 --band 0.25 0.75
python -m pytest tests
python -m dv.budget 3 12   # decision after 3 passes in 12 rollouts, band 0.25-0.75
```
