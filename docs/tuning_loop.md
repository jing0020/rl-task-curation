# Tuning a task into the pass-rate band

`python -m dv.tune run` takes one Harbor task and edits it until a given solver passes it at a wanted rate
(default 0.25 to 0.75). Any coding agent can be the author, because the loop talks to it only through files.

## One round

1. **Measure.** Roll the solver out in batches of 8 until the rule in `dv/budget.py` says below, in or above the band.
   Trials that broke for infrastructure reasons do not count.
2. **Label.** The author reads up to 8 failed attempts, picked to cover different sets of failing tests. It labels
   each `unclear_task`, `faulty_tests`, `overlooked`, `real_difficulty`, `broken_file` or `harness`, with a quote. The loop refuses an answer
   whose quote is not in the task or the attempt.
3. **Choose the edit** (`dv/tune/policy.py`). If at least a third of the labels are defects, repair the task,
   whatever its pass rate. Otherwise tune its difficulty.
4. **Write variants.** The author writes three strengths of that edit. Each comes with a pass rate to aim for.
5. **Check each variant.** Only the allowed files changed, the reference solution passes twice, an empty attempt fails and,
   when behaviour was added, the old reference fails. Problems go back to the author, up to three tries.
6. **Screen.** 4 rollouts of each variant, all at once. The most promising one goes on.
7. **Measure it from zero.** The screening rollouts are not reused, since the best of three on 4 rollouts is partly luck.
8. **Accept** a version that is in the band, has no defect, and is in the band again on 32 fresh rollouts.
   Failures from careless file mistakes, such as a missing import, are not difficulty. If the task would be above the band without them, it counts as too easy.
9. **Check that a hardened task is hard in itself.** 32 more rollouts with the new behaviour restated in bold. If more than half of the failures go away,
   the solver had only overlooked the change, and the task goes back to be spelled out.

| Softer | Harder | Repair |
|---|---|---|
| `add_example`, `add_hint`, `cut_scope` | `deepen_logic`, `add_step`, `generalize`, `tighten_efficiency`, `remove_hint` | `clarify`, `fix_tests`, `spell_out` |

With `--hardening rule` the harder edits are `harder_cases`, `add_requirement` and `remove_hint`. Being vague, or testing something the instruction does not say, is not allowed as a way to make a task harder.

## When an edit does not do what was expected

All distances are in log odds of passing, so 0.5 to 0.75 and 0.25 to 0.5 count as equally far.

| What happened | What the loop does next |
|---|---|
| Too little | Edits the new version for the distance that is left. Repeated shortfalls raise the size of later edits on this task (`gain`). |
| Too far | Starts from whichever version is closest to the target, and shows the author the difference between the too-easy and too-hard versions, asking to land between them. |
| Some variants too easy, others too hard | Repeats the same edit from the same version and asks for variants between those two. |
| Wrong way | Returns to the better version and tries another edit type first. |
| Same type keeps failing on other tasks | The type's expected effect shrinks, and it is dropped once it is close to nothing. |
| New defect introduced | Repairs it before anything else. |

**What is learned.** Every variant becomes one line in the effect log: the pass counts before and after, and the shift. Expected
effects start as guesses and move towards the logged ones, with precise results counting for more. A few rollouts of a
hard task prove little, so 0/4 barely moves an expectation. `python -m dv.tune effects <log>` prints the table.

**A new solver or author.** Results are kept per pair of solver and author (`--author-name`). A new pair starts from what others saw: first results
with other solvers (`--learn-from <logs>`), then the same solver with other authors, then its own. However many results others
have, they count for no more than a loose guess, so the pair's own results soon take over. The author also gets `experience.md`: earlier edits that were too
hard, in the band or too easy, this solver's first, and how far earlier predictions were off. It replaces the fixed advice about the 0.5B.

**Cheap re-measurement.** After an edit that touches only tests or the reference, the old answers are graded again.
New rollouts are bought only if that result could be in the band.

## Does adapting and screening pay? (simulated)

`scripts/simulate_tuning.py` runs the loop's own policy code and stopping rule against simulated tasks. How edits behave there
is assumed, so read the table as a comparison and not as a forecast. This is the middle case, where the starting guesses are off:

| Policy | Accepted within 6 versions | Edit rounds per task | Waits per task | Rollouts per accepted task | Accepted tasks truly in band |
|---|---|---|---|---|---|
| adaptive | 92% | 1.92 | 10.4 | 79 | 95% |
| task only | 89% | 2.09 | 10.8 | 83 | 94% |
| guesses | 87% | 2.16 | 10.9 | 84 | 95% |
| one size | 82% | 2.34 | 11.2 | 90 | 93% |
| adaptive, 3 variants | 97% | 1.55 | 10.9 | 90 | 95% |
| adaptive, 4 variants | 98% | 1.47 | 10.5 | 94 | 96% |
| adaptive, batches of 16 | 92% | 1.99 | 4.9 | 104 | 97% |
| adaptive, 3 variants, batches of 8 | 98% | 1.52 | 7.0 | 92 | 96% |
| adaptive, 3 variants, batches of 16 | 98% | 1.61 | 6.1 | 112 | 97% |

- Learning from the log helps when the guesses are wrong (92% accepted against 87%) and changes little otherwise.
- Three variants need 18 to 19% fewer edit rounds and rescue more tasks, most of all when edits are hard to control
  (89% against 77%). They cost 14 to 16% more rollouts and, by themselves, save no waiting on rollouts, because the screen is a step too.
- Larger batches save the waiting. Three variants with batches of 8 is the default: about 30% fewer waits than one variant
  with batches of 4, for 16 to 19% more rollouts.

## Do per-test results help at 0 passes? (measured)

Barely. `scripts/check_per_test_signal.py` takes the 976 tasks in datavalue's saved pool whose first 4 answers all failed, and asks
whether the share of tests those answers passed predicts the next 4 answers.

| Tests passed by those 4 | Tasks | Any pass in the next 4 | Pass rate in the next 4 |
|---|---|---|---|
| 0% to 1% | 166 | 8.4% | 2.9% |
| 1% to 25% | 266 | 12.4% | 3.9% |
| 25% to 50% | 276 | 17.0% | 6.0% |
| 50% to 75% | 187 | 17.6% | 5.7% |
| 75% to 100% | 81 | 9.9% | 3.1% |

Tasks that nearly pass every test are no closer to being solved than tasks that pass nothing. A likely reason is that one test nobody can pass is
often a faulty one, as in the greeting task below. So the loop uses this signal with the small weight fitted here, and only to
steer edits. This is one 0.5B model on short tasks; agentic tasks may differ.

## A new solver: Qwen2.5-Coder-1.5B

31 December 2026. The loop was moved to Qwen2.5-Coder-1.5B-Instruct (the public model, 8-bit, llama.cpp, one answer per attempt at temperature 1).
The authors were again separate Claude agents, one per task. They started with only the logged results of the two 0.5B models.

**Tuned tasks do not carry over.** The five tasks hardened for warm-2 the day before, 16 answers each from the 1.5B:

| Task | Warm-2 | 1.5B |
|---|---|---|
| Algorithm_36501 | 11/32 | 15/16 |
| Filter_52428 | 13/32 | 12/16 |
| Algorithm_5509 | 17/32 | 12/16 |
| Evol_6887 | 8/32 | 12/16 |
| Prefill_41456 | 9/32 | 1/16 |

Four became easier, with three of them on the upper edge of the band, and one became harder.

**The loop did.** Six tasks were tuned, four too easy and two too hard. **All six were accepted.**

| Task | Given | What it asks now | Fresh rollouts | Restated | Versions |
|---|---|---|---|---|---|
| Apps_19860 (sum of an array) | 8/8 | sum of a nested array, each number times its depth | **13/32** | 8/32 | 2 |
| Package_9102 (intersection) | 14/16 | running totals of the sorted intersection | **16/32** | 16/32 | 1 |
| Algorithm_2963 (quicksort) | 27/32 | smallest, largest, second smallest, second largest, and so on | **13/32** | 13/32 | 4 |
| Filter_20523 (indices of X) | 21/24 | only an X between two others | **15/32** | 12/32 | 4 |
| Apps_3311 (group IDs by digits) | 6/40 | IDs without repeated digits; a misleading hint is gone | **11/32** | | 1 |
| Leetcode_32391 (count swaps) | 10/40 | count students out of place, without the talk of swaps | **16/32** | | 1 |

These runs used 992 rollouts, including a first run of the quicksort task that does not count (below).

**What the new solver broke, now fixed.** Batch one was Apps_19860, Apps_3311 and the first quicksort run; the other runs came after the first three fixes.

- *Careless mistakes passed as difficulty.* The 1.5B often adds wrong self-checks or forgets an import. The first quicksort run was accepted at 24/32
  although half of its labelled failures were such mistakes. A task that only they bring into the band now counts as too easy.
- *A too-easy task was made clearer.* In that run overlooked rules triggered `spell_out` at 25/32. This repair is now used only up to a pass rate of one half.
- *Some answers were read wrongly.* The 1.5B copies the words "python code" from the prompt after the opening fence (5 of 308 answers), and that line ended up in the file.
- *The overlooked check used an outdated rule.* On Filter_20523 it restated a rule that a later simplification had removed: 2/32. With the right one it is 12/32,
  measured directly on the model server and not through Harbor. Each harder or simpler version now has its own restatement.
- *Renaming a function made a check empty.* The old solution failed only because of its name. It now also answers to the new name.
- Authors can now decline `remove_hint` too. This and the two points above came after all runs, so they are covered by tests but not by a run.

**What was learned.**

- **Loosely, the same kinds of edit work.** An added step gave two of the four hardened tasks, a nested input one, and simplifying a too strong added step the fourth.
- **The examples from other solvers did not help much to size an edit.** Most authors said so in their reports. A nested input that keeps its nesting was too hard for warm-2, and a nested sum was too easy for
  the 1.5B. The attempts and earlier variants of the same task helped more. The warning that authors predict too high was right, but they still predicted 48% on average and got 36%.
- **There is no comparison run** without the learning, so these runs show that the loop works on a second solver, not that sharing results makes it faster.
- **`cut_scope` mixes two things.** Both softened tasks also lost a confusing sentence, so part of the gain is clarity.
- **Not every acceptance is equally solid.** The author of Filter_20523 puts it at even odds that its difficulty is real, since two of its four labelled failures had correct logic.
  In the quicksort task, a ban on built-in sorting is stated but never tested, as in the original.

Pass rates of the 32 tasks measured first are in `results/pass_rates/qwen25coder15b.json`, every variant in `results/tuning/qwen25coder15b_effects.jsonl`.

## Harder in itself, with separate agents as authors

30 December 2026. The runs on the warmed-up 0.5B described below made tasks harder mostly by adding a rule that the solver overlooked. This part first
checks how much of that difficulty was real, then changes how the loop hardens, then lets separate coding agents write every edit.

**How much was only overlooked.** Each of the six hardened tasks was measured again with its added rule restated in bold at the end
of the question (32 answers each, asked for directly instead of through Harbor and graded with the same tests).

| Task | As accepted | Rule restated | Failures that went away |
|---|---|---|---|
| Filter_52428: `TypeError` for a non-integer | 10/32 | 28/32 | 82% |
| Algorithm_36501: `TypeError` for a non-list | 19/32 | 27/32 | 62% |
| Taco_51122: 0 for an empty string | 16/32 | 23/32 | 44% |
| Filter_1291: `ValueError` for a negative age | 8/32 | 16/32 | 33% |
| Prefill_41456: change the list in place | 12/32 | 17/32 | 25% |
| Algorithm_5509: ignore digits | 13/32 | 11/32 | 0% |

The four tasks with an input check lost the most failures, the two that change the computation the fewest. With 32 answers on each side a
share can be off by about 0.2, so only the first two are clear.

**What changed in the loop.**

- Harder edits now change what has to be worked out: `deepen_logic`, `add_step`, `generalize`, `tighten_efficiency`.
  The old ones are still there as `--hardening rule`.
- The loop refuses such an edit if the new reference is the old one behind an input check, or if the old reference still passes more than half of
  the tests. The efficiency edit is exempt from both, since correct slow code is its starting point.
- Failures can be labelled `overlooked`. If most are, the next edit is `spell_out`, which makes the rule impossible to miss.
- Every hardened task is measured once more with its new behaviour restated before it is accepted. If that removes more than half of the failures, it
  is sent to `spell_out` instead.
- The author may decline an edit type that does not suit the task, and sees one failed answer of every variant tried before.
- An undecided version whose rate lies inside the band now gets its 32 fresh rollouts instead of another edit.

**Results.** The seven tasks are all those that were too easy for warm-2 in the first runs. One Claude agent per task ran the loop, labelled the failures and wrote
the edits from `docs/author_agent.md` and the request files alone. The agents did not see the earlier runs. **Five of seven were accepted, with 956 rollouts in all.**

| Task | The new problem | Fresh rollouts | Restated | Versions |
|---|---|---|---|---|
| Filter_52428 (bubble sort) | sort points by Manhattan distance from a given point | **13/32** | 10/32 | 4 |
| Algorithm_36501 (unique elements) | elements that occur an odd number of times over a list of rows | **11/32** | 14/32 | 3 |
| Algorithm_5509 (palindrome) | count the palindromes in a list | **17/32** | 22/32 | 1 |
| Prefill_41456 (delete a value) | running totals of what remains | **9/32** | 8/32 | 2 |
| Evol_6887 (warmer days) | warmer days summed over several weeks | **8/32**, on the band's edge | 13/32 | 2 |
| Taco_51122 (palindromic subsequence) | three changes of the problem: 0/8; the same task retold: 16/24 | 26/32, not accepted | | 5 |
| Filter_52716 (Fahrenheit) | between any two scales: 2/16; nested lists: 1/16 | not reached | | 5 |

Restating the change removed at most a third of the failures, against up to 82% before. In most labelled failures the solver tries the new problem and gets it wrong,
for example by counting per row instead of over all rows.

**What was learned.**

- **The solver recites, and a changed condition does not stop it.** Of 18 `deepen_logic` variants, 13 were never solved and 4 always. "At least 2 more than the
  value before" scored 0/16 in a separate probe, also with a neutral function name. Spelling the change out did not help either: 0/8 twice.
- **Wrapping the problem works better.** `generalize` and `add_step` gave all five accepted tasks: a list of the old inputs with one overall result, a second
  computation on the first, a compound sort key.
- **The difficulty is real but basic.** It is bookkeeping in nested loops that a 0.5B model gets wrong and a stronger model would find trivial. The weakest
  case is counting palindromes, where the author of the edit blames slips in the old part of the task more than the new step.
- **Stricter efficiency did not work here.** The one round scored 0/8, 0/4 and 0/4, and another author declined it because the code was already as fast as it gets.
- **Authors stay too optimistic.** They predicted 0.45 to 0.88 for the hardened versions that were accepted; those passed 0.25 to 0.53 of fresh rollouts.
- **Two accepted tasks are close to the lower edge** (8/32 and 9/32).

The guidance was improved twice while this ran, after the first task (palindromic subsequence) and after the next three. So the runs are not seven equal trials, and the last
three authors were told what had worked before. Every variant's result is in `results/tuning/warm2_problem_effects.jsonl`.

## Runs on the warmed-up 0.5B

Eleven KodCode tasks on Harbor 0.31.0, 26 December 2026. The solver was datavalue's warm-2 checkpoint (seed 0, 16-bit, llama.cpp),
asked once per attempt through `dv.harbor_agent:SingleAnswerAgent` at temperature 1 with no other sampling limits. Claude was the author,
by hand through the `manual` interface. The tasks are the eight that were too easy and three of the eight that were too hard in
`results/pass_rates/warm2.json`.

**Nine of eleven tasks were accepted: six hardened, two softened and one unedited. Two ran out of versions.**

| Task | Given | What the loop did | On 32 fresh rollouts |
|---|---|---|---|
| Prefill_41456 (delete a value) | 8/8 | change the list in place: 10/24 | **12/32** |
| Taco_51122 (palindromic subsequence) | 8/8 | empty string, said once: 0/8; the same rule said up front: 4/8 | **16/32** |
| Algorithm_5509 (palindrome) | 15/16 | ignore digits: 3/24; the same rule as one plain step: 4/8 | **13/32** |
| Algorithm_36501 (unique elements) | 15/16 | 0/8, 0/8 and 8/8, then a type check said in two places: 4/8 | **19/32** |
| Filter_52428 (bubble sort) | 8/8 | type check: 25/32, then 3/24, then between those two: 4/8 | **10/32** |
| Filter_1291 (greeting) | 0/8 | repair the faulty test: 8/8; new check: 7/32; hint: 8/24 | **8/32**, on the band's edge |
| Filter_35279 (rows with the highest sum) | 0/8 | simpler rule: 2/16; said more plainly: 4/8 | **17/32** |
| Algorithm_23927 (factorial) | 5/8 | nothing | **24/32**, unedited |
| Leetcode_461 (run lengths) | 2/16 | simpler: 9/32; other formats, examples and hints: 8/8, 0/8, 6/32; a list instead of a string: 4/8 | **11/32** |
| Evol_6887 (warmer days) | 8/8 | five edits: 8/8, 1/16, 0/8, 5/8, 9/32 | 29/32 after edit 4, so not accepted |
| Filter_52716 (Fahrenheit) | 8/8 | five edits: 8/8, 14/16, 4/8, 1/16, 2/16 | 29/32 after edit 3, so not accepted |

Together these runs used 1,308 rollouts, not counting the runs of the reference solution.

**Where a rule stands sets how hard it is.** This was the most useful finding. The solver recites the standard answer to a well-known task and
overlooks what was added. How often it overlooks a rule depends on how visible the rule is, and that can be tuned in steps:

| Same rule | Less visible | In between | More visible |
|---|---|---|---|
| Unique elements: `TypeError` for a non-list | in one place: 0/8 | in two places: 23/40, or 4/4 with other places | in three places: 4/4 |
| Bubble sort: `TypeError` for a non-integer | in brackets: 3/24 | inside the first sentence: 14/40 | own sentence: 25/32 |
| Palindromic subsequence: 0 for an empty string | before the sample: 0/8 | in two places, without emphasis: 0/4 | in bold up front and at the return value: 20/40 |
| Fahrenheit: `ValueError` below absolute zero | as a remark ("are a `ValueError`"): 2/16 | | as an instruction ("raise a"): 33/40 |
| Temperatures: two input checks | in one sentence: 1/16 | | as numbered steps: 34/40 |

These counts put first measurements and confirmations together; counts out of 4 are screens. The pattern is not perfect: a longer
explanation of the numbered temperature steps scored 0/4. Two things changed in the loop because of this: requests for a new rule now tell the author
how to use placement, and a round whose variants land on both sides of the band is repeated between those two. Both came in while the runs were
going on, so the early rounds did not have them.

Other findings:

- **New rules overshoot.** Of 48 variants that added a rule, 24 were never solved and 9 always. A change to the main computation (at least 2 degrees
  warmer, digits do not count) was mostly ignored. A separate check was followed more often.
- **The author was too optimistic, also here.** Fully measured edits were predicted to pass at 0.57 on average and passed at 0.39.
- **Eight rollouts can mislead.** Two versions measured 4/8 and 5/8 and then 29/32. Sampling one of them directly gave 25/32, so its rate is
  about 0.8 and the first 8 were unlucky. The fresh rollouts caught both.
- **One accepted task may lie just outside.** 8/32 is exactly 0.25.
- **A version that stays undecided is not confirmed.** The last version of the warmer-days task measured 9/32, inside the band but too close to its
  edge for the stopping rule. It may well be in range.
- **The tasks are still simple.** Most accepted edits test whether the solver notices a stated input check. Whether that is worth training on is what the
  edited-task experiment has to show.

Every variant's result is in `results/tuning/warm2_effects.jsonl`.

## First real runs, on the original 0.5B

Four KodCode tasks on Harbor 0.31.0, 25 December 2026. The solver was the original Qwen2.5-Coder-0.5B-Instruct (8-bit, llama.cpp,
temperature 1 and otherwise llama.cpp's default sampling), asked once per attempt. Claude was the author, by hand through the `manual`
interface. **One task was accepted, unedited, and no edited task.** These runs stopped after two or three rounds, because the project
moved to the warmed-up 0.5B.

| Task | Given | After edit 1 | After edit 2 | After edit 3 |
|---|---|---|---|---|
| Filter_52716 (Fahrenheit) | 5/8, then 20/32 fresh: accepted | | | |
| Filter_4327 (gcd) | 0/8 | `clarify` 1/16 | `add_hint` 9/32, at the band's edge | |
| Leetcode_461 (run lengths) | 0/8 | `cut_scope` 2/16 | `cut_scope` 0/8, wrong way | `add_hint` on version 1: 7/32, just below |
| Filter_1291 (greeting) | 0/8 | `fix_tests` 21/24, too easy | `add_requirement` 0/8 | `harder_cases` on version 1: 0/8 |

- **Reading attempts paid off at once.** The greeting task looked impossible at 0/8. One test contradicted the code given in the
  instruction, and fixing it took the task to 21/24. Making that task easier would have been the wrong edit.
- **Softening moved gradually, hardening fell off a cliff.** The solver passes the greeting task by copying the given code. Six different changes,
  down to swapping one word, all scored 0/4 or 0/8. Both rounds asked for pass rates of 20% to 71%.
- **The loop reacted as designed.** After the wrong-way edit it returned to version 1 and changed edit type. After the overshoot it raised the
  task's `gain` to 1.57 and showed the author both ends.
- **The author was too optimistic** in most rounds: predicted 0.75, 0.6, 0.65 and 0.6 gave 2/16, 0/8, 0/8 and 0/8.
- **Four screening rollouts mislead easily.** A variant screened at 3/4 measured 7/32.
- **Many failures were not about the task.** The function was right, but the file ran its own wrong example checks and crashed on import.
  These now have their own label, `broken_file`. The warmed-up model rarely does this.

Every variant's result is in `results/tuning/qwen25coder05b_effects.jsonl`. Rows measured by `screen` rest on 4 rollouts or fewer. Two shifts of
about +0.8 there come from 0/8 followed by 0/3 or 0/4 and mean nothing; the code now logs such cases as 0.
One screening round was discarded and repeated: the model server was overloaded, and Harbor counted its time-outs as failed attempts. The loop now leaves
out attempts that ended in an error before the solver said anything.

## Not done yet

- The `claude`, `codex` and `gemini` commands in `dv/tune/author.py` have not worked in a real run. The authors were Claude agents started from a Claude Code
  session, using the `manual` interface. `claude -p` was tried and stopped because it was not signed in; the loop now reports such an error and stops.
- Only Claude has been the author. That a second author's results are tracked and shared correctly is covered by tests only.
- The two thresholds for overlooked rules (half of the labels, half of the failures) are guesses.
- No tool-using agent was the solver. Its longer trajectories are cut to their start and end for the author.
- Passing attempts are not read, so a solver that passes by exploiting the tests goes unnoticed.
- All variants of a round use one edit type. Mixing types is untested.
- The band and the effect of edits hold for the solver that was measured. Another solver needs its own run.
- The solver agent of the runs on the original 0.5B was a throwaway version of `dv/harbor_agent.py`; the warm-2 runs used that file.
- The simulation above does not include overlooked rules or the step that aims between two variants of one round.
- Whether edited tasks train a model as well as natural ones is a separate experiment.
- Numbers marked `GUESS` in the code are untested.
