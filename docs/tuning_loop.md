# Tuning a task into the pass-rate band

`python -m dv.tune run` takes one Harbor task and edits it until a given solver passes it at a wanted rate
(default 0.25 to 0.75). Any coding agent can be the author, because the loop talks to it only through files.

## One round

1. **Measure.** Roll the solver out in batches of 8 until the rule in `dv/budget.py` says below, in or above the band.
   Trials that broke for infrastructure reasons do not count.
2. **Label.** The author reads up to 8 failed attempts, picked to cover different sets of failing tests. It labels
   each `unclear_task`, `faulty_tests`, `real_difficulty`, `broken_file` or `harness`, with a quote. The loop refuses an answer
   whose quote is not in the task or the attempt.
3. **Choose the edit** (`dv/tune/policy.py`). If at least a third of the labels are defects, repair the task,
   whatever its pass rate. Otherwise tune its difficulty.
4. **Write variants.** The author writes three strengths of that edit. Each comes with a pass rate to aim for.
5. **Check each variant.** Only the allowed files changed, the reference solution passes twice, an empty attempt fails and,
   when behaviour was added, the old reference fails. Problems go back to the author, up to three tries.
6. **Screen.** 4 rollouts of each variant, all at once. The most promising one goes on.
7. **Measure it from zero.** The screening rollouts are not reused, since the best of three on 4 rollouts is partly luck.
8. **Accept** a version that is in the band, has no defect, and is in the band again on 32 fresh rollouts.

| Softer | Harder | Repair |
|---|---|---|
| `add_example`, `add_hint`, `cut_scope` | `remove_hint`, `harder_cases`, `add_requirement` | `clarify`, `fix_tests` |

Being vague, or testing something the instruction does not say, is not allowed as a way to make a task harder.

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
hard task prove little, so 0/4 barely moves an expectation. Effects are kept per solver, because an edit that helps one
model says little about another. `python -m dv.tune effects <log>` prints the table.

**Cheap re-measurement.** After an edit that touches only tests or the reference, the old answers are graded again.
New rollouts are bought only if that result could be in the band.

## Does adapting and screening pay? (simulated)

`scripts/simulate_tuning.py` runs the loop's own policy code and stopping rule against simulated tasks. How edits behave there
is assumed, so read the table as a comparison and not as a forecast. This is the middle case, where the starting guesses are off:

| Policy | Accepted within 6 versions | Edit rounds per task | Waits per task | Rollouts per accepted task | Accepted tasks truly in band |
|---|---|---|---|---|---|
| adaptive | 92% | 1.98 | 10.5 | 80 | 95% |
| task only | 87% | 2.13 | 10.8 | 84 | 95% |
| guesses | 86% | 2.14 | 10.8 | 85 | 94% |
| one size | 79% | 2.39 | 11.3 | 92 | 93% |
| adaptive, 3 variants | 97% | 1.52 | 10.7 | 89 | 95% |
| adaptive, 4 variants | 97% | 1.49 | 10.6 | 95 | 95% |
| adaptive, batches of 16 | 91% | 2.03 | 5.0 | 105 | 97% |
| adaptive, 3 variants, batches of 8 | 97% | 1.55 | 7.1 | 93 | 95% |
| adaptive, 3 variants, batches of 16 | 97% | 1.65 | 6.2 | 113 | 97% |

- Learning from the log helps when the guesses are wrong (92% accepted against 86%) and changes little otherwise.
- Three variants need 15 to 23% fewer edit rounds and rescue more tasks, most of all when edits are hard to control
  (89% against 77%). They cost 11 to 16% more rollouts and, by themselves, save no waiting on rollouts, because the screen is a step too.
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

- Only the `manual` author was used in real runs (Claude, answering the request files). The `claude`, `codex` and `gemini`
  commands in `dv/tune/author.py` were not run.
- No tool-using agent was the solver. Its longer trajectories are cut to their start and end for the author.
- Passing attempts are not read, so a solver that passes by exploiting the tests goes unnoticed.
- All variants of a round use one edit type. Mixing types is untested.
- The band and the effect of edits hold for the solver that was measured. Another solver needs its own run.
- The solver agent of the runs on the original 0.5B was a throwaway version of `dv/harbor_agent.py`; the warm-2 runs used that file.
- The simulation above does not include the step that aims between two variants of one round.
- Whether edited tasks train a model as well as natural ones is a separate experiment.
- Numbers marked `GUESS` in the code are untested.
