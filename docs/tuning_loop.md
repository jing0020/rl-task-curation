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
| Wrong way | Returns to the better version and tries another edit type first. |
| Same type keeps failing on other tasks | The type's expected effect shrinks, and it is dropped once it is close to nothing. |
| New defect introduced | Repairs it before anything else. |

**What is learned.** Every variant becomes one line in the effect log: the pass counts before and after, and the shift. Expected
effects start as guesses and move towards the logged ones, with precise results counting for more. They are kept per solver,
because an edit that helps one model says little about another. `python -m dv.tune effects <log>` prints the table.

**Cheap re-measurement.** After an edit that touches only tests or the reference, the old answers are graded again.
New rollouts are bought only if that result could be in the band.

## Does adapting and screening pay? (simulated)

`scripts/simulate_tuning.py` runs the loop's own policy code and stopping rule against simulated tasks. How edits behave there
is assumed, so read the table as a comparison and not as a forecast. This is the middle case, where the starting guesses are off:

SIMTABLE

- Learning from the log helps when the guesses are wrong (92% accepted against 86%) and changes nothing when they are right.
- Three variants need about 15 to 20% fewer edit rounds and rescue more tasks, most of all when edits are hard to control (90% against 78%).
  They cost about 14% more rollouts and, by themselves, save no waiting on rollouts, because the screen is a step too.
- Larger batches save the waiting. Three variants with batches of 8 is the default: about a third fewer waits than one variant
  with batches of 4, for 18 to 21% more rollouts.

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

Tasks that nearly pass are no closer to being solved than tasks that pass nothing. A likely reason is that one test nobody can pass is
often a faulty one, as in the greeting task below. So the loop uses this signal with the small weight fitted here, and only to
steer edits. This is one 0.5B model on short tasks; agentic tasks may differ.

REALRUNS

## Not done yet

- Only the `manual` author was used in real runs (Claude, answering the request files). The `claude`, `codex` and `gemini`
  commands in `dv/tune/author.py` were not run.
- No tool-using agent was the solver. Its longer trajectories are cut to their start and end for the author.
- Passing attempts are not read, so a solver that passes by exploiting the tests goes unnoticed.
- All variants of a round use one edit type. Mixing types is untested.
- The band and the effect of edits hold for the solver that was measured. Another solver needs its own run.
- Numbers marked `GUESS` in the code are untested.
