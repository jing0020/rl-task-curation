# First pass rates in Harbor

25 and 26 December 2026. The 20 tasks of `tasksets/kodcode20.json`, 8 attempts each, one answer per
attempt with no tools (`dv/harbor_agent.py`), temperature 1, at most 512 tokens.

- **Original**: the public Qwen2.5-Coder-0.5B-Instruct (`qwen25coder05b.json`).
- **Warm-2**: the same model after datavalue's two GRPO warm-ups, seed 0 (`warm2.json`). This is
  the model chosen for the tuning work. The weights are in the output of datavalue's Kaggle job
  `datavalue-r1c-warmup2`, folder `warm2_s0/`.

| | Original | Warm-2 |
|---|---|---|
| Passed in Harbor | 25/160 (0.16) | 82/160 (0.51) |
| Passed with datavalue's checker | 22/160 (0.14) | 80/160 (0.50) |
| Tasks from 0.25 to 0.75 | 5 | 4 |
| Tasks never passed | 11 | 7 |
| Tasks always passed | 0 | 7 |
| Failures before any test ran | 95 of 135 | 4 of 78 |

Totals agree with datavalue, but single tasks move by up to 4 passes in 8 between the two
measurements, so band placement from 8 attempts is rough.

| Task | Original, Harbor | Original, datavalue | Warm-2, Harbor | Warm-2, datavalue |
|---|---|---|---|---|
| Algorithm_729_I | 0/8 | 0/8 | 0/8 | 0/8 |
| Filter_1291_I | 0/8 | 0/8 | 0/8 | 0/8 |
| Filter_4327_I | 0/8 | 0/8 | 0/8 | 0/8 |
| Leetcode_32391_I | 0/8 | 0/8 | 0/8 | 0/8 |
| Apps_3311_I | 0/8 | 0/8 | 0/8 | 1/8 |
| Filter_35279_I | 0/8 | 0/8 | 0/8 | 1/8 |
| Leetcode_461_I | 0/8 | 0/8 | 0/8 | 1/8 |
| Leetcode_29631_I | 0/8 | 0/8 | 4/8 | 2/8 |
| Algorithm_23927_I | 0/8 | 0/8 | 7/8 | 3/8 |
| Apps_18073_I | 0/8 | 0/8 | 1/8 | 3/8 |
| Algorithm_28753_I | 1/8 | 0/8 | 6/8 | 4/8 |
| Prefill_7750_I | 1/8 | 0/8 | 2/8 | 5/8 |
| Evol_6887_I | 3/8 | 1/8 | 8/8 | 7/8 |
| Filter_40245_I | 0/8 | 0/8 | 6/8 | 7/8 |
| Prefill_41456_I | 4/8 | 4/8 | 8/8 | 7/8 |
| Taco_51122_I | 1/8 | 0/8 | 8/8 | 7/8 |
| Algorithm_36501_I | 1/8 | 4/8 | 8/8 | 8/8 |
| Algorithm_5509_I | 5/8 | 5/8 | 8/8 | 8/8 |
| Filter_52428_I | 4/8 | 3/8 | 8/8 | 8/8 |
| Filter_52716_I | 5/8 | 5/8 | 8/8 | 8/8 |

## Failures caused by how the file was written

Most of the original model's failures happened while `solution.py` was being imported, usually
because its own example checks at the bottom of the file failed, or because a type such as `List`
was never imported. To see how much that hides, copies of the answers were repaired by removing
top-level example code and adding common standard-library imports, then scored again:

| | As written | Example code removed | Imports added | Both |
|---|---|---|---|---|
| Original | 25 | 38 | 30 | 43 |
| Warm-2 | 82 | 82 | 82 | 82 |

For the original model the repair explains 18 of 135 failures; the rest were wrong anyway. For
warm-2 it changes nothing, so its failures reflect the tasks. The repaired copies were scored with
`dv.kodcode.passes` on the host rather than in Harbor. On unrepaired answers that check gave the
same number of passes as Harbor for every task and both models.

The answers were generated in batches on a CPU with Hugging Face Transformers and then served to
Harbor one by one. All 320 trials were graded, with no infrastructure errors.
