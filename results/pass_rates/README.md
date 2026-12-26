# First pass rates in Harbor: Qwen2.5-Coder-0.5B-Instruct

25 December 2026. The 20 tasks of `tasksets/kodcode20.json`, 8 attempts each, one answer per
attempt with no tools (`dv/harbor_agent.py`), temperature 1, at most 512 tokens. Numbers are in
`qwen25coder05b.json`.

**25 of 160 attempts passed (0.16).** Datavalue's own checker measured the same public model at
22 of 160 (0.14) on these tasks, so Harbor grading agrees with the study. The prompts differ
slightly, and 8 attempts give each task's rate a standard error of up to 0.18.

| Task | Harbor | datavalue, same model | datavalue, warmed-up model |
|---|---|---|---|
| Algorithm_729_I | 0/8 | 0/8 | 0.0 |
| Filter_1291_I | 0/8 | 0/8 | 0.0 |
| Filter_4327_I | 0/8 | 0/8 | 0.0 |
| Leetcode_32391_I | 0/8 | 0/8 | 0.0 |
| Apps_3311_I | 0/8 | 0/8 | 0.125 |
| Filter_35279_I | 0/8 | 0/8 | 0.125 |
| Leetcode_461_I | 0/8 | 0/8 | 0.125 |
| Leetcode_29631_I | 0/8 | 0/8 | 0.25 |
| Algorithm_23927_I | 0/8 | 0/8 | 0.375 |
| Apps_18073_I | 0/8 | 0/8 | 0.375 |
| Algorithm_28753_I | 1/8 | 0/8 | 0.5 |
| Prefill_7750_I | 1/8 | 0/8 | 0.625 |
| Evol_6887_I | 3/8 | 1/8 | 0.875 |
| Filter_40245_I | 0/8 | 0/8 | 0.875 |
| Prefill_41456_I | 4/8 | 4/8 | 0.875 |
| Taco_51122_I | 1/8 | 0/8 | 0.875 |
| Algorithm_36501_I | 1/8 | 4/8 | 1.0 |
| Algorithm_5509_I | 5/8 | 5/8 | 1.0 |
| Filter_52428_I | 4/8 | 3/8 | 1.0 |
| Filter_52716_I | 5/8 | 5/8 | 1.0 |

- Five tasks fall in the 0.25 to 0.75 band, four passed once in 8, and eleven never passed.
- 95 of the 135 failures stopped while `solution.py` was being imported, before any test ran.
  In 39 of them an assertion failed there, typically in the model's own example checks at the
  bottom of the file. 17 used a type such as `List` without importing it; adding the import would
  have turned 5 of those into passes. 5 needed numpy or scikit-learn, which are not installed.
- So many failures say more about how the file was written than about how hard the task is.

The answers were generated in batches on a CPU with Hugging Face Transformers and then served to
Harbor one by one. All 160 trials were graded, with no infrastructure errors.
