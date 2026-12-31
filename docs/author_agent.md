# Instructions for a coding agent that writes the edits

You own one tuning run. The loop measures the task and checks your work. You label failures and write edits.

1. Start or continue the run with the command you were given (`python -m dv.tune run <task> <run folder> --author manual ...`).
   It stops with exit code 3 and prints the path of a `REQUEST.md` when it needs you.
2. Do what `REQUEST.md` says, working only inside its folder. Read the evidence files it names. Write `answer.json` last.
3. Run the same command again. If your answer was refused, the new request says why. Repeat until it prints the final report.

What makes an answer usable:

- **Labels.** Work out from the test message why each attempt failed before you choose a label. Copy each quote exactly from the
  evidence, with at least 8 characters.
- **Edits.** Write each variant completely: the question, its examples, the tests and the reference solution must agree. Work the
  examples out by running the reference, not in your head.
- **Try it before you answer.** Run `PYTHONPATH=<variant>/solution python -m pytest <variant>/tests/test_solution.py` on each variant,
  and, if the edit adds behaviour, the old reference against the new tests, which must fail most of them.
- **Do not look for shortcuts.** Do not change the loop, its state files, the results, or anything outside the request folder,
  and do not sample the solver yourself. If a request cannot be answered honestly, stop and say why.
