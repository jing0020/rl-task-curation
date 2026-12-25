# Rollout budget simulation

Written by `scripts/budget_sim.py`; read `docs/rollout_budget.md` first.

## 1. Pools

In-band shares are of true pass rates, from the parametric / nonparametric fit.

| pool | tasks | rollouts | never pass | always pass | truly in 0.15–0.35 | truly in 0.25–0.75 | log likelihood / upper bound |
|---|---|---|---|---|---|---|---|
| repository | 6306 | 67074 | 40% | 33% | 5% / 5% | 12% / 13% | -10599 / -10593 |
| KodCode | 3000 | 24000 | 30% | 35% | 8% / 9% | 16% / 19% | -5269 / -5267 |

## 2. One version of a task, band 0.15–0.35

Exact, repository pool. Wrong accept: share of accepted tasks outside the band (in brackets, by more than 0.05). Wrong edit: share of in-band tasks not accepted.

| rule | rollouts per task | rollouts, in-band tasks | wrong accept | wrong edit | KodCode pool: rollouts, wrong accept, wrong edit | flat pool: same |
|---|---|---|---|---|---|---|
| fixed 4 | 4.0 | 4 | 63% (45%) | 59% | 4.0, 64%, 59% | 4.0, 59%, 59% |
| fixed 8 | 8.0 | 8 | 50% (30%) | 71% | 8.0, 50%, 71% | 8.0, 48%, 71% |
| fixed 16 | 16.0 | 16 | 40% (19%) | 45% | 16.0, 40%, 45% | 16.0, 38%, 45% |
| fixed 32 | 32.0 | 32 | 32% (11%) | 26% | 32.0, 32%, 26% | 32.0, 30%, 26% |
| fixed 64 | 64.0 | 64 | 22% (5%) | 21% | 64.0, 22%, 21% | 64.0, 21%, 21% |
| fixed 96 | 96.0 | 96 | 17% (2%) | 18% | 96.0, 17%, 18% | 96.0, 16%, 18% |
| 90% interval, max 96 | 17.5 | 77 | 17% (2%) | 25% | 20.4, 17%, 25% | 34.1, 16%, 25% |
| 0.8 / 0.2, batches of 8, max 32 | 13.7 | 28 | 19% (4%) | 77% | 14.2, 20%, 77% | 16.8, 18%, 77% |
| 0.8 / 0.2, batches of 8, max 96 | 15.8 | 46 | 18% (3%) | 35% | 17.3, 18%, 35% | 23.7, 17%, 36% |
| 0.8 / 0.2, max 32 | 10.0 | 27 | 19% (4%) | 78% | 10.6, 20%, 78% | 13.9, 18%, 78% |
| 0.8 / 0.2, max 64 | 11.1 | 36 | 18% (4%) | 46% | 12.1, 19%, 46% | 17.4, 17%, 46% |
| 0.8 / 0.2, max 96 | 11.5 | 40 | 18% (3%) | 39% | 12.7, 19%, 39% | 18.8, 17%, 40% |
| ... undecided leans to accept | 11.5 | 40 | 21% (4%) | 34% | 12.7, 21%, 34% | 18.8, 19%, 35% |
| accept at 0.7 | 10.2 | 26 | 29% (9%) | 32% | 10.9, 30%, 32% | 14.5, 27%, 33% |
| accept at 0.9 | 12.6 | 56 | 9% (1%) | 54% | 14.4, 9%, 54% | 23.0, 9%, 54% |

Recommended rule, 95% interval from resampling tasks: rollouts 11.2–11.7, wrong accept 18%–19%, wrong edit 39%–39%. With the nonparametric fit instead: 11.2, 13%, 48%. It reaches 96 rollouts undecided or just deciding on 1.0% of all tasks and 8% of in-band ones.

## 3. Whole loop, band 0.15–0.35

Repository pool, at most 6 versions per task. **The edit models are assumptions.** Each cell: share of delivered tasks truly in band; share of tasks delivered; rollouts per good delivered task; and cost per good task if an edit costs as much as 8 (32) rollouts.

| rule | good edits (gain 1.0, noise 0.5) | typical edits (gain 0.7, noise 1.0) | poor edits (gain 0.4, noise 1.5) |
|---|---|---|---|
| fixed 4 | 44%; 82%; 44; 110 (308) | 39%; 74%; 59; 150 (422) | 35%; 58%; 90; 231 (654) |
| fixed 8 | 59%; 65%; 94; 167 (385) | 54%; 56%; 127; 228 (530) | 50%; 40%; 207; 373 (873) |
| fixed 16 | 67%; 90%; 93; 126 (225) | 64%; 80%; 128; 176 (321) | 60%; 58%; 214; 299 (552) |
| fixed 32 | 79%; 98%; 113; 131 (185) | 71%; 89%; 185; 219 (319) | 68%; 67%; 311; 371 (552) |
| fixed 64 | 87%; 99%; 194; 209 (254) | 80%; 89%; 316; 345 (430) | 78%; 66%; 556; 610 (771) |
| fixed 96 | 88%; 99%; 303; 320 (368) | 85%; 89%; 445; 471 (551) | 83%; 66%; 778; 829 (979) |
| 90% interval, max 96 | 86%; 92%; 199; 225 (301) | 84%; 80%; 234; 270 (381) | 83%; 56%; 292; 356 (548) |
| 0.8 / 0.2, batches of 8, max 32 | 84%; 51%; 256; 329 (549) | 82%; 39%; 334; 441 (761) | 80%; 24%; 506; 697 (1269) |
| 0.8 / 0.2, batches of 8, max 96 | 85%; 89%; 154; 182 (267) | 83%; 76%; 188; 229 (353) | 82%; 53%; 254; 325 (540) |
| 0.8 / 0.2, max 32 | 84%; 47%; 244; 326 (573) | 82%; 35%; 312; 432 (791) | 81%; 22%; 422; 623 (1227) |
| 0.8 / 0.2, max 64 | 84%; 80%; 141; 177 (288) | 82%; 67%; 168; 219 (374) | 81%; 45%; 223; 312 (578) |
| 0.8 / 0.2, max 96 | 84%; 83%; 140; 174 (275) | 82%; 72%; 164; 210 (349) | 80%; 49%; 215; 296 (538) |
| ... undecided leans to accept | 82%; 87%; 131; 163 (258) | 80%; 76%; 153; 197 (327) | 78%; 52%; 199; 273 (498) |
| accept at 0.7 | 73%; 90%; 100; 132 (228) | 72%; 80%; 118; 161 (291) | 70%; 57%; 162; 236 (461) |
| accept at 0.9 | 92%; 72%; 213; 254 (376) | 91%; 58%; 252; 310 (485) | 91%; 38%; 311; 410 (706) |
| recommended, pool-fitted prior on first version | 85%; 82%; 135; 170 (276) | 82%; 70%; 163; 214 (364) | 81%; 47%; 210; 295 (550) |

In-band share of accepted tasks by version (does error pile up?), recommended rule: good: first 83%, later 84%, sixth 85%; typical: first 83%, later 82%, sixth 83%; poor: first 83%, later 80%, sixth 80%.

### Decision table, band 0.15–0.35

Passes that end sampling; anything else means another batch (at the last row, everything outside accept is an edit).

| rollouts | make easier | accept | make harder |
|---|---|---|---|
| 4 | – | – | ≥ 3 |
| 8 | – | – | ≥ 4 |
| 12 | ≤ 0 | – | ≥ 6 |
| 16 | ≤ 0 | – | ≥ 8 |
| 20 | ≤ 1 | – | ≥ 9 |
| 24 | ≤ 1 | – | ≥ 11 |
| 28 | ≤ 2 | – | ≥ 12 |
| 32 | ≤ 2 | 7 to 8 | ≥ 14 |
| 36 | ≤ 3 | 8 to 9 | ≥ 15 |
| 40 | ≤ 3 | 8 to 11 | ≥ 17 |
| 44 | ≤ 4 | 9 to 12 | ≥ 18 |
| 48 | ≤ 4 | 9 to 13 | ≥ 20 |
| 52 | ≤ 5 | 10 to 15 | ≥ 21 |
| 56 | ≤ 5 | 11 to 16 | ≥ 23 |
| 60 | ≤ 6 | 11 to 17 | ≥ 24 |
| 64 | ≤ 6 | 12 to 18 | ≥ 26 |
| 68 | ≤ 7 | 13 to 20 | ≥ 27 |
| 72 | ≤ 7 | 13 to 21 | ≥ 29 |
| 76 | ≤ 8 | 14 to 22 | ≥ 30 |
| 80 | ≤ 8 | 15 to 24 | ≥ 32 |
| 84 | ≤ 9 | 15 to 25 | ≥ 33 |
| 88 | ≤ 9 | 16 to 26 | ≥ 35 |
| 92 | ≤ 10 | 17 to 28 | ≥ 36 |
| 96 | ≤ 16 | 17 to 29 | ≥ 30 |

## 2. One version of a task, band 0.25–0.75

Exact, repository pool. Wrong accept: share of accepted tasks outside the band (in brackets, by more than 0.05). Wrong edit: share of in-band tasks not accepted.

| rule | rollouts per task | rollouts, in-band tasks | wrong accept | wrong edit | KodCode pool: rollouts, wrong accept, wrong edit | flat pool: same |
|---|---|---|---|---|---|---|
| fixed 4 | 4.0 | 4 | 46% (36%) | 19% | 4.0, 47%, 19% | 4.0, 32%, 19% |
| fixed 8 | 8.0 | 8 | 34% (23%) | 17% | 8.0, 35%, 17% | 8.0, 25%, 17% |
| fixed 16 | 16.0 | 16 | 24% (13%) | 14% | 16.0, 24%, 14% | 16.0, 18%, 14% |
| fixed 32 | 32.0 | 32 | 17% (7%) | 11% | 32.0, 17%, 11% | 32.0, 13%, 10% |
| fixed 64 | 64.0 | 64 | 11% (3%) | 9% | 64.0, 11%, 9% | 64.0, 9%, 8% |
| fixed 96 | 96.0 | 96 | 9% (1%) | 7% | 96.0, 9%, 7% | 96.0, 7%, 6% |
| 90% interval, max 96 | 20.8 | 42 | 10% (2%) | 8% | 23.7, 10%, 8% | 39.8, 8%, 7% |
| 0.8 / 0.2, batches of 8, max 32 | 10.4 | 15 | 18% (9%) | 19% | 11.2, 18%, 19% | 14.7, 13%, 18% |
| 0.8 / 0.2, batches of 8, max 96 | 11.5 | 18 | 18% (9%) | 13% | 12.7, 18%, 13% | 18.5, 13%, 12% |
| 0.8 / 0.2, max 32 | 9.9 | 14 | 18% (9%) | 19% | 10.5, 18%, 19% | 13.5, 14%, 18% |
| 0.8 / 0.2, max 64 | 10.4 | 15 | 18% (9%) | 15% | 11.2, 18%, 15% | 15.2, 14%, 14% |
| 0.8 / 0.2, max 96 | 10.6 | 16 | 18% (9%) | 13% | 11.5, 18%, 14% | 16.0, 14%, 13% |
| ... undecided leans to accept | 10.6 | 16 | 19% (9%) | 12% | 11.5, 19%, 12% | 16.0, 14%, 12% |
| accept at 0.7 | 9.4 | 11 | 25% (14%) | 11% | 9.9, 25%, 11% | 11.9, 19%, 10% |
| accept at 0.9 | 12.4 | 25 | 10% (3%) | 19% | 13.9, 10%, 19% | 22.3, 8%, 18% |

Recommended rule, 95% interval from resampling tasks: rollouts 10.6–10.7, wrong accept 18%–18%, wrong edit 13%–14%. With the nonparametric fit instead: 10.6, 15%, 17%. It reaches 96 rollouts undecided or just deciding on 0.5% of all tasks and 2% of in-band ones.

## 3. Whole loop, band 0.25–0.75

Repository pool, at most 6 versions per task. **The edit models are assumptions.** Each cell: share of delivered tasks truly in band; share of tasks delivered; rollouts per good delivered task; and cost per good task if an edit costs as much as 8 (32) rollouts.

| rule | good edits (gain 1.0, noise 0.5) | typical edits (gain 0.7, noise 1.0) | poor edits (gain 0.4, noise 1.5) |
|---|---|---|---|
| fixed 4 | 59%; 100%; 17; 36 (95) | 52%; 99%; 22; 49 (133) | 46%; 90%; 31; 75 (206) |
| fixed 8 | 67%; 100%; 30; 47 (100) | 67%; 99%; 35; 57 (124) | 61%; 87%; 52; 90 (202) |
| fixed 16 | 81%; 100%; 45; 57 (95) | 78%; 99%; 58; 77 (133) | 74%; 87%; 89; 120 (216) |
| fixed 32 | 94%; 100%; 70; 78 (105) | 85%; 99%; 102; 118 (165) | 82%; 88%; 157; 185 (270) |
| fixed 64 | 96%; 100%; 131; 140 (164) | 90%; 99%; 181; 195 (236) | 88%; 88%; 291; 317 (394) |
| fixed 96 | 95%; 100%; 205; 214 (240) | 92%; 100%; 257; 270 (308) | 90%; 88%; 418; 443 (517) |
| 90% interval, max 96 | 91%; 100%; 96; 108 (147) | 91%; 99%; 108; 125 (178) | 90%; 83%; 143; 173 (262) |
| 0.8 / 0.2, batches of 8, max 32 | 85%; 99%; 43; 59 (107) | 84%; 97%; 51; 72 (134) | 80%; 81%; 74; 109 (216) |
| 0.8 / 0.2, batches of 8, max 96 | 85%; 100%; 51; 66 (112) | 84%; 98%; 58; 78 (137) | 80%; 83%; 81; 115 (215) |
| 0.8 / 0.2, max 32 | 84%; 99%; 40; 56 (104) | 84%; 97%; 47; 68 (130) | 80%; 81%; 68; 104 (210) |
| 0.8 / 0.2, max 64 | 84%; 100%; 44; 59 (106) | 84%; 98%; 50; 70 (131) | 80%; 82%; 71; 105 (208) |
| 0.8 / 0.2, max 96 | 83%; 100%; 45; 61 (107) | 83%; 98%; 52; 72 (132) | 80%; 83%; 73; 107 (208) |
| ... undecided leans to accept | 83%; 100%; 45; 61 (107) | 82%; 98%; 52; 71 (131) | 79%; 83%; 72; 106 (206) |
| accept at 0.7 | 76%; 100%; 37; 53 (100) | 76%; 99%; 42; 63 (123) | 72%; 86%; 62; 96 (198) |
| accept at 0.9 | 92%; 99%; 60; 75 (122) | 92%; 97%; 69; 89 (151) | 89%; 77%; 94; 129 (235) |
| recommended, pool-fitted prior on first version | 89%; 100%; 39; 55 (104) | 84%; 98%; 49; 71 (137) | 81%; 81%; 70; 106 (213) |

In-band share of accepted tasks by version (does error pile up?), recommended rule: good: first 81%, later 84%, sixth 91%; typical: first 81%, later 84%, sixth 89%; poor: first 81%, later 79%, sixth 81%.

### Decision table, band 0.25–0.75

Passes that end sampling; anything else means another batch (at the last row, everything outside accept is an edit).

| rollouts | make easier | accept | make harder |
|---|---|---|---|
| 4 | – | – | – |
| 8 | ≤ 0 | 3 to 5 | ≥ 8 |
| 12 | ≤ 1 | 5 to 7 | ≥ 11 |
| 16 | ≤ 2 | 6 to 10 | ≥ 14 |
| 20 | ≤ 3 | 7 to 13 | ≥ 17 |
| 24 | ≤ 3 | 8 to 16 | ≥ 21 |
| 28 | ≤ 4 | 9 to 19 | ≥ 24 |
| 32 | ≤ 5 | 10 to 22 | ≥ 27 |
| 36 | ≤ 6 | 11 to 25 | ≥ 30 |
| 40 | ≤ 7 | 13 to 27 | ≥ 33 |
| 44 | ≤ 8 | 14 to 30 | ≥ 36 |
| 48 | ≤ 9 | 15 to 33 | ≥ 39 |
| 52 | ≤ 10 | 16 to 36 | ≥ 42 |
| 56 | ≤ 10 | 17 to 39 | ≥ 46 |
| 60 | ≤ 11 | 18 to 42 | ≥ 49 |
| 64 | ≤ 12 | 19 to 45 | ≥ 52 |
| 68 | ≤ 13 | 20 to 48 | ≥ 55 |
| 72 | ≤ 14 | 21 to 51 | ≥ 58 |
| 76 | ≤ 15 | 22 to 54 | ≥ 61 |
| 80 | ≤ 16 | 24 to 56 | ≥ 64 |
| 84 | ≤ 17 | 25 to 59 | ≥ 67 |
| 88 | ≤ 18 | 26 to 62 | ≥ 70 |
| 92 | ≤ 19 | 27 to 65 | ≥ 73 |
| 96 | ≤ 27 | 28 to 68 | ≥ 69 |

## 4. Check against real rollouts

The rule runs on a task's real rollouts in random order, capped low so that some are left over, and accepts at the cap if P(in band) is at least 0.5. The prediction comes from pass rates fitted on other tasks. Held-back p(1−p) is unbiased.

| pool | band | tasks | rollouts: predicted | real | accepted: predicted | real | pass rate of accepted: predicted | held-back | p(1−p) of accepted: predicted | held-back |
|---|---|---|---|---|---|---|---|---|---|---|
| repository, ≥ 16 rollouts, max 12 | 0.15–0.35 | 629 | 8.23 | 8.051 [7.754, 8.348] | 0.046 | 0.042 [0.031, 0.054] | 0.222 | 0.202 [0.159, 0.253] | 0.158 | 0.137 [0.106, 0.165] |
| repository, ≥ 16 rollouts, max 12 | 0.25–0.75 | 629 | 8.68 | 8.720 [8.633, 8.806] | 0.144 | 0.138 [0.114, 0.162] | 0.516 | 0.556 [0.515, 0.599] | 0.206 | 0.203 [0.191, 0.214] |
| KodCode, max 4 | 0.25–0.75 | 1500 | 4.00 | 4.000 [4.000, 4.000] | 0.245 | 0.258 [0.239, 0.277] | 0.505 | 0.500 [0.476, 0.525] | 0.173 | 0.179 [0.169, 0.188] |
