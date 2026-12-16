# Results

Nine reported runs across three benchmarks (`original`, `agentic-round-robin`, and the main
multi-component `agentic`) together with their held-out `D_test` evaluations.

Each run folder under `<benchmark>/{original,agentic,agentic-round-robin}/` contains the
lightweight artifacts needed to inspect the search without the raw rollout logs:

- `settings.json`: exact hyperparameters for the run.
- `state.json`: final candidate pool, stop reason, and selected candidate.
- `mutations.jsonl`: one JSON record per step (parent, edited component(s), minibatches, scores,
  verdict, rollouts, and reflection spend).
- `candidates/<id>.json`: full prompt dictionary of every accepted candidate (and seed `c0`).
- `MEMORY.md` (agentic runs): the reflection agent's accumulated memory at the end of the run.
- `spend.json`: API calls, token counts, and USD cost by role and in total (search only).

`<benchmark>/test.json` stores the held-out `D_test` scores for `c0`, `original`, `agentic`, and
`agentic_round_robin`, plus paired 95% bootstrap confidence intervals. `<benchmark>/scores.jsonl` lists the four scores in
test split order, with `null` for an unscored instance. All gains use the same published seed scores.

## Definitions

- **Test score**: mean score on held-out `D_test` (300 instances, one rollout per instance).
  - *TutorBench*: weighted rubric rating judged by an LLM (weight of satisfied criteria divided by
    total positive weight, floored at 0).
  - *IFBench*: average of AllenAI's prompt-level strict and loose instruction-following checks
    (`test.json` also includes all four official prompt/instruction strict/loose metrics).
  - *HoVer*: GEPA's all-found metric (1 if all gold Wikipedia titles for the claim are retrieved
    across the 3 hops, 0 otherwise).
- **Gain vs seed**: pick's `D_test` score minus `c0`'s on paired scored instances.
- **GEPAgent minus original / round-robin**: paired difference on `D_test` over instances scored by
  both variants.
- **95% CI**: paired bootstrap confidence interval (10,000 resamples, seed `20261210`). An interval
  strictly above 0 indicates a statistically significant gain.
- **Rollouts**: task rollouts executed during search (`D_test` excluded).
- **Search cost**: API spend during search from `spend.json` (`D_test` excluded).

## Component selection

The December 16 reruns use disjoint reflection and acceptance minibatches and select the highest
mean on the Pareto set without rescoring, just like the main runs. Only the component selection
setting changes on IFBench and HoVer. On TutorBench, round-robin also samples from the selected
prompt's group, while self-selection samples across groups.

Self-selection used fewer rollouts and cost less on IFBench and HoVer. Round-robin used fewer
rollouts and cost less on TutorBench. **None of the three paired score differences is significant
at the 95% level.** The lower bound on HoVer is exactly zero. These intervals reflect test sampling
for the selected prompts, with only one search per configuration.

## TutorBench

300 test instances (all 300 scored for every variant).

| | Seed (`c0`) | Original GEPA | GEPAgent (round-robin) | GEPAgent |
| --- | --- | --- | --- | --- |
| Test score | 0.417 | 0.512 | **0.578** | 0.571 |
| Gain vs seed (95% CI) | — | +0.095 [+0.072, +0.119] | **+0.161 [+0.138, +0.184]** | +0.154 [+0.131, +0.177] |
| GEPAgent minus original (95% CI) | — | — | — | **+0.059 [+0.038, +0.079]** |
| GEPAgent minus round-robin (95% CI) | — | — | — | -0.007 [-0.028, +0.014] |
| Steps (accepted) | — | 79 (70) | 24 (14) | 30 (14) |
| Search rollouts | — | 5,040 | **2,365** | 3,015 (-40% vs original) |
| Search cost | — | $27.66 | **$11.53** | $13.87 (-50% vs original) |
| Stopped by | — | rollout budget | 10 stalled steps | 10 stalled steps |
| Pick | `c0` | `m51` | `m14` | `m20` |

## IFBench

Of 300 test instances, the seed scored 300, original GEPA and self-selection each scored 299,
and round-robin scored 297. Self-selection and original GEPA share 298 scored instances.
Self-selection and round-robin share 297, so the paired difference (+0.029) differs from the
difference of the displayed means (+0.024).

| | Seed (`c0`) | Original GEPA | GEPAgent (round-robin) | GEPAgent |
| --- | --- | --- | --- | --- |
| Test score | 0.627 | 0.656 | 0.673 | **0.697** |
| Gain vs seed (95% CI) | — | +0.027 [-0.022, +0.075] | +0.040 [-0.008, +0.089] | **+0.069 [+0.018, +0.120]** |
| GEPAgent minus original (95% CI) | — | — | — | +0.042 [-0.010, +0.094] |
| GEPAgent minus round-robin (95% CI) | — | — | — | +0.029 [-0.019, +0.076] |
| Steps (accepted) | — | 15 (10) | 12 (2) | 11 (1) |
| Search rollouts | — | 3,900 | 2,327 | **1,888** (-52% vs original) |
| Search cost | — | $6.79 | $4.72 | **$4.01** (-41% vs original) |
| Stopped by | — | rollout budget | 10 stalled steps | 10 stalled steps |
| Pick | `c0` | `m4` | `m2` | `m1` |

## HoVer

300 test instances (all 300 scored for every variant).

| | Seed (`c0`) | Original GEPA | GEPAgent (round-robin) | GEPAgent |
| --- | --- | --- | --- | --- |
| Test score | 0.577 | 0.673 | 0.763 | **0.810** |
| Gain vs seed (95% CI) | — | +0.097 [+0.047, +0.147] | +0.187 [+0.137, +0.240] | **+0.233 [+0.180, +0.290]** |
| GEPAgent minus original (95% CI) | — | — | — | **+0.137 [+0.087, +0.190]** |
| GEPAgent minus round-robin (95% CI) | — | — | — | +0.047 [0.000, +0.093] |
| Steps (accepted) | — | 28 (19) | 23 (2) | 15 (2) |
| Search rollouts | — | 7,120 | 3,660 | **2,690** (-62% vs original) |
| Search cost | — | $7.78 | $5.80 | **$5.22** (-33% vs original) |
| Stopped by | — | rollout budget | 10 stalled steps | 10 stalled steps |
| Pick | `c0` | `m23` | `m13` | `m5` |

## Full run archives

`runs-archive/<benchmark>-runs.tar.xz` contains the complete run logs for all three variants:

- `original/`: Original GEPA full rollouts, reflection transcripts, and spend log.
- `agentic/`: Main multi-component GEPAgent full rollouts, reflection transcripts, memory history,
  and spend log.
- `agentic-round-robin/`: Round-robin ablation full rollouts, transcripts, memory history, and
  spend log.
- `test/` and `test-agentic/` retain the original test logs, including cached evaluations
  of other candidates. Use `scores.jsonl` in the benchmark results directory for the reported picks.
- `test-round-robin/` contains the new test rollouts, separate test spend and raw evaluation
  of the pick against a fresh seed run. The common-seed comparison in the tables uses the
  benchmark-level `test.json`.

To inspect an archived run with the CLI, unpack the archive and place a variant folder under
`runs/<benchmark>/<name>/` (or `$GEPAGENT_HOME/runs/<benchmark>/<name>/`), then run:

```bash
uv run gepagent report <benchmark> <name>
```
