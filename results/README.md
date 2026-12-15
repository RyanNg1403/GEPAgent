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
`agentic_round_robin`, plus paired 95% bootstrap confidence intervals.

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

## TutorBench

300 test instances (all 300 scored for every variant).

| | Seed (`c0`) | Original GEPA | GEPAgent (round-robin) | GEPAgent |
| --- | --- | --- | --- | --- |
| Test score | 0.417 | 0.512 | 0.563 | **0.571** |
| Gain vs seed (95% CI) | — | +0.095 [+0.072, +0.119] | +0.146 [+0.124, +0.169] | **+0.154 [+0.131, +0.177]** |
| GEPAgent minus original (95% CI) | — | — | — | **+0.059 [+0.038, +0.079]** |
| GEPAgent minus round-robin (95% CI) | — | — | — | +0.008 [-0.012, +0.026] |
| Steps (accepted) | — | 79 (70) | 17 (11) | 30 (14) |
| Search rollouts | — | 5,040 | 2,110\* | **3,015** (-40% vs original) |
| Search cost | — | $27.66 | $9.56\* | **$13.87** (-50% vs original) |
| Stopped by | — | rollout budget | 10 stalled steps | 10 stalled steps |
| Pick | `c0` | `m51` | `m7` | `m20` |

\* The archived `agentic-round-robin` run predates the removal of post-search top-3 rescoring and
includes 325 rescoring rollouts ($0.54); without rescoring it used 1,785 rollouts ($9.02). Post-search
rescoring has been removed from GEPAgent; the main `agentic` run picks `m20` directly by highest
`D_pareto` mean.

## IFBench

300 test instances (`c0` and round-robin: 300 scored; original and `agentic`: 299 scored; paired
`agentic` minus original uses 298 common instances; `agentic` minus round-robin uses 299).

| | Seed (`c0`) | Original GEPA | GEPAgent (round-robin) | GEPAgent |
| --- | --- | --- | --- | --- |
| Test score | 0.627 | 0.656 | 0.657 | **0.697** |
| Gain vs seed (95% CI) | — | +0.027 [-0.022, +0.075] | +0.030 [-0.017, +0.078] | **+0.069 [+0.018, +0.120]** |
| GEPAgent minus original (95% CI) | — | — | — | +0.042 [-0.010, +0.094] |
| GEPAgent minus round-robin (95% CI) | — | — | — | +0.038 [-0.012, +0.087] |
| Steps (accepted) | — | 15 (10) | 14 (2) | 11 (1) |
| Search rollouts | — | 3,900 | 2,580 | **1,888** (-52% vs original) |
| Search cost | — | $6.79 | $5.09 | **$4.01** (-41% vs original) |
| Stopped by | — | rollout budget | 10 stalled steps | 10 stalled steps |
| Pick | `c0` | `m4` | `m4` | `m1` |

## HoVer

300 test instances (all 300 scored for every variant).

| | Seed (`c0`) | Original GEPA | GEPAgent (round-robin) | GEPAgent |
| --- | --- | --- | --- | --- |
| Test score | 0.577 | 0.673 | 0.757 | **0.810** |
| Gain vs seed (95% CI) | — | +0.097 [+0.047, +0.147] | +0.180 [+0.137, +0.227] | **+0.233 [+0.180, +0.290]** |
| GEPAgent minus original (95% CI) | — | — | — | **+0.137 [+0.087, +0.190]** |
| GEPAgent minus round-robin (95% CI) | — | — | — | **+0.053 [+0.010, +0.100]** |
| Steps (accepted) | — | 28 (19) | 18 (3) | 15 (2) |
| Search rollouts | — | 7,120 | 3,356 | **2,690** (-62% vs original) |
| Search cost | — | $7.78 | $5.69 | **$5.22** (-33% vs original) |
| Stopped by | — | rollout budget | 10 stalled steps | 10 stalled steps |
| Pick | `c0` | `m23` | `m8` | `m5` |

## Full run archives

`runs-archive/<benchmark>-runs.tar.xz` contains the complete run logs for all three variants:

- `original/`: Original GEPA full rollouts, reflection transcripts, and spend log.
- `agentic/`: Main multi-component GEPAgent full rollouts, reflection transcripts, memory history,
  and spend log.
- `agentic-round-robin/`: Round-robin ablation full rollouts, transcripts, memory history, and
  spend log.
- `test/` and `test-agentic/`: Held-out `D_test` rollouts, spend logs, and summaries.

To inspect an archived run with the CLI, unpack the archive and place a variant folder under
`runs/<benchmark>/<name>/` (or `$GEPAGENT_HOME/runs/<benchmark>/<name>/`), then run:

```bash
uv run gepagent report <benchmark> <name>
```
