# Results

The four reported runs and their test scores. Each run folder holds what is needed to read the
search, without the raw rollouts and transcripts:

- `settings.json`: the run's settings (the benchmark's preset for that variant).
- `state.json`: the final pool, the stop reason and the pick.
- `mutations.jsonl`: one line per mutation: parent, component, minibatches, scores, decision,
  cost.
- `candidates/<id>.json`: every candidate's prompts.
- `MEMORY.md` (agentic runs only): the reflection agent's memory at the end of the run.
- `spend.json`: model calls, tokens and US dollars, by role (task, judge, reflection) and in all.

`<benchmark>/test.json` holds the test scores of the seed prompt (`c0`) and of each run's pick.

## Definitions

- **Test score**: the mean score of a prompt on the held-out test split (D_test), one rollout per
  instance. TutorBench uses its paper's weighted rubric rating: a judge model checks each rubric
  criterion, and the score is the weight of the criteria handled well over the total positive
  weight, floored at 0. IFBench gives 1 when the answer follows every instruction of the prompt
  and 0 otherwise, averaged over AllenAI's strict and loose checks. `test.json` also reports the
  four official IFBench measures (prompt and instruction level, strict and loose).
- **Gain**: the pick's test score minus the seed's, on the same instances.
- **95% interval**: a paired bootstrap over the test instances (seed 20261210). An interval that
  does not include 0 means the gain is unlikely to be noise.
- **Rollouts**: runs of the task on one instance with one prompt during the search, test
  rollouts excluded.
- **Search cost**: the dollars spent during the search, from `spend.json`, test excluded.

## TutorBench

300 test instances.

| | Seed | Original GEPA | GEPAgent |
| --- | --- | --- | --- |
| Test score | 0.417 | 0.512 | 0.563 |
| Gain (95% interval) | | +0.095 (0.072 to 0.119) | +0.146 (0.124 to 0.169) |
| Mutations | | 79 | 17 |
| Rollouts | | 5,040 | 2,110 |
| Search cost | | $27.66 | $9.56 |
| Stopped by | | rollout budget | 10 mutations with no new best |
| Pick | | m51 | m7 |

GEPAgent's rollouts and cost include the final rescoring of its top three candidates on D_pareto
(325 rollouts, $0.54); without it they are 1,785 rollouts and $9.02.

## IFBench

300 test instances. One instance gave no score for the seed and the original pick, so those two
are means over 299.

| | Seed | Original GEPA | GEPAgent |
| --- | --- | --- | --- |
| Test score | 0.629 | 0.656 | 0.657 |
| Gain (95% interval) | | +0.027 (-0.022 to 0.076) | +0.030 (-0.017 to 0.079) |
| Mutations | | 15 | 14 |
| Rollouts | | 3,900 | 2,580 |
| Search cost | | $6.79 | $5.09 |
| Stopped by | | rollout budget | 10 mutations with no new best |
| Pick | | m4 | m4 |

## Full run folders

`runs-archive/<benchmark>-runs.tar.xz` holds the full run folders: every rollout, every
reflection transcript, the spend logs, and the test rollouts with `test.json`. To read one with
the CLI, unpack it and move a variant's folder to `runs/<benchmark>/<name>/` under `GEPAGENT_HOME`;
`gepagent report <benchmark> <name>` then prints the same summary.
