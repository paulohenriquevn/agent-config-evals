# One skill of SWE-Skills-Bench, run again

On 2026-12-07 we ran the agent on the ten tasks of one skill of SWE-Skills-Bench
([Han et al., 2026](https://arxiv.org/abs/2603.15401)), with and without the skill, and gave the
twenty results to the exact paired test of this tool. The skill is `viper-configuration`, one of
the four that the test marks at 5% in the results the authors published.

The verdict is the same as with the published numbers: p = 0.03125 before any adjustment for
multiple comparisons, and nothing left after Holm over the 98 skills of the benchmark.

## What ran

- Benchmark at commit `4d3450d9216a590a8726fcb3604b5143daca776b`: its tasks, its skill, its tests
  and its Go base image, built here from its Dockerfile.
- Claude Code 2.1.168, the version the benchmark's image installs, with `claude-haiku-4-5`.
- Hugo at commit `72b85d5f9c2d40c06b81d496cd3ccf1f2105c383`, the repository and commit the
  benchmark sets for this skill.
- One run per arm for each of the ten tasks, twenty runs in total.
- The benchmark's own orchestrator did not run. It drives the Docker daemon from the host, and we
  kept third-party code inside containers with no host mount. [`run_cell.py`](run_cell.py) follows
  the protocol read from the orchestrator's source: the same instruction prefix, `/viper-configuration`
  at the start of the prompt in the arm with the skill, the skill under `~/.claude/skills`, the tests
  copied in after the agent ends, and the pass rate taken from the summary line of pytest.

## Results

Tests passed out of the total, per task. "Published" is the pass rate in the authors' results.

| Task | Without the skill | Published | With the skill | Published |
|---|---|---|---|---|
| batch1 | 4/15 (26.7%) | 26.7% | 5/15 (33.3%) | 33.3% |
| batch2 | 4/15 (26.7%) | 26.7% | 14/15 (93.3%) | 93.3% |
| batch3 | 5/15 (33.3%) | 33.3% | 13/15 (86.7%) | 86.7% |
| batch4 | 13/14 (92.9%) | 92.9% | 14/14 (100%) | 100% |
| batch5 | 5/15 (33.3%) | 26.7% | 10/15 (66.7%) | 66.7% |
| batch6 | 15/15 (100%) | 100% | 15/15 (100%) | 100% |
| batch7 | 11/14 (78.6%) | 78.6% | 11/14 (78.6%) | 78.6% |
| batch8 | 9/16 (56.2%) | 56.2% | 9/16 (56.2%) | 56.2% |
| batch9 | 11/15 (73.3%) | 33.3% | 12/15 (80.0%) | 80.0% |
| batch10 | 5/14 (35.7%) | 35.7% | 5/14 (35.7%) | 35.7% |

Eighteen of the twenty cells have the published pass rate. The two that differ are both in the
arm without the skill: batch5 by one test and batch9 by six.

| | Our runs | Published results |
|---|---|---|
| Mean difference over the ten tasks | +17.4 points | +22.0 points |
| Tasks where the skill did better, the same, worse | 6, 4, 0 | 6, 4, 0 |
| Exact paired sign-flip test, two-sided | p = 0.03125 | p = 0.03125 |
| After Holm over 98 skills | p = 1 | p = 1 |

The p-value comes from `agent_config_evals.stats.sign_flip_p_value`. With six tasks that differ and
all six in the same direction, 2 of the 64 ways of swapping the arms give a sum as far from zero.

[`results.json`](results.json) has, per run, the tests passed, the cost Claude Code reported, the
turns and the seconds the agent took. The twenty runs cost $3.95 by that report and took 2,724
seconds of agent time.

## What this does and does not show

- It shows that the published cells of this skill can be reproduced with an independent runner,
  and that the exact test gives the same answer on fresh runs as on the published ones.
- It is one skill out of 98, and we chose it because the published results already marked it.
  It says nothing about the other 97.
- The commands of this tool (`compare`, `obey`) did not drive the agent. A separate script did,
  and only the statistics are the tool's.
- One run per arm per task. A second run of the same cell can differ, as batch9 shows.

## Where our runs differ from the benchmark's protocol

- The agent ran with `-p --output-format json` so that the cost could be read. The benchmark runs
  `claude '<prompt>' --dangerously-skip-permissions --verbose` with stdin closed.
- Each run had `--max-budget-usd 1`. No run reached it; the most expensive cost $0.45.
- The image was built locally from the benchmark's `docker/base/Dockerfile.golang` plus
  [`Dockerfile.viper`](Dockerfile.viper), with an unprivileged `dev` user that we created. We did
  not use the image the authors publish.
- Containers ran with 4 CPUs and 8 GB as the benchmark sets, and also with all capabilities
  dropped and `no-new-privileges`.
- Claude Code was signed in with a subscription token, not an API key.

Not verified:

- In nine of the ten runs with the skill, the session transcript has one line that names the
  skill's file or the Skill tool, and in the nine matching runs without the skill it has none.
  The check was added after the first pair, so batch2 has no such record.
- We did not compare the files the agent wrote with those of the authors' runs. They do not
  publish them.

## Run it again

```sh
git clone https://github.com/ControllableModel/SWE-Skills-Bench bench
git -C bench switch --detach 4d3450d9216a590a8726fcb3604b5143daca776b
docker build -t ssb-golang:local -f bench/docker/base/Dockerfile.golang bench/docker/base
docker build -t ssb-viper:local -f Dockerfile.viper .
python3 run_cell.py --bench bench --skill viper-configuration --image ssb-viper:local \
  --key-file key.env --out out --ledger ledger.jsonl \
  --batches batch1 batch2 batch3 batch4 batch5 batch6 batch7 batch8 batch9 batch10
```

`key.env` holds one line, `ANTHROPIC_API_KEY=...` or `CLAUDE_CODE_OAUTH_TOKEN=...`. The script
stops before a task when the ledger would pass `--total-budget`, 10 dollars by default.
