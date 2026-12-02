# skill-evals

Create [Claude Code skills](https://docs.claude.com/en/docs/claude-code/skills) with evals from the first file, then measure two things: whether the skill fires on the requests it is meant for, and whether the answers get better when it does.

Each eval runs the real `claude` CLI in headless mode, in a fresh temporary directory, with the skill installed as a project skill or left out. Your own skills in `~/.claude/skills` stay out of the session (`--setting-sources project`), so a result reflects the skill under test.

Status: pre-1.0. The four commands below work and are tested; the file format may still change.

## Install

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/) and the `claude` CLI, logged in.

```sh
git clone https://github.com/paulohenriquevn/skill-evals
cd skill-evals
uv sync
```

## Create a skill

```sh
uv run skill-evals new release-notes --description "Use when the user asks to draft release notes from merged pull requests."
```

This writes:

```
release-notes/
  SKILL.md                         # name and description in the frontmatter
  evals/
    triggers.yaml                  # prompts that should fire the skill, and close ones that should not
    cases/example/case.yaml        # a task plus checks on the final answer
```

Replace the TODOs, then check the files:

```sh
uv run skill-evals validate release-notes
```

`validate` exits with 1 and names the file and field for each problem: a missing `name`, a name that does not match the directory, a `triggers.yaml` without both a positive and a negative case, a case without a prompt, an unknown check type or a regex that does not compile.

## Measure when it fires

`triggers.yaml` is a list of prompts:

```yaml
- prompt: "What is the zebra-77 status code?"
  should_trigger: true
- prompt: "What does HTTP status code 404 mean?"
  should_trigger: false
```

```sh
uv run skill-evals triggers examples/zebra-probe -n 2 --model haiku
```

On the bundled example, on 2026-12-02 with Claude Code 2.1.325:

```
  [fire] 2/2 fired  What is the zebra-77 status code?
  [fire] 2/2 fired  Tell me what zebra-77 means for the example service.
  [skip] 0/2 fired  How many stripes does a zebra have?
  [skip] 0/2 fired  What does HTTP status code 404 mean?
precision 100%  recall 100%  errors 0  cost $0.0149
```

A run counts as fired when the stream shows a `Skill` tool call with this skill's name. A run that errors or times out is reported as an error and left out of precision and recall.

## Measure whether it helps

A case is a prompt and the checks its final answer must pass:

```yaml
prompt: "What is the zebra-77 status code?"
checks:
  - contains: "ZEBRA-OK-4419"
  - rubric: "The answer gives the code ZEBRA-OK-4419 and says the service is healthy."
```

Check types: `contains`, `not_contains`, `regex`, `not_regex` and `rubric`. A `rubric` is graded by Claude through the same CLI, with no skill and no tools. A judge reply that is not `{"pass": bool, "reason": str}` is reported as a judge error, never as a pass.

```sh
uv run skill-evals compare examples/zebra-probe -n 3 --model haiku
```

```
  with_skill     pass 100% (3/3), errors 0
  without_skill  pass 0% (0/3), errors 0
difference +100%  95% interval [+100%, +100%]
cost $0.0230
```

`compare` runs every case `-n` times with the skill and `-n` times without it, and reports the pass-rate difference with a percentile bootstrap interval (`--seed` makes it reproducible). With a handful of runs the interval is wide or, as above, degenerate; it tells you how much the runs agreed, not how the skill behaves on prompts you did not write. `--no-baseline` runs only the arm with the skill.

Each command writes a JSON report under `runs/<timestamp>-<command>/`, with every run's final answer, check results and cost.

## Safety and cost

Every run uses your Claude Code login and spends your usage or credit. Bash, Write, Edit, NotebookEdit, WebFetch and WebSearch are blocked by default, because without that the agent can read and run things outside the temporary directory. `--allow-tools Bash` unblocks one when a skill needs it. The skill's `evals/` directory is not copied into the run, so the agent cannot read the expected answers.

`--max-budget-usd` caps each `claude` run and `--timeout` stops a run that hangs. Reports include the total cost, judge calls included.

## Tests

```sh
uv run pytest -m "not live"                    # no network, no claude needed
SKILL_EVALS_LIVE=1 uv run pytest -m live       # one real run with and without the example skill
```

## Limits

- Runs are sequential.
- Trigger rates depend on the model and on the other skills Claude Code ships with, which stay visible even with `--setting-sources project`. Record the model and the CLI version with your results.
- The judge is a single Claude call per check, not calibrated against human grades.

## License

Apache-2.0
