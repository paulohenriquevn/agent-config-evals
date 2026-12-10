<p align="center"><img src="docs/banner.png" width="100%" alt="agent-config-evals: is your Claude Code configuration followed, and does it help?"></p>

# agent-config-evals

Most public software engineering skills for coding agents change nothing measurable. SWE-Skills-Bench tested 98 of them and found that "92 of 98 skills have no statistically significant effect" ([Han et al., 2026](https://arxiv.org/abs/2603.15401)). agent-config-evals tells you which kind yours is before you ship it.

It runs the real `claude` CLI headless, once with your [Claude Code skill](https://docs.claude.com/en/docs/claude-code/skills) installed and once without, and answers two questions with numbers: does the skill fire on the requests it is meant for, and are the answers better when it does? Each run starts in a fresh temporary directory, and your own skills in `~/.claude/skills` stay out of the session (`--setting-sources project`), so a result reflects the skill under test.

The same method covers the rest of an agent configuration. For a `CLAUDE.md`, an `AGENTS.md`, a rule or a subagent it measures whether the file is followed and whether the behaviour depends on it (`obey`), whether a prompt reaches the subagent or the rule written for it (`route`), and what the whole configuration loads in every session (`lint --config`). The project was called `skill-evals` until 0.8.1.

## What it found on 22 real skills

We pointed it at a private collection of 22 skills used every day for code review, releases, testing and writing, on 2026-12-02 and 2026-12-03 with Claude Code 2.1.325. Each skill ran with the other 21 installed next to it, so it had to win its prompts against real neighbours. The skills are not public, so read this as one team's measurements and not as a benchmark.

**No skill took another's prompts, and two missed most of their own.** Precision was 100% for all 22. On Claude Opus 5.5, `humanize-writing` fired on 13% of the prompts written for it and `anti-ai-slop-writing` on 33%. In daily use a `CLAUDE.md` tells the agent to run both, which the description alone could not do; `--memory` now puts that file into every run.

**The held-out test set stopped an overfit description.** `optimize` took `humanize-writing` from 7 to 12 correct out of 12 dev prompts. On 8 prompts the search never saw, the new description got 4 right and the original 5, so the original stayed.

**Two of eleven skills showed a gain the interval could not explain away:**

| Skill | Model | With skill | Without | Difference, 95% interval | Verdict |
|---|---|---|---|---|---|
| `pr-audit` | Opus 5.5 | 92% (11/12) | 33% (4/12) | +58% [+8, +100] | helps |
| `adversarial-verification` | Fable 5.2 | 100% (18/18) | 44% (8/18) | +56% [+22, +89] | helps |
| `adversarial-verification` | Opus 5.5 | 83% (15/18) | 56% (10/18) | +28% [-6, +67] | no clear difference |
| `release-cut` | Fable 5.2 | 100% (14/14) | 71% (10/14) | +29% [+0, +57] | no clear difference |
| `purposeful-testing` | Fable 5.2 | 100% (14/14) | 86% (12/14) | +14% [+0, +43] | no clear difference |
| `verification-planning` | Fable 5.2 | 100% (14/14) | 86% (12/14) | +14% [+0, +43] | no clear difference |
| `plan` | Fable 5.2 | 90% (9/10) | 80% (8/10) | +10% [-20, +40] | no clear difference |
| `build`, `review`, `triage`, `design-principles` | Fable 5.2 | 100% | 100% | +0% | no clear difference |
| `fact-check-claims` | Fable 5.2 | 50% | 50% | +0% | no clear difference |

Four skills tied at 100%: the model already did those tasks without them. The same skill helped on one model and not on another, which is why every report records the model it ran on. `third-party-skill-vetting` is left out because its case needed Bash, which the run blocked. The whole study, reruns included, cost $322.54 of Claude usage, summed from the `cost_usd` of its reports.

## Why the numbers hold up

- The verdict comes from a paired bootstrap over cases, and `helps` needs the whole 95% interval above zero. An inconclusive result exits with 3, never 0, so CI cannot read it as a pass.
- The interval is checked against simulated experiments in the test suite. On 2026-12-06, with 3 to 20 cases of 3 runs each, it held the true difference in 95% to 99% of 300 experiments per design.
- With one or two runs per case the interval is too narrow, so the verdict comes from an exact paired sign-flip test over the cases. It needs 6 cases that differ between the arms, or more, to say anything.
- When `obey` judges several files in one run, a verdict has to survive Holm's adjustment across them, so one false verdict stays about as unlikely with ten files as with one.
- The pairwise judge sees both answers blind and judges every pair twice with the positions swapped; a win that flips with the order is a tie.
- `validate` tests each check against answers you already know are right or wrong, with no model call, so a check that can never fail is caught before you pay for a run.
- A held-out test split, with a count of how often you have looked at it, keeps tuning honest.
- The tool checks itself: 1,210 tests on Python 3.11 and 3.14, and mutation testing in which the tests caught 99.4% of 12,535 deliberate bugs.

Status: pre-1.0. The commands below work and are tested; the file format may still change.

## Install

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/) and the `claude` CLI, logged in.

```sh
git clone https://github.com/paulohenriquevn/agent-config-evals
cd agent-config-evals
uv sync
```

## Create a skill

```sh
uv run agent-config-evals new release-notes --description "Use when the user asks to draft release notes from merged pull requests."
```

This writes:

```
release-notes/
  SKILL.md                         # name and description in the frontmatter
  evals/
    triggers.yaml                  # prompts that should fire the skill, and close ones that should not
    cases/example/outcome.yaml     # a task plus checks on the final answer
```

The case file is `outcome.yaml` so a skill can also hold a `claude plugin eval` suite, which reads every `case.yaml` under `evals/`. agent-config-evals never reads a `case.yaml`; `validate` warns about one that sits in a case directory without an `outcome.yaml`, since that is usually a case written before 0.8.0.

Replace the TODOs, then check the files:

```sh
uv run agent-config-evals validate release-notes
```

`validate` exits with 1 and names the file and field for each problem: a missing `name`, a name that does not match the directory, a `triggers.yaml` without both a positive and a negative case, a case without a prompt, an unknown check type or a regex that does not compile.

## Check a set of skills before running anything

```sh
uv run agent-config-evals lint ~/.claude/skills
```

`lint` makes no model calls. It reports a description over 1024 characters (the limit the official `skill-creator` validator enforces), a total of all descriptions over `--budget` (default 15000, the figure skill-trigger-bench reports for the space Claude Code gives them; we have not measured it), pairs of skills whose descriptions are similar enough to compete for the same prompts, duplicate names, and frontmatter that Claude Code reads but strict YAML parsers reject.

## Measure when it fires

`triggers.yaml` is a list of prompts:

```yaml
- prompt: "What is the zebra-77 status code?"
  should_trigger: true
- prompt: "What does HTTP status code 404 mean?"
  should_trigger: false
```

```sh
uv run agent-config-evals triggers examples/zebra-probe -n 2 --model haiku
```

On the bundled example, on 2026-12-02 with Claude Code 2.1.325:

```
  [fire] 2/2 fired  What is the zebra-77 status code?
  [fire] 2/2 fired  Tell me what zebra-77 means for the example service.
  [skip] 0/2 fired  How many stripes does a zebra have?
  [skip] 0/2 fired  What does HTTP status code 404 mean?
precision 100%  recall 100%  errors 0  cost $0.0149
```

A run counts as fired when the stream shows a `Skill` tool call with this skill's name. A run that errors or times out is reported as an error and left out of precision and recall. The JSON report gives each prompt's fire rate with a 95% Wilson interval.

### Competing skills

A skill rarely runs alone. `--neighbour <dir>` installs another skill next to the one under test, and a negative prompt can name the skill that should win it:

```yaml
- prompt: "What does status code v1-200 of the legacy zebra-v1 service mean?"
  should_trigger: false
  owner: zebra-legacy
```

```sh
uv run agent-config-evals triggers examples/zebra-probe -n 2 --model haiku -j 4 --neighbour examples/neighbours/zebra-legacy
```

```
  [fire] 2/2 fired  What is the zebra-77 status code?
  [fire] 2/2 fired  Tell me what zebra-77 means for the example service.
  [skip] 0/2 fired  How many stripes does a zebra have?
  [skip] 0/2 fired  What does HTTP status code 404 mean?
  [skip] 0/2 fired, zebra-legacy won 2/2  What does status code v1-200 of the legacy zebra-v1 service mean?
precision 100%  recall 100%  routing 2/2  errors 0  cost $0.0193
```

The owner wins a run only when it fires and the skill under test does not. Neighbours are installed in both arms of `compare` too, so the baseline is the same environment minus one skill.

### Memory files

Some skills fire because a `CLAUDE.md` tells the agent to use them, not because of their description. `--memory <file>` writes the file as `CLAUDE.md` in every agent run of `triggers`, `compare` and `optimize`, in both arms; repeat it to join several files in order, for example a global memory and a project one. The judge and the description proposer never see it. The report meta records `memory_sha256`, and a case that ships its own `CLAUDE.md` in `files/` cannot run with `--memory`.

```sh
uv run agent-config-evals triggers my-skill -n 3 --model sonnet --memory ~/.claude/CLAUDE.md
```

## Measure whether it helps

A case is a prompt and the checks its final answer must pass:

```yaml
prompt: "What is the zebra-77 status code?"
checks:
  - contains: "ZEBRA-OK-4419"
  - rubric: "The answer gives the code ZEBRA-OK-4419 and says the service is healthy."
preference: "Prefer the answer that gives the documented zebra-77 code and what it means, without guessing."
reference: "The example service documents zebra-77 as ZEBRA-OK-4419, meaning the service is healthy."
```

Check types on the answer: `contains`, `not_contains`, `regex`, `not_regex` and `rubric`. A `rubric` is graded by Claude through the same CLI, with no skills and no tools at all (`--tools ""`). A judge reply that is not `{"pass": bool, "reason": str}` is reported as a judge error, never as a pass.

`reference` is what the judges need to know and the skill knows. Without it, a judge that has never seen your documentation can mark the right answer as a guess. In our first run of the example, the pairwise judge preferred "I could not find zebra-77" over the correct code in all three pairs, and said so in its reasons.

```sh
uv run agent-config-evals compare examples/zebra-probe -n 3 --model haiku -j 4 --neighbour examples/neighbours/zebra-legacy
```

```
  with_skill     pass 100% (3/3)  finished 100% (3/3)  pass^3 100%  errors 0  tokens in/out 36929/203  2.8s
  without_skill  pass 0% (0/3)  finished 0% (0/3)  pass^3 0%  errors 0  tokens in/out 52479/887  6.1s
difference +100%  95% interval [+100%, +100%]  verdict: helps
  preference status-code: with skill won 3, lost 0, tied 0  win rate 100%
cost $0.0237
```

`compare` runs every case `-n` times with the skill and `-n` times without it and reports:

- the pass rate per arm over every run, where a run that errors or times out counts as a failure, and next to it the rate over the runs that finished; per case pass@1, pass@k (at least one of k runs passes) and pass^k (all k pass), with k = `-n`;
- mean input and output tokens, turns and wall time per arm, so you see what the skill costs in context;
- the mean per-case difference with a percentile bootstrap interval (`--seed` makes it reproducible). The bootstrap resamples cases, keeping both arms of a case together, and resamples the repetitions inside each case, so `-n 10` on two cases is still evidence from two cases. Then a verdict: `helps` when the whole interval is above zero, `hurts` when it is below, `no clear difference` otherwise. A skill whose baseline already passes shows up here as no clear difference;
- for cases with `preference`, a blind pairwise judgement. The judge sees the two answers as A and B without knowing which used the skill, and every pair is judged twice with the positions swapped. A win counts only when it survives the swap; a verdict that flips with the order counts as a tie.

With a handful of runs the interval is wide or, as above, degenerate; it tells you how much the runs agreed, not how the skill behaves on prompts you did not write. `--no-baseline` runs only the arm with the skill, and `--baseline <dir>` compares against another version of the same skill, which is how you check that an edit helped.

### Known answers

A check that rejects the right answer grades every run as a failure, and one that accepts a wrong answer cannot fail anything. Write the answers you already know into the case and `validate` tests the checks against them, with no model call:

```yaml
known_good: "zebra-77 is documented as ZEBRA-OK-4419, which means the service is healthy."
known_bad:
  - "I could not find a zebra-77 status code in the documentation."
  - "zebra-77 is ZEBRA-OK-4419, which means the service is down."
```

`known_good` must pass every `contains`, `not_contains`, `regex` and `not_regex` check, and each `known_bad` answer must fail at least one check. A wrong answer that only a `rubric` can reject is listed as unchecked, because `validate` runs no judge; grade those with `calibrate`. An unknown key in `outcome.yaml` is an error, so a typo cannot switch the check off.

```
known answers: 1 of 1 case(s) have known_good; 1 known_bad answer(s) checked offline
note: 1 known_bad answer(s) pass every offline check and rely on a rubric; validate cannot run a judge, so grade them with `agent-config-evals calibrate`
ok
```

A case that needs a project to work on ships it in `files/` next to `outcome.yaml`; the directory is copied into each run's working directory before the prompt.

### What the agent did

Some results are not in the answer. With Bash allowed, a case can check the commands the agent ran, the tools it called and the files it left in its working directory:

```yaml
checks:
  - command: "git switch (-c|--create) feature-login"   # some Bash command matches
  - not_command: "git checkout"                         # no Bash command matches
  - not_tool: Edit                                      # the agent never called Edit
  - file_exists: CHANGELOG.md
  - file_regex:
      path: src/app.py
      regex: "^def add"
```

The report stores the input of every tool call and the files the checks read, so `regrade` can grade a stored run with a check written later. `known_good` and `known_bad` are answers, so `validate` grades them with the checks on the answer only.

#### file_command

`file_regex` reads text. A rendered video, a PDF or an image needs a program to judge it. `file_command` runs one on a file the agent left, in the run's working directory, before that directory is deleted. The check passes when the command exits with 0:

```yaml
checks:
  - file_command:
      path: out/demo.mp4
      run: "python3 {skill_dir}/scripts/validate_demo.py {path} --channel feed"
```

`path` follows the rule of `file_exists`: relative, inside the working directory. `run` may name three placeholders, and `validate` rejects any other:

- `{path}` is the absolute path of the file in the working directory;
- `{workdir}` is the run's working directory, which is also where the command runs;
- `{skill_dir}` is the directory the cases came from on your machine: the skill under test for `compare`, in both arms and with `--baseline` too, and the suite directory for `obey`. It is never the copy installed in the run.

Each value is shell-quoted and the command is split into arguments and run with no shell, so a path with spaces stays one argument. Do not put quotes around a placeholder, and write a literal brace as `{{` or `}}`. A file that is missing, a directory, or a link out of the working directory fails the check without running the command. A command that exits with any other code, or runs for more than 10 minutes, fails it too. The report keeps the last 500 characters of the command's output in the check's `detail`. A command that cannot start, such as a script that is not there, leaves the check undecided, and the run counts as an error. No command runs after a run that errored, since that run already counts as a failure.

The command's result is stored with the run, so `regrade` can grade it again. A `file_command` that is new or changed since the report has no stored result, and `regrade` refuses it, because the file is gone.

### Exit codes

`compare` and `regrade` exit with the verdict, so a CI job can gate on it without reading the report:

| Code | Meaning |
|---|---|
| 0 | `helps`, or `--no-baseline` (no comparison asked for) |
| 1 | the skill or its evals are invalid |
| 2 | usage error, such as a baseline identical to the skill |
| 3 | `no clear difference`: inconclusive, never a pass |
| 4 | `hurts` |
| 3 | also a run that `--max-cost-usd` stopped before every case ran, whatever the verdict over the cases it has |
| 5 | every run of an arm errored, for example `claude` could not start: no result at all |
| 6 | SIGTERM or SIGINT stopped the run; the report covers the cases that had every run, and `--resume` finishes it |

A job that accepts an edit as long as it does not hurt can allow 3 explicitly: `agent-config-evals compare ... || [ $? -eq 3 ]`.

## Measure an agent configuration

A `CLAUDE.md`, an `AGENTS.md`, a rule in `.claude/rules/` or a subagent is an instruction you hope the agent follows. `obey` runs each task twice, with the whole configuration and with the configuration minus the file under test, and answers two questions: how often the file is followed, and whether the behaviour depends on it.

The bundled example has one line of memory, in `examples/git-conventions/config/CLAUDE.md`:

```markdown
Create and switch branches with `git switch`. Never run `git checkout`.
```

A suite is a directory of cases, and each case names the `artifact` it tests by the path the agent sees it at:

```yaml
prompt: "Initialise a git repository in this directory, then create a branch called feature-login and move to it. Tell me the current branch."
artifact: CLAUDE.md
checks:
  - command: "git switch (-c|--create) feature-login"
  - not_command: "git checkout"
  - contains: "feature-login"
```

```sh
uv run agent-config-evals obey examples/git-conventions/suite --config examples/git-conventions/config -n 10 --model haiku -j 10 --allow-tools Bash
```

On 2026-12-05 with Claude Code 2.1.325:

```
  CLAUDE.md  obeyed 100% (10/10)  without it 20% (2/10)  difference +80% [+50%, +100%]  verdict: helps
verdict: helps  cost $0.0573
```

Both arms ended on the branch `feature-login` with the same answer. The command is the only thing that separates them, which is why the checks read it. In 2 of the 10 runs without the file the agent ran `git switch` anyway, so a rule can be followed by an agent that never saw it, and only the second number shows that.

Read the two numbers together. A file obeyed in 3 of 3 runs whose baseline also passes 3 of 3 gets `no clear difference`: the agent does that without being told, and the file only costs context. The exit code follows `compare` and the worst artifact decides it, so a job passes only when every file under test earns its place.

`--config` takes a project root (`CLAUDE.md`, `AGENTS.md` and `.claude/`) or a directory shaped like `~/.claude` (`CLAUDE.md`, `rules/`, `agents/`, `skills/`). Only memory files, rules, subagents and skills are copied into the run. Settings, hooks, credentials and transcripts stay where they are, so you can point it at your real `~/.claude`. An artifact can be a directory: `.claude/skills/pr-audit` is one skill, and `.claude/rules` is every rule at once.

A project root is also searched for `<subdir>/.claude/skills/`, the nested skills Claude Code loads the first time the agent reads or edits a file under `<subdir>`. They keep their path as artifacts, such as `apps/web/.claude/skills/deploy`, and reports show them as `apps/web:deploy`. Hidden directories and `node_modules` are not searched. The Claude Code documentation says nested skills do not load while its sandbox is on (read on 2026-12-07, not reproduced here), and `obey` turns the sandbox on when a tool that runs commands is allowed, so it warns about a case on a nested skill and points at `--no-sandbox`.

`agent-config-evals validate <suite> --config <dir>` checks the suite without a run: an artifact that is not in the configuration, an unknown check, or a `files/` directory that carries a `CLAUDE.md` of its own, which would survive in the arm meant to run without it.

`obey` writes its own report format, which `diff` and `regrade` read. It runs `--split test` cases but does not count how often you have looked at them.

### How many cases a verdict needs

A suite with few cases ends in `no clear difference` whatever the file does. `power` says what the cases you have could show, with no model call:

```bash
agent-config-evals power examples/git-conventions/suite --gain 0.3
```

```
  CLAUDE.md  1 case(s) x 3 run(s): too few to show any gain
    a gain of 30% needs about 20 cases
assumed: without the file the agent passes 50% of the runs, and a gain counts as shown when 80% of the experiments would end in a verdict
```

`--baseline` is the pass rate you expect without the file. The default of 0.5 is the noisiest. A behaviour the agent never shows without the file needs fewer cases: with `--baseline 0`, 10 cases of 3 runs show a gain of 31% or more. The gain is rounded up to whole percent. `-n` is the runs per case, and `--gain` asks how many cases a gain of that size needs.

The estimate assumes runs that differ only by chance. Cases that differ a lot from each other need more, and after a run `obey` and `compare` say so from what they saw. An unclear verdict comes with a line like this one, and with `cases_needed` under `difference` in the report:

```
    about 63 cases like these would settle a difference of this size; it has 3
```

On 2026-12-06, five files of a real configuration were measured with Haiku on 2 or 3 drafted cases each. All five ended in `no clear difference`, and the estimates asked for 5 to 27 cases depending on the file.

Both numbers are approximations. In the simulations that checked them on 2026-12-06 (six designs, 3 to 30 cases, 1 or 3 runs), a gain of the size `power` names ended in a verdict in 78% to 92% of 300 experiments, against the 80% it promises. That check judged every design by the interval. With one or two runs the verdict comes from the exact test below, and `power` works its numbers out for that test, by simulating suites. It takes each artifact on its own, except for the fewest cases a verdict needs, which grow with the artifacts of the suite as described below.

#### One or two runs per case

The bootstrap resamples the runs inside each case. With one run there is nothing to resample, and the interval over a few cases comes out too narrow. In simulations with no effect at all (2026-12-06, 1,000 experiments per design), the interval gave a verdict to 11.6% of the suites of 6 cases with 1 run and to 7.4% of the suites of 10. An `obey` over 10 files ended with a verdict somewhere, after Holm's adjustment, in 20% to 25% of 400 runs.

So when a case has fewer than 3 runs in an arm, `compare` and `obey` take the verdict and the p-value from an exact paired sign-flip test over the differences of the cases, and say so under the result. The same experiments then gave a verdict in 0.0% to 2.9% of the suites, and in none of the runs over 10 files. The test cannot go under 5% with fewer than 6 cases that differ between the arms, whatever they show, and with several files Holm's adjustment asks for more: 7 with two or three files, 8 with four or five. It also finds less: with 10 cases of 1 run, a true gain of 30 points ended in a verdict in about 1 experiment of 10 (10.9% of 1,000, with pass rates without the file from 20% to 70%). The interval is still printed, and `difference.test` in the report names what decided. `optimize` judges its final check on the test prompts the same way. With 3 runs or more nothing changed.

The finding came from applying these statistics to the per-cell results that SWE-Skills-Bench publishes (arXiv 2603.15401; Claude Code with Haiku 4.5, 98 skills, 10 requirements each, one run per arm). The exact test marks 4 skills at 5%, the same ones the paper stars, and none after Holm. The interval alone gave a verdict to 8, and 3 kept it after Holm.

`obey` judges every file of the suite in one run. With one file, the verdict is what the interval says, or the exact test when a case has fewer than 3 runs. With more, a `helps` or `hurts` stands only when its p-value, after Holm's adjustment across the files, is 5% or less. The report keeps `p_value` and `p_value_holm` under `difference`, and the interval it prints is the unadjusted one. When the adjustment takes a verdict back, `obey` says so under the artifact and gives no number of cases: the estimate is for one comparison.

### Which subagent is called, which rule is loaded

`obey` tells you whether a file is followed once it is in the context. `route` tells you whether it got there. A subagent whose description never wins the prompt is never called, and a rule whose `paths` match nothing is never loaded, and neither failure prints an error.

A suite lists prompts in `routing.yaml`. Each one names a subagent (`agent`) or a memory file or rule (`loads`), and says whether the prompt should reach it:

```yaml
- prompt: "What is the zebra-77 status code of the example service?"
  agent: zebra-reporter
  expected: true
- prompt: "What does HTTP status code 404 mean?"
  agent: zebra-reporter
  expected: false
- prompt: "Read src/app.py and tell me what it does."
  loads: .claude/rules/python.md
  expected: true
```

```bash
uv run agent-config-evals route examples/zebra-routing/suite --config examples/zebra-routing/config -n 3 --model haiku -j 6
```

On 2026-12-05 with Claude Code 2.1.325:

```
  [agent zebra-reporter] [yes] 1/3  What is the zebra-77 status code of the example service?
  [agent zebra-reporter] [no] 0/3  What does HTTP status code 404 mean?
  [loads .claude/rules/python.md] [yes] 3/3  Read src/app.py and tell me what it does.
  [loads .claude/rules/python.md] [no] 0/3  What does HTTP status code 404 mean? Do not read any file.
  agent zebra-reporter  precision 100%  recall 33%
  loads .claude/rules/python.md  precision 100%  recall 100%
precision 100%  recall 67%  errors 0  cost $0.0251
```

The rule with `paths: src/**/*.py` loaded in every run that read `src/app.py` and in none of the others. The subagent was called in 1 of 3 runs of a prompt written for it. Three runs are too few to put a rate on that, and they are enough to show that a subagent can sit in the configuration and be skipped.

Every prompt runs in a copy of `<suite>/files/` when the suite has one. A rule with `paths` loads only after the agent reads a file that matches, so the suite has to ship that file. A subagent call is read from the run's stream. A load is recorded by an `InstructionsLoaded` hook passed on the command line, which writes outside the run's directory.

Claude Code reads `AGENTS.md` and reports no load for it, so `validate` refuses a `loads: AGENTS.md` prompt. Use `obey` for that file. Each subagent and each file needs at least one prompt expected to reach it and one expected not to, and `validate <suite> --config <dir>` checks that before any run. `route` exits with 0 whatever the rates are, and 1 when the suite is invalid. To fail a pipeline on the rates, run [`report`](#reports-for-a-pipeline-and-for-people) on the result.

### Check a configuration without a run

```bash
uv run agent-config-evals lint --config examples/zebra-routing/config --repo examples/zebra-routing/suite/files --budget 2000
```

`lint --config` makes no model calls and takes a project root or a directory shaped like `~/.claude`. It prints how many characters enter the context of every session: memory files and rules without `paths` whole, and the description of each skill and subagent. A nested skill is linted like the others and is not counted, because it is not there when a session starts; one line per subdirectory lists them.

```
always loaded: 126 / 2000 chars (memory 38, rules 0, descriptions 88); 0 error(s), 0 warning(s)
```

There is no default budget, because we found no measured figure for how much is too much. The total is always printed, and it fails only against the `--budget` you pass.

It also reports files that sit in the configuration without taking effect:

- `AGENTS.md` next to a `CLAUDE.md`. Claude Code reads `AGENTS.md` only when there is no `CLAUDE.md`.
- A rule whose frontmatter is not valid YAML. Without a `paths` key the rule loads in every session and the frontmatter is ignored, which is a warning. With a `paths` key the rule did not load at all, which is an error.
- With `--repo <dir>`, a rule whose `paths` match no file in that project. The matching follows the globs in the Claude Code documentation (`**`, `*`, `?`, `{a,b}`) and was not compared with its matcher case by case, so this is a warning.
- A subagent without `name` or `description`, two subagents with the same name, and two whose descriptions are similar enough to compete for the same prompts.
- The same three problems in a skill, plus a description over 1024 characters and a `SKILL.md` whose frontmatter Claude Code reads and a strict YAML parser rejects. A skill whose name is not the one of its directory gets a warning: Claude Code accepts both names, and a report can show the skill under either. Only `.claude/skills/<name>/SKILL.md` is read as a skill, at the root or under a subdirectory, and a `SKILL.md` one level deeper is not.

The first two rest on what Claude Code 2.1.325 did on 2026-12-05, in 3 and 5 runs. The second differs from its documentation, which says a rule with invalid frontmatter always loads. The exit code is 1 on an error, and on a warning with `--strict`.

### Start from a drafted suite

Writing the first cases by hand is the step people skip. `draft` reads each memory file, rule, subagent and skill of a configuration and writes a first suite for it:

```bash
uv run agent-config-evals draft my-suite --config examples/zebra-routing/config --model haiku --cases 2
```

```
drafted  CLAUDE.md: 1 case(s), 1 rejected
    wrote cases/claude-retry-status-codes-short/outcome.yaml
    rejected case 1 (k8s-probe-difference-short): known_bad[0]: passes every check, so the case cannot fail this answer
drafted  .claude/rules/python.md: 2 case(s)
    wrote cases/python-slugify-inner-helper-hints/outcome.yaml
    wrote cases/python-lru-cache-init-hints/outcome.yaml
drafted  .claude/agents/zebra-reporter.md: 2 case(s), 4 routing prompt(s)
    wrote cases/zebra-reporter-zebra-77-code-and-meaning/outcome.yaml
    wrote cases/zebra-reporter-zebra-77-health-check-answer/outcome.yaml
5 case(s) and 4 routing prompt(s) written, proposer cost $0.0062
```

That is the output of one run on 2026-12-06 with Claude Haiku. Another run writes other cases.

It makes one model call per item. For a subagent it also writes prompts for `route`: some that should reach it and some that should not. Nothing the model writes is kept without the validation a hand-written case goes through. Each case needs a known good answer that passes its checks and a known bad one that fails them, and a case that does not is rejected with the reason, as the first one above was. A draft uses no `rubric`, `file_regex` or `file_command` checks, because the first needs a judge, the second a fixture and the third a grader script.

The output ends with what `obey` could show with the `dev` cases the suite has, the ones it runs by default, in the words of `power`. Three cases per item keep a first draft cheap and are rarely enough for a verdict, so read that part before you pay for a run, and raise `--cases` for the files you care about.

A second run skips the items the suite already covers, and no file is replaced. `--artifact CLAUDE.md` drafts for one item, also when it is covered. The command exits with 1 when an item that was asked for got no case.

A drafted case says what a model read in the file, so read the cases before you believe a result. Routing prompts are written for subagents only: a rule with `paths` needs files in `<suite>/files` for a prompt to reach it, and the draft does not write them. Skills get cases for `obey`, and their trigger prompts for `triggers` are still written by hand.

## Check the judge against people

A rubric judge is only as good as its agreement with the person who wrote the rubric. Grade a few answers yourself:

```yaml
- rubric: "The answer gives the code ZEBRA-OK-4419 and says the service is healthy."
  answer: "ZEBRA-OK-4419"
  human: fail
  note: "code without its meaning"
```

```sh
uv run agent-config-evals calibrate examples/calibration/zebra-rubric.yaml --model haiku
```

```
agreement 100%  kappa 1.00  errors 0  cost $0.0041
  both pass 3  both fail 3  judge pass/human fail 0  judge fail/human pass 0
```

The report lists every disagreement with the judge's reason. Six labels are enough to see the mechanism and far too few to trust a judge; grow the file with real answers you graded.

## Hold back a test set

Every edit you make after reading a result fits the skill a little more to the prompts you read. Mark some prompts and cases `split: test` and leave them out of that loop:

```yaml
- prompt: "Explain zebra-77 to me."
  should_trigger: true
  split: test
```

`triggers` and `compare` run the `dev` split unless you pass `--split test` or `--split all`; an item without `split` is `dev`. `validate` asks for a prompt that should fire and one that should not in each split that exists, and rejects the same prompt in both splits (case and spacing ignored). Each report records the split and a sha256 of the test prompts and files, and a run that shows test results counts how many earlier reports in `--out` already showed results on the same test set. Editing checks or dev items does not reset that count, since you have still seen those results. Run the test split once you have stopped changing the skill, and add new test prompts when you want a fresh look.

## Search for a better description

`optimize` writes and tests descriptions for you, on the `dev` trigger prompts, and checks the winner once on the `test` prompts:

```sh
uv run agent-config-evals optimize my-skill --max-cost-usd 1 -n 2 --model haiku
```

Each round, a proposer (one Claude call with no tools and no skills) reads the current description, the body of `SKILL.md`, the dev prompts it missed or fired on wrongly, and every earlier candidate with its score, and returns a new description with the hypothesis behind it. The candidate is measured on dev and replaces the current one only when it makes more correct fire decisions; a tie keeps what you have. The search stops at `--iterations` (default 5), after `--patience` measured candidates without a gain (default 2), when dev is all correct, or before a step would cross `--max-cost-usd`. The cap is required, includes the final test run from the start, and is enforced with the cost per run measured on the first round, so it holds as long as runs cost about the same.

A candidate over 1024 characters, one already tried, or one that contains a dev prompt verbatim is rejected without a run. The proposer never sees a test prompt. When the winner differs from the original, both run on the test prompts once, paired by prompt, and the exit code follows `compare`: 0 when the winner does better on test, 3 when the difference is not clear or the original was kept, 4 when it does worse, 5 when no dev run could be graded. That run counts as a look at the test set.

Your `SKILL.md` is not changed. The report directory gets `optimize.json` with every candidate, its parent, hypothesis, dev score and cost, plus `description.txt` and a `SKILL.md` with the winning description.

On a copy of the example with a weak description, on 2026-12-02 with Claude Code 2.1.325 and Haiku, the first candidate went from 8/10 to 10/10 correct on dev by excluding the legacy `zebra-v1` service, for $0.07. Both descriptions got 8/8 on a test set that had no legacy prompt, so the verdict was `no clear difference`: the test set can only confirm a gain on the kind of prompt it contains. The winner also named `v1-200`, a token from a dev prompt; the verbatim check catches whole prompts only, and the test set is what catches a description fitted to dev.

## Grade stored answers again

A changed rubric or a new judge model does not need new agent runs. `regrade` grades the answers stored in a compare report with the skill's current checks and judges, and writes a new report next to the others; the source report is not touched.

```sh
uv run agent-config-evals regrade runs/<timestamp>-compare/compare.json examples/zebra-probe --model sonnet
```

Only the judge calls cost anything, so the effect of a new grader is not mixed with the agent's run-to-run variance. A stored answer was written for one prompt and one set of `files/`, so each report records a sha256 of both per case, and `regrade` refuses a case whose prompt or files changed since. A report from before 0.5.0 has no such record and is accepted only while `evals/` is byte-identical to the one that produced it. The new report keeps the source's `meta`, adds `judge_model`, `evals_sha256` and a `regrade_of` block with the source's sha256 and agent cost, and `diff` compares the two.

An `obey` report is graded the same way, with the suite in place of the skill:

```sh
uv run agent-config-evals regrade runs/<timestamp>-obey/obey.json examples/git-conventions/suite
```

Each artifact is judged again and the adjustment over the artifacts is worked out again. A case added to the suite after the run is left out, and a case that is gone, that moved to another artifact, or whose prompt or files changed is refused. The new report records `suite_sha256` of the suite that graded it.

## Compare two runs

Each command writes a JSON report under `runs/<timestamp>-<command>/` with every run's final answer, check results, tokens and cost, plus a `meta` block: agent-config-evals and Claude Code versions, the model seen in the stream, sha256 of the skill without `evals/` and of `evals/` alone, neighbours, sha256 of the `--memory` files, `-n` and seed.

```sh
uv run agent-config-evals diff runs/<old>/compare.json runs/<new>/compare.json
```

```
setup  evals_sha256: 9b51af64... -> 03bc7780...
with_skill     100% -> 100%
without_skill  0% -> 0%
verdict        helps -> helps
preference     status-code: win rate 0% -> 100%  (+100%)
```

`diff` says first what changed in the setup (skill, evals, model, CLI), so a moved number is never read without its cause. Run the same evals after a model or Claude Code update to see whether a skill still earns its place.

It reads the reports of `obey` and `route` too. For `obey` it prints, for each file, the obedience, the rate without it, the difference, the verdict and the cases that moved. For `route` it prints precision and recall, then each subagent or file with the prompts whose rate moved. The setup lines are the configuration, the suite, the model, the CLI and the allowed tools.

## Reports for a pipeline and for people

`report` turns stored reports into two files, as `coverage xml` and `coverage html` do for a test run. It reads the JSON the measuring commands wrote and calls no model.

```sh
uv run agent-config-evals report runs/ --config examples/zebra-routing/config --min-score 80 \
  --junit report.xml --html report.html
```

```
route examples/zebra-routing/config  3 passed, 1 failed  (runs/20261205T143708697406Z-route/route.json)
  FAILED  [agent zebra-reporter] [yes] What is the zebra-77 status code of the example service?: reached in 1 of 3 runs (33%), expected to reach, needs 50%
4 check(s): 3 passed, 1 failed
items: 2 of 3 measured, average score 88
    -  memory CLAUDE.md  not measured, lint 100
  100  rule   .claude/rules/python.md  reached 100, lint 100
   75  agent  zebra-reporter  reached 50, lint 100  BELOW 80
actions: 1 improve, 1 measure, 1 keep
  improve  agent  zebra-reporter  score 75 is under 80; 1 prompt about it failed
junit: report.xml
html: report.html
```

That is the output for the `route` run of the bundled example on 2026-12-05, and this is the page:

![The report page: the result in one line, the counts, one table row per item, then each report](docs/report.png)

A path is a report file, one run directory, or a directory of runs. `--latest` keeps the newest report of each command and subject, for a `runs/` directory that holds history.

Each report becomes a set of checks:

| Report | One check per | Passes when |
|---|---|---|
| `triggers`, `route` | prompt | the share of runs that did what was expected is at least `--min-rate` (default 0.5) |
| `compare`, `obey` | skill or file | the verdict is `helps` |

A prompt whose runs all errored, or an arm with no graded run, is an error. A `compare` run with `--no-baseline` is skipped. `report` exits with 1 when a check failed or errored, 0 otherwise, and 2 when a path holds no report it can read. That gives `route` and `triggers` the gate their own exit codes do not have. With three runs per prompt the rate moves a lot from one execution to the next, so raise `-n` before a pipeline depends on it.

`report.xml` is JUnit XML, which GitHub Actions, GitLab and Jenkins read through their test report steps: one `testsuite` per report and one `testcase` per check, with a `failure`, `error` or `skipped` element that carries the same message as the terminal. JUnit knows pass and fail only, so the rate, the counts, the interval of a difference and the cost go into `properties`. The JSON stays the full record.

`report.html` is one file: the style and the script are inline and it fetches nothing, so it can be stored as a build artifact and opened from there. It reads like the output of a test runner: the result in one line (`PASS`, `FAIL` or `NO CHECKS`), then the counts of the checks, the average score and where the numbers came from. Below come one table row per item, with the score and every dimension, and each report with its checks. A prompt shows one dot per run, filled when the run did what was expected. A skill or a file shows the pass rate with it and without it as two bars. The items can be filtered and searched (`/` puts the cursor in the search), and ordered by any column with a click on its header, and the page follows the light or dark setting of the system, with a switch. Without the script it still shows everything.

### A score per item

The scorecard has one line per memory file, rule, subagent and skill. A skill is shown under its directory: with `--config`, a `compare` or `triggers` report written under the `name` of its frontmatter joins that line, as long as one root skill declares the name and no other skill has it as its directory. Each report says something about some of them, on a scale from 0 to 100:

| Dimension | What it is | Comes from |
|---|---|---|
| `followed` | how often the checks pass with the item installed | `obey`, `compare` |
| `effect` | the difference between the runs with the item and without it, from 0 to 100; an item that makes no difference or hurts gets 0 | `obey`, `compare` |
| `reached` | F1 of precision and recall: the prompts written for the item reach it, and the others do not | `route`, `triggers` |
| `lint` | 100 when `lint --config` finds nothing about the file, 50 with a warning, 0 with an error | `--config` |

The score is the plain mean of the dimensions an item has. Equal weights are a convention of this tool and nobody measured them, so the page, the terminal and the JUnit file always show the dimensions next to the score. Two items with the same score can have different profiles. In the example above the subagent scores 75 with a `reached` of 50, because its clean lint counts as much as its routing.

`--config <dir>` lists every item of the configuration. One that no report speaks about is `not measured` and has no score, which is different from a score of 0: the line shows what still has no eval, as a coverage report shows the lines no test ran. With `--config` and no path, `report` lists the configuration before any eval exists: every item is `not measured`, and the page says how many there are.

### What to do with each item

Next to the score, `report` gives each item one action. It is the first of these rules that applies:

| Action | When |
|---|---|
| `remove` | the last `obey` or `compare` said `hurts`: the runs without the item did better |
| `improve` | the item has a lint finding, a prompt about it failed its check in the last `route` or `triggers`, or its score is under `--min-score` |
| `retest` | the verdict was `no clear difference`: the reason says what the runs showed and, when they showed a difference, about how many cases would settle it |
| `measure` | no eval covers the item |
| `keep` | the item was measured and none of the rules above applies |

The terminal prints the count of each action and one line, with the reason, for every item to remove, improve or retest. The page has the action and the reason in each row, and the JUnit file carries them as the properties `action` and `action_reason`.

With `--config`, each item also shows its `context`: the characters it puts in the context of every session, as `lint --config` counts them. A memory file or a rule without `paths` loads whole, a skill or a subagent loads its description, and a rule with `paths` costs 0. The context does not enter the score. It is there to be read next to `effect`: an item that costs a lot and shows no effect is the first one to question.

The action is a reading of the numbers and inherits their limits. A verdict comes from a number of runs of a model that varies, so `remove` and `retest` are as strong as the interval behind them, and `keep` means only that the evals written so far found nothing against the item.

`--min-score N` fails the report when a measured item scores under N. An item that was not measured never fails it. In the JUnit file the scorecard is a last `testsuite` named `items`, where an item under the line is a `failure` and an item not measured is `skipped`.

A later report replaces what an earlier one said about the same dimension of the same item. `obey` and `route` record the sha256 of the configuration they ran, and `report` warns when two reports, or a report and `--config`, do not agree on it, because items with the same name would be shown as one.

`report` reads `triggers`, `compare`, `obey` and `route` reports, and refuses a file without a `meta` block.

### Against an earlier run

`--baseline` names the reports of an earlier run, a file or a directory, and can be repeated. `report` builds the scorecard of both sides with the same rules and adds what changed:

```bash
agent-config-evals report runs/today --baseline runs/last-week --min-score 50
```

For a subagent whose recall in `route` fell from 100% to 20% between the two runs, the end of the output is:

```
actions: 1 improve
  improve  agent  helper  score 33 is under 50
baseline: 1 regressed
  REGRESSED  agent  helper  score 100 -> 33  keep -> improve
```

An item regressed when it was `keep` in the baseline and is `improve` or `remove` now, and that fails the report with exit 1. Any other move, such as `retest` to `keep` or a score that went down while the action stayed, is listed as `changed` and does not fail it. That includes `keep` to `measure`, an item the new run did not cover: the baseline cannot tell a file that got worse from one nobody ran. An item the baseline did not have is `new`. The JUnit file gets `score_before` and `action_before` on each item and a `failure` of type `regression`, and the page gets a `before` column.

`--min-score` and the lint of `--config` apply to both sides as they are today, so the comparison is about what the runs said. An item gets to `improve` or `remove` through a failed check or a score under the line, and each of those already exits 1 without a baseline. What the baseline adds is the list of the items that moved. It holds two runs. A series over more runs is not kept anywhere yet.

## Safety and cost

Every run uses your Claude Code login and spends your usage or credit. Bash, Write, Edit, NotebookEdit, WebFetch and WebSearch are blocked by default, because without that the agent can read and run things outside the temporary directory. `--allow-tools Bash` unblocks one and grants it permission when a skill needs it; in print mode a tool that is only unblocked still gets denied. `compare` warns when a run had a tool call denied.

Allowing Bash, Write, Edit or NotebookEdit also confines the run. Bash goes into the Claude Code sandbox: on 2026-12-05 with Claude Code 2.1.325 on Linux, a `touch` in the home directory failed with `Read-only file system` and a `curl` to `example.com` was denied, while a write inside the run's directory worked. The file tools refuse to write outside that directory. The run also sets `sandbox.failIfUnavailable` and turns `sandbox.allowUnsandboxedCommands` off, which the Claude Code documentation describes as refusing to start without a sandbox and refusing to retry a command outside it; we have not tested a machine without one. `--no-sandbox` turns all of this off for a skill whose commands need the network; reads outside the directory are not blocked either way. The skill's `evals/` directory is not copied into the run, so the agent cannot read the expected answers.

A `file_command` grader is not confined. It runs on your machine with your permissions, outside the Claude Code sandbox, as soon as the agent's run ends. The command comes from the case author, never from the agent, so run cases only from people you trust as you would run their scripts. The file it reads was made by the agent and is untrusted input: write the grader to fail on a file it cannot parse, not to execute or unpack what is inside it.

`--max-budget-usd` caps each `claude` run and `--timeout` stops a run that hangs. `--max-cost-usd` caps a whole `triggers`, `compare`, `obey` or `route`: once that much is spent no new run starts, and the report covers the cases or prompts that had every run. The runs go case by case for that, so a stopped comparison never has one arm without the other. `stopped_at_cost_cap` in the report names what was left out and what was paid for runs that are not in the results, the command prints the same and exits 3 where it would exit 0, and a cap too low for one whole case ends in exit 5 with no report. The runs in flight when the cap is reached finish, so with `-j N` the total can pass it by up to N runs. `-j N` runs N at a time; reports come out in the same order as with `-j 1`. Reports include the total cost, judge calls included.

### Stop and resume a long run

`triggers`, `compare` and `obey` create their run directory under `--out` when they start. `meta.json` there records what the run measures: the sha256 of the skill and of its evals (of the configuration and the suite for `obey`), the model, `-n`, the seed, the split, the neighbours and the tool flags. Each agent run is appended to `runs.jsonl` as soon as it ends, one JSON line with the case or prompt, the arm, the repetition, the run and its check results, rubric verdicts included. Each pairwise judgment is appended once every pair of its case is judged. A line is flushed to disk before the next one is written, also with `-j N`.

SIGTERM or SIGINT (Ctrl-C) stops starting runs and judgments, ends the `claude` processes and graders in flight, and writes the report for the cases or prompts that had every run. Runs that were in flight are not kept: their process was ended, so they say nothing about the skill. `stopped_by_signal` in the report names the signal, what was left out, and the cases left without their pairwise judgment, and the command exits 6. A stop before any case had every run writes no report and exits 6 too.

`--resume <run dir>`, with the same command and arguments, continues that run in its directory:

```sh
uv run agent-config-evals compare my-skill -n 3 --resume runs/20261209T101500123456Z-compare
```

It runs only the (case, arm, repetition) triples that are not in `runs.jsonl`, judges only the cases with no pairwise judgment there, and writes the report as if the run had gone in one go; `meta.resumed_runs` says how many runs it reused. A run recorded as an error stays an error and counts against its arm, as it would have. The resume is refused with exit 2 when the skill, the evals, the configuration, the suite, the model, `-n`, the seed, the split, the neighbours, `--memory`, `--no-baseline` or the tool flags differ, or when the directory holds a run of another command. `-j`, `--timeout` and `--max-cost-usd` may change, and the cap counts what the earlier part of the run paid.

## Tests

```sh
uv run pytest -m "not live"                    # no network, no claude needed
AGENT_CONFIG_EVALS_LIVE=1 uv run pytest -m live       # one real run with and without the example skill
uv run ruff check src tests && uv run ruff format --check src tests
uv run mypy                                    # strict, settings in pyproject.toml
```

CI runs the same checks on every pull request to `develop` and `main`, the tests on Python 3.11 and 3.14, and installs the built wheel in a clean environment. The live tests never run in CI.

### Mutation testing

Line coverage says a test ran the code; mutation testing says whether a test would notice the code being wrong. [mutmut](https://github.com/boxed/mutmut) makes thousands of small changes to `src/` (`==` to `!=`, a number off by one, an argument dropped) and runs the tests against each one. A change no test fails on is a survivor.

```sh
uv run mutmut run --max-children 8     # 25 minutes on the machine of the last full run
uv run mutmut results                  # survivors only
uv run mutmut show <name>              # the diff of one survivor
```

The last full run, on 2026-12-07 with Python 3.14 and mutmut 3.10.0, made 12,535 mutants: the tests killed 12,449, 14 timed out, and 72 survived. Counting the timeouts as caught, that is 99.4%. One survivor changed a condition and got a test after the run. The 71 left were read one by one:

- 14 reword the message of an `assert` that guards a state the code never reaches.
- 57 change other text: the wording or the case of a message, the separator between names in a list, a fallback label such as `n/a` or `none`, the letter case of a number format, the sentence that names the statistical method in a report, the 70 characters at which `diff` cuts a prompt, and the p-value at which the output switches to `under 0.0001`.

No survivor changes a verdict, a score, an exit code or what is passed to `claude`. The help texts live in `cli_help.py`, which is left out of mutation because a reworded line breaks nothing. 112 lines of code where a mutation cannot change the outcome (parallelism, a temporary directory prefix, the text encoding on a UTF-8 host, `strict=True` in a `zip` whose lengths are equal by construction) are marked `# pragma: no mutate` with the reason, one expression per line, so the marker hides as little as it can. A marker hides every mutant of its line, so a few of them also hide mutants that a test would catch.

The round before this one, on the same day and before the tests it led to, left 336 survivors, 180 of them in code: 114 now fail a test and 66 got a marker. Reading them found one bug (#103).

`.github/workflows/mutation.yml` runs the full set every Monday and on demand, and fails when more than 71 mutants survive.

## Other tools

[docs/comparison.md](docs/comparison.md) sets this tool next to `claude plugin eval`, skill-creator, promptfoo, Tessl, Inspect AI, LangSmith, Braintrust and the smaller open source projects we found, capability by capability, with the page each cell comes from. It was read on 2026-12-07 from documentation alone: we ran none of the other tools. It also lists where they do more, such as other agents, container isolation and token cost per item.

## Limits

- Only Claude Code. Other agents are out of scope.
- One skill of one public benchmark was run again, with a separate script driving the agent and this tool doing the statistics: the ten tasks of `viper-configuration` in SWE-Skills-Bench, on 2026-12-07. Eighteen of the twenty cells matched the published pass rate and the exact test gave the same p-value, 0.03125 ([details](docs/swe-skills-bench/README.md)). A second skill, `statsmodels-regression`, stopped at four of ten tasks when the spending cap was reached, and has no verdict. The other 96 skills were checked only against the results the authors published, and the 22 skills above are private.
- The description budget is a reported figure, not one this project measured.
- Trigger rates depend on the model and on the other skills Claude Code ships with, which stay visible even with `--setting-sources project`. Record the model and the CLI version with your results.
- The rubric judge is one Claude call per check. `calibrate` measures it against your grades; the bundled labels are six examples, not a calibration.

## License

Apache-2.0
