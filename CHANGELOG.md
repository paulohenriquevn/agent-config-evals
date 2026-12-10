# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `--config` on a project root reads the skills under `<subdir>/.claude/skills/`. `lint --config` checks them and lists them per subdirectory, `report --config` shows each as `<subdir>:<name>`, and an `obey` case can name one as its artifact. `obey` warns when a sandboxed run would measure a nested skill, which the Claude Code documentation says is not loaded there. (#99)
- `--max-cost-usd` on `triggers`, `compare`, `obey` and `route` stops starting runs once that much is spent and writes a report of the cases or prompts that had every run. `stopped_at_cost_cap` names what was left out, and the command exits 3 where it would exit 0. (#101)
- `file_command` checks a file the agent left, such as a rendered video or a PDF, with a grader command the case author writes: it runs on the host in the run's working directory before that directory is deleted, and passes on exit code 0. `run` can name `{path}`, `{workdir}` and `{skill_dir}`; a missing file fails the check, the report keeps the end of the grader's output in `detail`, and `regrade` grades the stored result again (#107).
- `triggers`, `compare` and `obey` keep each run as it ends. The run directory is created at the start with a `meta.json` of what the run measures, and every finished run and pairwise judgment is appended to `runs.jsonl` there. SIGTERM or SIGINT ends the runs in flight, writes the report for the cases that had every run with `stopped_by_signal` set, and exits 6. `--resume <run dir>` runs only what `runs.jsonl` does not have and writes the report into the same directory; it refuses with exit 2 when the skill, the evals, the model, `-n` or the command changed. (#108)
- `regrade` reads the reports of `obey`: the stored answers are graded by the suite as it is now, with no agent run, and the adjustment over the artifacts is worked out again. (#98)

### Changed

- `compare` and `obey` run case by case, both arms of a case before the next case, where they ran one whole arm and then the other. The results are the same; reports gain a `stopped_at_cost_cap` key, null unless a cost cap stopped the run. (#101)
- `triggers`, `compare` and `obey` create their run directory when they start, not when they write the report. A cost cap too low for one whole case still ends in exit 5 with no report, and now leaves `meta.json` and `runs.jsonl` in that directory. Their reports gain a `stopped_by_signal` key, null unless a signal stopped the run. (#108)

### Fixed

- `regrade` refuses an `obey` report in which an arm has no runs, with exit 2 and the name of the artifact. A report cut short that way ended in an `AssertionError`. (#103)
- With `--config`, the scorecard shows a skill whose frontmatter `name` differs from its directory as one item. It was two: one with the reports of `compare` and `triggers`, one with the lint findings. (#100)

## [0.11.0] - 2026-12-07

### Added

- `diff` reads the reports of `obey` and `route`: what changed in the setup, then each artifact or target with the cases and prompts whose rate moved. (#88)

### Fixed

- With one or two runs per case, `compare`, `obey` and `optimize` gave `helps` and `hurts` with no effect behind them more often than the 5% they state: in simulations an `obey` over 10 files ended with a false verdict in 20% to 25% of the runs. The verdict and the p-value now come from an exact paired sign-flip test over the cases when a case has fewer than 3 runs, which needs 6 cases that differ between the arms, or more. A report of `-n 1` or `-n 2` can lose a verdict it had. `difference.test` names what decided, and `power` works out, for the exact test, the gain the cases can show and the cases a gain needs. Runs with `-n 3` or more are judged as before. (#90)
- `lint --config` reports a skill named differently from its directory as a warning. In 0.10.0 it was an error, and Claude Code accepts that layout. (#92)
- `power` rounds the gain it shows up to whole percent. A gain of 5.5% was printed as "5%" over a line asking for more cases to show a gain of 5%. (#95)
- `power` accepts a gain that takes the pass rate to 100%, such as `--baseline 0.9 --gain 0.1`. It was refused as leaving no room over the baseline. (#94)

## [0.10.0] - 2026-12-06

### Added

- `report --baseline <paths>` compares the scorecard with the one of an earlier run: it prints the items that regressed or changed, exits 1 when an item that was `keep` is now `improve` or `remove`, adds `score_before` and `action_before` to the JUnit properties with a `failure` of type `regression`, and a `before` column to the page. (#80)
- `power <suite>` says, with no model call, the smallest gain the cases of each artifact can show in `obey`, for the runs per case (`-n`) and the pass rate expected without the file (`--baseline`). `--gain` adds how many cases a gain of that size needs. (#78)
- `obey` and `compare` say about how many cases would settle a difference that ended in `no clear difference`, in the terminal and as `cases_needed` under `difference`. The report also carries `paired_cases` and the bootstrap `p_value`. (#78)
- `draft <suite> --config <dir>` writes a first suite for a configuration: cases for `obey` for each memory file, rule, subagent and skill, and prompts for `route` for each subagent. Every proposed case goes through the validation of a hand-written one, with a known good answer that must pass its checks and a known bad one that must fail them, and what does not pass is rejected with the reason. A second run skips the items already covered and replaces no file. It ends by saying what `obey` could show with the `dev` cases the suite has, as `power` does. (#76, #78)
- `report <paths>` turns stored `triggers`, `compare`, `obey` and `route` reports into JUnit XML (`--junit FILE`) and one self-contained page (`--html FILE`), without a model call. A `triggers` or `route` prompt is a check that passes when at least `--min-rate` of its runs (default 0.5) did what was expected, and a `compare` or `obey` skill or file passes on the verdict `helps`. The command exits with 1 when a check failed or errored, which gives `route` and `triggers` a gate for a pipeline. `--latest` keeps the newest report of each command and subject. (#74)
- `report` prints a scorecard with one line per memory file, rule, subagent and skill: `followed` and `effect` from `obey` and `compare`, `reached` from `route` and `triggers`, each from 0 to 100, and a score that is their plain mean. `--config <dir>` lists every item of the configuration, adds a `lint` dimension, and shows an item no report speaks about as `not measured`, without a score. With `--config` and no path it lists the configuration alone. `--min-score N` fails the report when a measured item scores under N. The page reads like the output of a test runner and shows one table row per item, with a filter, a search and an order by any column, and the JUnit file carries the scorecard as a testsuite named `items`. (#74)
- `report` gives each item one action, with the reason: `remove` when the runs without it did better, `improve` when it has a lint finding, a failed prompt or a score under `--min-score`, `retest` when no difference was found, `measure` when no eval covers it, and `keep` otherwise. With `--config` each item also shows its `context`, the characters it loads in every session. (#74)

### Changed

- `lint --config` reads the skills of the configuration: `skill-frontmatter` for a `SKILL.md` without a name or a description, `skill-frontmatter-yaml` when only Claude Code can read it, `skill-description-length` over 1,024 characters, `skill-name` when the name is not the one of its directory, `duplicate-skill`, and `skill-overlap` for two descriptions that would compete. In `report --config`, a skill now has the `lint` dimension, as the other items do. A configuration whose skills have a problem can fail a `lint --config` that passed before. (#81)
- `obey` on a suite with more than one artifact applies Holm's adjustment across them: a `helps` or `hurts` whose adjusted p-value is above 5% becomes `no clear difference`. The adjusted value is `p_value_holm` under `difference`, and the terminal says when the adjustment took a verdict back. A suite with one artifact is judged as before. (#78)
- `report` gives a `retest` the reason the runs showed: the same pass rate in both arms, or a difference that is not clear and about how many cases would settle it. Reports written before this version keep the old reason. (#78)

### Fixed

- An interval that ends at zero no longer reads as `helps` or `hurts`: the limit could come out as 1.4e-17 through floating point, and the verdict took that for a difference. Cases that cancel out now report a difference of exactly 0. (#84)

## [0.9.0] - 2026-12-06

### Added

- `obey <suite> --config <dir>` measures an agent configuration: `CLAUDE.md`, `AGENTS.md`, rules, subagents and skills, read from a project root or from a directory shaped like `~/.claude`. Each case names the `artifact` it tests, and runs with the whole configuration and with the configuration minus that file. The report gives, per artifact, how often it was followed with a 95% interval, the rate without it, the paired difference and the verdict, and the exit code follows `compare`, decided by the worst artifact. `validate <suite> --config <dir>` checks a suite without running it. (#62)
- Checks on what a run did and on the files it left, for `compare`, `regrade` and `obey`: `command` and `not_command` (a regex over every Bash command), `tool` and `not_tool` (a tool the agent called), `file_exists` and `file_regex` (a file in the run's working directory). Reports store the input of every tool call and the files the checks read, so `regrade` can grade them again. (#62)
- `route <suite> --config <dir>` measures whether a prompt reaches the part of the configuration written for it. `routing.yaml` lists prompts that name a subagent (`agent`) or a memory file or rule (`loads`) and say whether the prompt should reach it. The report gives hits per prompt and precision and recall per subagent and per file. Prompts run in a copy of `<suite>/files/`, and `validate <suite> --config <dir>` checks `routing.yaml` without a run. (#64)
- `lint --config <dir>` checks an agent configuration without a model call. It prints how many characters load in every session (memory files, rules without `paths`, and the descriptions of skills and subagents) and fails when the total is over `--budget`. It reports an `AGENTS.md` next to a `CLAUDE.md`, a rule whose frontmatter is not valid YAML, a subagent without `name` or `description`, two subagents with the same name or with overlapping descriptions, and, with `--repo <dir>`, a rule whose `paths` match no file in that project. (#67)

### Changed

- The project is now `agent-config-evals`: the repository, the package, the import name `agent_config_evals` and the command. The name `skill-evals` on PyPI belongs to another project, and the tool now measures memory files, rules and subagents as well as skills. The entries below this release keep the old name. The environment variable for live tests is `AGENT_CONFIG_EVALS_LIVE`, and the report meta key `skill_evals_version` is now `agent_config_evals_version`. (#70)
- `--allow-tools` with Bash, Write, Edit or NotebookEdit now confines the run: Bash goes into the Claude Code sandbox, with no network and no writes outside the run's directory, and the file tools refuse to write outside it. The run asks Claude Code to refuse to start where the sandbox is unavailable. `--no-sandbox` restores the old behaviour, for a skill whose commands need the network. (#62)
- `lint` with no directory and no `--config` now prints `error: give skill directories or --config, one of the two` in place of the argument parser's usage message. The exit code is still 2. (#67)

### Fixed

- The bundled `examples/zebra-probe` loads again. Its case was still named `case.yaml`, which 0.8.0 stopped reading, so every README command on the example exited with 1. (#61)

## [0.8.1] - 2026-12-03

No changes to the package. This release carries the README update to the default branch.

## [0.8.0] - 2026-12-03

### Added

- `--memory FILE` on `triggers`, `compare` and `optimize` writes the file as `CLAUDE.md` in the working directory of every agent run, in both arms. Repeat it to join several files in order. The judge and the description proposer run without it. The report meta records `memory_sha256`, so `diff` shows when the memory changed, and `compare` stops with an error when a case already ships a `CLAUDE.md` in `files/`. Some skills fire because a memory file tells the agent to use them, and without the file `triggers` measured the description alone. (#52)

### Removed

- skill-evals no longer reads `evals/cases/<name>/case.yaml`, deprecated in 0.7.0; rename each one to `outcome.yaml`. `validate` warns about a `case.yaml` in a case directory that has no `outcome.yaml`, and a `case.yaml` next to an `outcome.yaml` is no longer an error, since it may be a `claude plugin eval` case. (#48)

### Fixed

- `triggers` records why each run errored. Each prompt in the report has `error_reasons` (for example `{"error_max_budget_usd": 3}`), and the printed line names them. The report used to count errors with no reason, so a prompt whose runs all errored could not be debugged. (#53)

## [0.7.0] - 2026-12-02

### Changed

- Outcome cases live in `evals/cases/<name>/outcome.yaml`, and `new` writes that name. `claude plugin eval` loads every `case.yaml` under `evals/` as its own case, so a skill with both suites reported each skill-evals case as a load error. (#48)

### Deprecated

- `case.yaml` as the outcome case file. It still loads, `validate` warns about each one, and 0.8.0 stops reading it. A case directory with both names is an error. (#48)

### Fixed

- `validate`, `triggers`, `compare` and `optimize` accept a description with an unquoted `: `, which Claude Code loads and `lint` already reported only as a warning. `validate` prints the same warning on stderr and exits 0. (#46)

## [0.6.2] - 2026-12-02

### Changed

- `--claude-bin` has a help line, like every other option. (#43)
- Judge and proposer errors about an unreadable reply say "the reply" instead of "judge reply", since the proposer uses the same parser. (#40)

### Fixed

- `optimize` tells the proposer about dev prompts whose runs errored. Those runs count as wrong, and a prompt that should not fire and only errored used to leave the proposer with nothing to fix. (#40)
- `new` keeps backslashes and line breaks in `--description`. A Windows path such as `C:\temp\new` used to come back from `SKILL.md` with a tab and a line break in it. (#39)
- `regrade` stops with exit code 2 and says which cases are short when the two arms of a report hold a different number of runs per case. It used to crash with a `ValueError`. (#41)
- `--baseline` and `--neighbour` pointing at a directory without `SKILL.md` report `error: <path>: cannot be read` and exit 1 instead of crashing with a traceback. (#42)

## [0.6.1] - 2026-12-02

### Fixed

- `diff` reports a usage error, with exit code 2, when a report file is valid JSON but not an object, instead of crashing with a traceback (#33).
- `compare` refuses `--no-baseline` together with `--baseline` before any run, instead of crashing after the runs (#34).

## [0.6.0] - 2026-12-02

### Added

- `skill-evals optimize <skill> --max-cost-usd X` proposes descriptions from the misses on the dev trigger prompts, keeps one only when it makes more correct fire decisions on dev, and checks the winner once against the original on the test prompts, which the proposer never sees. It stops at an iteration limit, a patience limit, a required cost cap or a perfect dev score, and writes the winner next to the report without touching the skill (#29).
- `triggers --split test` and `optimize` count each other's looks at the same trigger test set (#29).

## [0.5.0] - 2026-12-02

### Added

- `split: dev|test` on trigger prompts and cases, and `--split dev|test|all` on `triggers` and `compare` (default `dev`). `validate` needs both kinds of trigger in each split and rejects a prompt that is in both; reports record the split and count earlier looks at the same test set (#21).
- `skill-evals regrade <compare.json> <skill>` grades the answers stored in a compare report with the current checks and judges, without running the agent, and refuses cases whose prompt or files changed (#19).
- Compare reports record a sha256 of each case's prompt and files, the judge model, and per run the cost, turns, model and skills invoked (#19).
- `known_good` and `known_bad` in a case: `validate` checks, without a model, that the correct answer passes every deterministic check and that each wrong answer fails one, and lists the wrong answers only a rubric could reject (#18).

### Changed

- `compare` exits 3 when the verdict is `no clear difference`, 4 when it is `hurts` and 5 when every run of an arm errored; before, it exited 0 whatever the verdict (#20).
- `validate` rejects unknown keys in `case.yaml` (#18).

### Fixed

- Two reports of the same command written in the same second no longer overwrite each other; report directories now carry microseconds (#25).

## [0.4.0] - 2026-12-02

### Changed

- `compare` counts a run that errors or times out as a failure of its arm in the pass rate and the verdict, and prints the rate over finished runs next to it; before, a version that timed out more often could tie with one that finished every run (#13).
- The `compare` interval now comes from a bootstrap over cases, paired between the arms, with repetitions resampled inside each case; before, every repetition counted as an independent case and the interval came out too narrow (#14).

## [0.3.0] - 2026-12-02

### Added

- A case can ship a `files/` directory, copied into the run's working directory (#8).
- `compare --baseline <dir>` compares against another version of the same skill instead of no skill, and refuses a baseline with the same files as the skill, such as a symlink to it (#8, #9).

### Fixed

- `--allow-tools` now grants the tool with `--allowedTools`; before, print mode still denied it and `compare` measured runs that could not use it. Reports count runs with a denied tool call (#7).

## [0.2.0] - 2026-12-02

### Added

- `skill-evals lint` checks a set of skills offline: description length, total description budget, overlapping descriptions, duplicate names and frontmatter that strict YAML rejects (#4).
- `triggers --neighbour` installs competing skills, and a negative prompt can name the `owner` that should win it; the report shows how often it did (#4).
- `compare` reports pass@1, pass@k and pass^k per case, mean tokens, turns and wall time per arm, and a verdict (`helps`, `hurts`, `no clear difference`) (#4).
- `preference` in a case runs a blind pairwise judge on the answers with and without the skill, judged in both orders (#4).
- `reference` in a case gives the judges the ground truth they need to grade (#4).
- `skill-evals calibrate` measures the rubric judge against human grades (agreement and Cohen's kappa) (#4).
- Every report carries a `meta` block (versions, model, hashes of the skill and the evals), and `skill-evals diff` compares two reports (#4).
- `-j/--jobs` runs several `claude` processes at a time (#4).
- Trigger fire rates come with a 95% Wilson interval (#4).

### Changed

- Judges run with no tools at all (`--tools ""`), so they grade the answer instead of inspecting their workspace (#4).

## [0.1.0] - 2026-12-02

### Added

- `skill-evals new` creates a skill directory with `SKILL.md`, `evals/triggers.yaml` and an example outcome case (#1).
- `skill-evals validate` reports each problem in a skill and its eval files with the file and field (#1).
- `skill-evals triggers` runs each trigger prompt through headless `claude` and reports how often the skill fired, with precision and recall (#1).
- `skill-evals compare` runs outcome cases with and without the skill and reports the pass-rate difference with a 95% bootstrap interval (#1).
- Deterministic checks (`contains`, `not_contains`, `regex`, `not_regex`) and an LLM `rubric` check graded through `claude` (#1).
- Runs block Bash, Write, Edit, NotebookEdit, WebFetch and WebSearch by default, and reports sum the cost of every run, judge calls included (#1).

[Unreleased]: https://github.com/paulohenriquevn/agent-config-evals/compare/v0.11.0...HEAD
[0.11.0]: https://github.com/paulohenriquevn/agent-config-evals/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/paulohenriquevn/agent-config-evals/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/paulohenriquevn/agent-config-evals/compare/v0.8.1...v0.9.0
[0.8.1]: https://github.com/paulohenriquevn/agent-config-evals/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/paulohenriquevn/agent-config-evals/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/paulohenriquevn/agent-config-evals/compare/v0.6.2...v0.7.0
[0.6.2]: https://github.com/paulohenriquevn/agent-config-evals/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/paulohenriquevn/agent-config-evals/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/paulohenriquevn/agent-config-evals/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/paulohenriquevn/agent-config-evals/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/paulohenriquevn/agent-config-evals/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/paulohenriquevn/agent-config-evals/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/paulohenriquevn/agent-config-evals/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/paulohenriquevn/agent-config-evals/releases/tag/v0.1.0
