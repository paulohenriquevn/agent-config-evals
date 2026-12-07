# How agent-config-evals compares with other tools

Read on 2026-12-07. This page compares what each tool's documentation says it does. We ran none of the other tools, so nothing here says which one measures better on the same suite.

## How to read the tables

- `yes`: the pages listed for that tool describe the capability.
- `partial`: something close exists, and the note says what.
- `no (stated)`: the documentation itself says the tool does not do it.
- `not found`: the pages we read do not mention it. The product may still have it.

Every quote under "Sources" was copied from the page on 2026-12-07. Thirteen of them were searched again in the downloaded files and all thirteen were there; the others were checked once.

The column for agent-config-evals describes version 0.11.0 plus the changes on `develop` that day.

## Tools that evaluate skills or agent configuration

| Capability | agent-config-evals | `claude plugin eval` and `/skill-doctor` | Anthropic skill-creator | promptfoo | Tessl |
|---|---|---|---|---|---|
| a. Runs with and without one item | yes: skill, memory file, rule, subagent | partial: the whole plugin; memory files cannot be the item | yes: one skill | partial: one version of a skill against another | yes: skill and context files |
| b. Repeats, with an interval or test on the difference | yes: paired bootstrap, 95% interval | repeats yes; interval not found | repeats and spread per arm; interval on the difference not found | repeats yes; interval not found | repeats and spread; no (stated) for a test |
| c. Whether the item fires | yes: skills, subagents and rules | yes: skills | yes: skills | yes: skills | yes: skills, Claude only |
| d. Judge checked against human grades | yes: agreement and kappa | not found | not found | not found | not found |
| e. Output for CI | JSON, JUnit, exit codes | JSON and exit codes; JUnit not found | not found | JSON, JUnit, exit codes | JSON; exit code documented for review, not for eval |
| f. Score and action per item | yes: keep, improve, remove, measure, retest | partial: usage based, from `/skill-doctor` | not found | not found | partial: a static review score |
| g. Context cost per item | partial: characters loaded in every session, by kind | yes: tokens per plugin component and per skill | not found | not found | not found |
| h. Regression against an earlier run | partial: two runs, no series | not found | partial: previous iteration | partial: diff against another eval | yes |
| i. Drafted cases | yes: cases and subagent routing prompts | yes | yes | yes (beta) | yes |
| j. Agents and isolation | Claude Code; fresh directory, tools blocked by default, Claude Code sandbox for Bash | Claude Code; OS sandbox for Bash | Claude; sandbox not found | six agent providers; "it isn't a sandbox" | hosted; several agents |
| k. Cases needed for a verdict | yes: `power` | not found | not found | not found | not found |
| l. Correction for several comparisons | yes: Holm across the files of one `obey` run | not found | not found | not found | not found |
| m. Few runs or few cases | yes: exact paired test under 3 runs | prose caution | not found | not found | partial: shows `(n=2 of 3)` |

## General evaluation platforms

These three are frameworks for any model evaluation. A with and without comparison of one skill can be built on them by hand; none of the pages we read ships it.

| Capability | Inspect AI | LangSmith | Braintrust |
|---|---|---|---|
| a. Runs with and without one item | not found as a feature | not found | not found |
| b. Repeats, with an interval or test on the difference | repeats, standard error and interval per arm; on the difference not found | repeats and standard deviation | repeats; interval not found |
| c. Whether the item fires | not found | not found | not found |
| d. Judge checked against human grades | partial: agreement between judges | yes: percent agreement | guidance only |
| e. Output for CI | JSON; JUnit and exit codes not found | partial: pytest integration | JSON and exit code; JUnit not found |
| f. Score and action per item | not found | not found | not found |
| g. Context cost per item | not found | not found | not found |
| h. Regression against an earlier run | not found | yes | yes |
| i. Drafted cases | not found | yes | yes, from logs |
| j. Agents and isolation | six coding agents; Docker sandboxes built in | not found | partial: syncs results from Harbor |
| k. Cases needed for a verdict | not found | not found | not found |
| l. Correction for several comparisons | not found | not found | not found |
| m. Few runs or few cases | partial: a Wilson interval you choose yourself | not found | not found |

## Open source tools found by search

A search on 2026-12-07 turned up smaller projects with the same aim. We read only the README or the PyPI page of each, so this list is thinner than the tables above.

- **ablate-cli** (Apache-2.0, https://pypi.org/project/ablate-cli/). Compares two versions of a `CLAUDE.md` and attributes the difference to sections. "Every interval comes from one engine: a paired cluster bootstrap with BCa". "Below 8 tasks there is no confidence interval at all." `ablate cost` gives "Per-section token cost". "No LLM judge, anywhere". It has an `EQUIVALENT` verdict for an interval inside a margin, which agent-config-evals does not have.
- **skill-eval-harness** (MIT, https://github.com/adewale/skill-eval-harness). "runs the same case, model, and repetition with and without the skill". "Each paired lift also carries an `interval` (the sign-flip test inverted into a 95% confidence interval, unbounded below six paired cases". Its README also lists a judge scored against human labels with Cohen's kappa, JUnit output, trigger rates per agent and model, an append-only history, and runners for Claude, Codex, Gemini CLI and Mistral Vibe. On documentation alone this is the closest tool to agent-config-evals, and it covers more agents.
- **agent-skill-eval** (https://pypi.org/project/agent-skill-eval/). With and without the skill on Claude Code, Codex and OpenCode, a container backend, JUnit output.
- **NVIDIA SkillEvaluator** (https://docs.nvidia.com/skills/skillevaluator/cli-reference.md). "the provider-native agent runs in Docker with and without the skill"; SARIF and JUnit reports. Licence not checked.
- **harness-eval** (https://pypi.org/project/harness-eval/). A linter for agent configuration, with no runs.
- **md-evals**, **skill-eval**, **waza**, **skill-ab-eval**: README read, capabilities not checked one by one.

Power analysis and a correction for several comparisons did not turn up in the ablate-cli page or in the skill-eval-harness README when we searched them for "power", "Holm", "Bonferroni" and "multiple". That is a text search of two files and no more than that.

## Where other tools do more

- **More agents.** promptfoo, Inspect AI, Tessl, skill-eval-harness and agent-skill-eval run agents other than Claude Code. agent-config-evals runs Claude Code only.
- **Container isolation.** Inspect AI, NVIDIA SkillEvaluator and agent-skill-eval run the agent in a container. agent-config-evals relies on a temporary directory, blocked tools and the Claude Code sandbox.
- **Token cost per item.** `claude plugin details` and `ablate cost` report tokens per component or section. agent-config-evals counts characters by kind of file.
- **History.** LangSmith, Braintrust, Tessl and skill-eval-harness keep more than two runs. agent-config-evals compares two.
- **Attribution inside a file.** ablate-cli attributes a difference to sections of a `CLAUDE.md`. agent-config-evals treats each file as one item.
- **An equivalence verdict.** ablate-cli can say two configurations are equivalent within a margin. agent-config-evals says `no clear difference`, which is weaker.

## What we can and cannot claim

In the pages read on 2026-12-07, agent-config-evals is the only tool of the fifteen above whose documentation shows all four of these together: a paired interval on the difference, an exact test that takes over under 3 runs, Holm's adjustment across the files of a run, and a command that says how many cases a verdict needs before any run. That is a statement about documented features on one date. It is not a claim to be the best tool, and "not found" is not "absent".

The evidence behind our own numbers:

- **Observed.** Simulations in the test suite check the interval, the exact test and `power` against experiments with a known answer. The README gives the designs and the dates.
- **Observed.** We applied the same statistics to the per-cell results that SWE-Skills-Bench publishes (arXiv 2603.15401, 98 skills, Claude Code with Haiku 4.5). The exact test marks 4 skills at 5%, the same ones the paper stars, and none after Holm's adjustment. The paper's text has no mention of a correction for multiple comparisons.
- **Observed, not reproducible by others.** The 22 skills in the README are private.

What is missing:

- We ran the agent on one of the 98 skills of SWE-Skills-Bench, `viper-configuration`, on 2026-12-07 ([results](swe-skills-bench/README.md)). A second skill stopped at four of its ten tasks and has no verdict. The other 96 and every other public benchmark were not run. The reanalysis above uses the authors' published results.
- We have not run any other tool on the same suite, so there is no measured comparison of verdicts, cost or time.
- Nobody outside this project has reproduced our results.

## Papers behind the method

- Miller, "Adding Error Bars to Evals" (https://arxiv.org/abs/2411.00640): "conducting statistical inference on the question-level paired differences, rather than the population-level summary statistics" and "Using power analysis to determine whether an eval (or a random subsample) is capable of testing a hypothesis of interest".
- Bowyer, Aitchison and Ivanova, "Position: Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints" (https://arxiv.org/abs/2503.01747): "CLT-based methods perform very poorly, usually dramatically underestimating uncertainty". This is why agent-config-evals uses a bootstrap and an exact test, and checks both by simulation.
- Anthropic, "Demystifying evals for AI agents" (https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents): "LLM-as-judge graders should be closely calibrated with human experts".
- Gloaguen et al., "Evaluating AGENTS.md" (https://arxiv.org/abs/2602.11988): "providing context files does not generally improve task success rates, while increasing inference cost by over 20% on average."
- Han et al., SWE-Skills-Bench (https://arxiv.org/abs/2603.15401): "92 of 98 skills have no statistically significant effect".

## Sources

Pages read on 2026-12-07, with the quotes the tables rest on.

### `claude plugin eval` and `/skill-doctor`

https://code.claude.com/docs/en/plugin-evals.md, https://code.claude.com/docs/en/plugins/measure.md, https://code.claude.com/docs/en/skills.md

- a: "a case's runs are repeated with no plugin loaded, and you get two scores, `WITH` and `W/OUT`." and "no `.claude/` directory, `CLAUDE.md`, or `.mcp.json` loads from above the workspace or inside it".
- b: "each case runs three times by default."
- c: "This passes when Claude invoked that skill at least once during the run".
- d: "A judge model votes PASS on the rubric in at least two of three votes."
- e: "`aggregate-result.json`, and `--json` output, is a versioned document with `schemaVersion: 1` for CI scripts to parse." and "The with-minus-without delta is reported but never changes the exit code".
- f: "It flags skills in the listing that have never been invoked and says where to turn them off."
- g: "each row splits one skill, agent, or command into its always-on share and its on-invoke cost".
- i: "`claude plugin eval init` asks you about your plugin, proposes the cases and graders, tries them, and writes the files."
- j: "When you grant `Bash` in any form, every command runs under Claude Code's OS-level sandbox."
- m: "A single run is noisy, so confirm any change at the default three runs before you trust it."

### Anthropic skill-creator

https://raw.githubusercontent.com/anthropics/skills/main/skills/skill-creator/SKILL.md and the skill-creator section of https://code.claude.com/docs/en/skills.md

- a: "For each test case, spawn two subagents in the same turn", one with the skill and one without.
- b: "with pass_rate, time, and tokens for each configuration, with mean ± stddev and the delta."
- c: "running each query 3 times to get a reliable trigger rate".
- h: "For iteration 2+, also pass `--previous-workspace <workspace>/iteration-<N-1>`".
- i: "Create 20 eval queries", some that should trigger and some that should not.

### promptfoo

Documentation source at https://github.com/promptfoo/promptfoo/tree/main/site/docs: `guides/test-agent-skills`, `guides/evaluate-coding-agents`, `configuration/outputs`, `usage/command-line`, `configuration/expected-outputs/deterministic`, `usage/web-ui`.

- a: "Keep the model, task files, and permissions the same, swap only the `SKILL.md`, and compare the results."
- b: "Add `--repeat 3` when you want a better sample of nondeterministic agent behavior."
- c: "The `skill-used` assertion checks normalized provider skill metadata rather than the model's final output."
- e: "promptfoo eval --output results.junit.xml" and "The `eval` command will return exit code `100` when there is at least 1 test case failure".
- h: "Diff against another eval".
- i: "BETA: Generate synthetic test cases based on existing prompts and variables."
- j: "A workspace keeps calls from affecting each other, but it isn't a sandbox."

### Tessl

Under https://docs.tessl.io/: `improving-your-skills/evaluate-skill-quality-using-scenarios`, `reading-evaluation-results`, `comparing-with-test-variants`, `reviewing-skills`, and `reference/cli-commands`.

- a: "By default, an evaluation runs an agent on real tasks twice, once without the skill and once with it, then scores the difference."
- b: "Comparing standard deviations is useful for spotting uncertainty, but it does not replace a statistical test of the difference."
- c: "Only the `claude` agent reports activation."
- f: "A review produces an overall score from 0 to 100, a weighted average of three components".
- h: "Scenarios are saved with the skill, so they become a regression test you re-run after every change."
- i: "Each generated scenario is put through a feasibility check on the server."
- k: "Start with at least three repeats when you intend to share a conclusion."
- m: "a cell includes a count such as `(n=2 of 3)`."

### Inspect AI

https://inspect.aisi.org.uk/ (`metrics`, `agent-bridge`, `sandboxing`, `options`, `eval-logs`) and https://meridianlabs-ai.github.io/inspect_swe/

- b: "Number of times to repeat each sample (defaults to 1)." and "The stderr() metric supports computing clustered standard errors via the `cluster` parameter."
- d: "Krippendorff's α coefficient of inter-rater agreement across multiple judges or scorers."
- j: "makes software engineering agents like Claude Code, Codex CLI, Gemini CLI, Kimi Code, OpenCode, and Mini SWE Agent available as standard Inspect agents." and "Support for Docker sandboxes is built in".
- m: "remain well calibrated for small samples and proportions near 0 or 1."

### LangSmith

Under https://docs.langchain.com/langsmith/: `repetition`, `improve-judge-evaluator-feedback`, `compare-experiment-results`, `analyze-an-experiment`, `pytest`, `manage-datasets-in-application`, `skills`.

- b: "view the standard deviation across repetitions."
- d: "The alignment score is the percentage of examples where the evaluator's judgment matches that of the human expert."
- h: "red highlights runs that *regressed* on any feedback key against your source experiment".
- i: "This will use an LLM to create synthetic examples."

### Braintrust

Under https://docs.braintrust.dev/: `evaluate/compare-experiments`, `evaluate/run-in-ci`, `evaluate/advanced-evaluations`, `evaluate/best-practices`, `best-practices/scorers`, `evaluate/remote-evals`, `integrations/sdk-integrations/harbor`.

- b: "Run each input multiple times to measure variance and get more robust scores."
- d: "Compare the results with human spot checks to make sure they are aligned."
- e: "`bt eval` returns a non-zero exit code if any eval throws an exception."
- h: "adds score deltas to every row, with improvements highlighted in green and regressions in red."
- j: "Braintrust's native Harbor job plugin syncs evaluation results".

## Not verified

- https://code.claude.com/docs/en/skill-doctor.md returns 404; `/skill-doctor` is documented inside the two pages above.
- The promptfoo site's `.md` URLs return 404, so the quotes come from the repository source. Three of them were confirmed on the rendered guide page.
- Not read: agentskills.io on evaluating skills, the skill-creator announcement, LangSmith's trajectory evals and Sandboxes reference, promptfoo's sandboxed code evals guide, the output of `tessl eval run --list-agents`, and the skill-creator copy in `anthropics/claude-plugins-official`.
- Seen in a search summary only and not opened: Packmind context-evaluator, agents-md-evals, agent-context-md, SkillsBench (arXiv 2602.12670) and SkillBuffBench (arXiv 2611.22017).
- Prices, speed and the quality of each tool's verdicts.
