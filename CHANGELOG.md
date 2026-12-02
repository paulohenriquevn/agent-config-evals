# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `skill-evals new` creates a skill directory with `SKILL.md`, `evals/triggers.yaml` and an example outcome case.
- `skill-evals validate` reports each problem in a skill and its eval files with the file and field.
- `skill-evals triggers` runs each trigger prompt through headless `claude` and reports how often the skill fired, with precision and recall.
- `skill-evals compare` runs outcome cases with and without the skill and reports the pass-rate difference with a 95% bootstrap interval.
- Deterministic checks (`contains`, `not_contains`, `regex`, `not_regex`) and an LLM `rubric` check graded through `claude`.
- Runs block Bash, Write, Edit, NotebookEdit, WebFetch and WebSearch by default, and reports sum the cost of every run, judge calls included.
