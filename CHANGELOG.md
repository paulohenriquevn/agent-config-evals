# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-02

### Added

- `skill-evals new` creates a skill directory with `SKILL.md`, `evals/triggers.yaml` and an example outcome case (#1).
- `skill-evals validate` reports each problem in a skill and its eval files with the file and field (#1).
- `skill-evals triggers` runs each trigger prompt through headless `claude` and reports how often the skill fired, with precision and recall (#1).
- `skill-evals compare` runs outcome cases with and without the skill and reports the pass-rate difference with a 95% bootstrap interval (#1).
- Deterministic checks (`contains`, `not_contains`, `regex`, `not_regex`) and an LLM `rubric` check graded through `claude` (#1).
- Runs block Bash, Write, Edit, NotebookEdit, WebFetch and WebSearch by default, and reports sum the cost of every run, judge calls included (#1).

[Unreleased]: https://github.com/paulohenriquevn/skill-evals/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/paulohenriquevn/skill-evals/releases/tag/v0.1.0
