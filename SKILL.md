---
name: codex-insights
description: Use when the user asks for Codex usage analytics, an /insights-like report, recent session patterns, tool usage summaries, workflow friction, project focus, or suggestions based on local ~/.codex session JSONL logs.
---

# Codex Insights

## Quick Start

Run the bundled script:

```bash
python3 /Users/fiona/.codex/skills/codex-insights/scripts/codex_insights.py --days 30
```

The script writes:

- `/Users/fiona/.codex/usage-insights/report.html`
- `/Users/fiona/.codex/usage-insights/report.json`

After running it, read `report.json` for exact numbers and summarize the high-signal patterns for the user. Link the HTML report path so the user can open the full report.

## Deep Skill Mining

The report now includes a deterministic deep-mining layer inspired by Claude Code-style insight prompts:

- `deep_patterns.correction_signals`: repeated user corrections such as "not good enough", "go deeper", "reference Claude Code", or "supplement this".
- `deep_patterns.deep_sample_sessions`: high-information sessions selected from the analyzed set by interaction/tool volume, with prompt examples and correction markers.
- `deep_patterns.skill_candidates`: 3-7 frequency-validated rules that can be copied into `~/.codex/AGENTS.md`, a project `AGENTS.md`, or a focused Codex skill.

When summarizing this section, prefer the skill candidates over generic suggestions. Mention the session-frequency evidence and only recommend saving a rule when it appears in at least two sessions or is tied to an explicit user correction.

## Model Narrative Layer

Use this when the user wants Claude-Code-style narrative depth:

```bash
python3 /Users/fiona/.codex/skills/codex-insights/scripts/codex_insights.py --days 30 --llm-context
```

This also writes:

- `/Users/fiona/.codex/usage-insights/llm-context.json`
- `/Users/fiona/.codex/usage-insights/llm-prompt.md`

Read `llm-prompt.md`, use `llm-context.json` as the only evidence, and produce JSON matching the prompt schema. Write it to:

```text
/Users/fiona/.codex/usage-insights/llm-insights.json
```

Then rerun the script. If `llm-insights.json` exists, the HTML report renders a `Model Narrative` section above the deterministic evidence sections.

## Options

Use `--days N` for a recent window. Default is 30 days.

Use `--all` to include all discovered sessions.

Use `--limit N` to cap parsed session files after date filtering. Default is 1000. Use `--limit 0` for no cap.

Use `--output-dir PATH` to write reports somewhere else.

Use `--no-archived` to skip `/Users/fiona/.codex/archived_sessions`.

Use `--include-browser` to also scan `/Users/fiona/.codex/browser/sessions`.

Use `--llm-context` to write the compact context and model prompt for narrative synthesis.

Use `--llm-insights PATH` to render a specific model-authored JSON file instead of the default `llm-insights.json`.

## Interpretation Guidance

Treat the script as deterministic evidence, not a complete behavioral diagnosis. It extracts and classifies:

- session counts, message counts, active days, and rough duration
- project focus from session `cwd`
- tool-call and shell-command frequency
- prompt categories from keyword heuristics
- tool-output error signals
- recent prompts and recent sessions

When presenting results, separate measured facts from your interpretation. If a classification seems noisy, say that it is heuristic and point to the underlying counts.

## Useful Follow-Ups

If the user asks for deeper insights, read `report.json` and synthesize:

- repeated workflows that should become skills
- repeated instructions that belong in `AGENTS.md`
- common tool failures that suggest environment or permission fixes
- project areas that dominate recent sessions
- prompt patterns that produce good or poor outcomes

Do not read or paste entire session transcripts unless the user explicitly asks. Prefer aggregate evidence and short prompt examples.
