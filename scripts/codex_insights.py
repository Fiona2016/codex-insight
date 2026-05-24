#!/usr/bin/env python3
"""Generate a local Codex usage insights report.

The script reads Codex JSONL session logs, extracts deterministic usage
statistics, and writes a self-contained HTML report plus structured JSON.
It can also write a compact LLM context/prompt. If an llm-insights.json file
is present, the HTML report renders that model-authored narrative layer.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


CODEX_HOME = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")).expanduser()
DEFAULT_OUTPUT_DIR = CODEX_HOME / "usage-insights"


@dataclass
class Session:
    session_id: str
    path: str
    source: str
    started_at: str = ""
    ended_at: str = ""
    cwd: str = ""
    originator: str = ""
    cli_version: str = ""
    model_provider: str = ""
    git_branch: str = ""
    git_repo: str = ""
    user_messages: int = 0
    assistant_messages: int = 0
    tool_calls: Counter[str] = field(default_factory=Counter)
    tool_errors: Counter[str] = field(default_factory=Counter)
    shell_commands: Counter[str] = field(default_factory=Counter)
    shell_samples: list[str] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)
    assistant_notes: list[str] = field(default_factory=list)
    files: Counter[str] = field(default_factory=Counter)
    categories: Counter[str] = field(default_factory=Counter)
    duration_minutes: float = 0.0


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        if value.endswith("Z"):
            value = value[:-1] + "+00:00"
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def short_text(text: str, limit: int = 220) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "..."


def text_blocks(content: Any, input_type: str, output_type: str) -> list[str]:
    if isinstance(content, str):
        return [content]
    if not isinstance(content, list):
        return []
    result: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") in {input_type, output_type, "text"}:
            text = block.get("text")
            if isinstance(text, str):
                result.append(text)
    return result


def is_user_prompt(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    skip_prefixes = (
        "<environment_context>",
        "# Context from my IDE setup:",
        "# In app browser:",
        "# AGENTS.md instructions",
        "<permissions instructions>",
        "<app-context>",
        "<skills_instructions>",
        "<plugins_instructions>",
        "Response MUST end with",
        "```markdown\n## Session Handoff",
    )
    return not stripped.startswith(skip_prefixes)


def classify_text(text: str) -> list[str]:
    lower = text.lower()
    checks: list[tuple[str, tuple[str, ...]]] = [
        ("debug/investigate", ("bug", "error", "failed", "无法", "失败", "为什么", "排查", "看下", "查看")),
        ("implement/change", ("实现", "新增", "修改", "fix", "add", "build", "改造", "复刻")),
        ("review", ("review", "cr ", "/cr", "代码审查", "审查")),
        ("git/pr", ("commit", "branch", "pr", "pull request", "merge", "rebase", "分支", "提交")),
        ("docs/report", ("doc", "readme", "summary", "report", "日报", "周报", "总结", "文档")),
        ("frontend/ui", ("ui", "css", "style", "页面", "组件", "交互", "figma")),
        ("data/analysis", ("sql", "数据", "统计", "分析", "chart", "dashboard")),
        ("automation", ("automation", "定时", "每天", "remind", "monitor", "自动")),
        ("setup/config", ("install", "config", "配置", "初始化", "setup", "环境")),
        ("research/explain", ("怎么实现", "原理", "架构", "explain", "how does", "where is")),
    ]
    labels = [label for label, words in checks if any(word in lower for word in words)]
    return labels or ["general"]


def parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def normalize_shell_command(args: dict[str, Any]) -> str:
    cmd = args.get("cmd")
    if isinstance(cmd, str):
        return cmd.strip()
    command = args.get("command")
    if isinstance(command, str):
        return command.strip()
    if isinstance(command, list):
        parts = [str(part) for part in command]
        if len(parts) >= 3 and parts[0] in {"bash", "zsh", "sh"} and parts[1] in {"-lc", "-c"}:
            return parts[2].strip()
        return " ".join(parts).strip()
    return ""


def command_family(command: str) -> str:
    stripped = command.strip()
    if not stripped:
        return "shell"
    match = re.match(r"(?:cd\s+[^&;]+\s*&&\s*)?([A-Za-z0-9_./-]+)", stripped)
    if not match:
        return "shell"
    first = Path(match.group(1)).name
    return first or "shell"


FILE_RE = re.compile(r"(?<![\w.-])(?:[~./A-Za-z0-9_-][\w./@+\- ]+\.(?:ts|tsx|js|jsx|py|go|rs|java|md|json|yaml|yml|css|less|scss|html|sql|sh|toml|tsx?))(?![\w.-])")


def collect_file_mentions(text: str) -> list[str]:
    result: list[str] = []
    for match in FILE_RE.finditer(text):
        candidate = match.group(0).strip().strip("'\"`),.;:")
        if len(candidate) <= 180 and "/" in candidate:
            result.append(candidate)
    return result


def output_failed(payload: dict[str, Any]) -> tuple[bool, str]:
    output = payload.get("output")
    if isinstance(output, str):
        try:
            parsed = json.loads(output)
            if isinstance(parsed, dict):
                metadata = parsed.get("metadata")
                if isinstance(metadata, dict) and metadata.get("exit_code") not in (None, 0):
                    return True, f"exit {metadata.get('exit_code')}"
                # Structured successful command output often contains words such
                # as "error" in source code or logs; do not classify it as a
                # tool failure unless metadata proves failure.
                if metadata is not None:
                    return False, ""
        except json.JSONDecodeError:
            pass
        lower = output.lower()
        hard_failure_tokens = (
            "execution error:",
            "failed in sandbox",
            "sandbox denied",
            "permission denied",
            "traceback (most recent call last)",
            "module not found",
            "no such file or directory",
        )
        if any(token in lower for token in hard_failure_tokens) or re.search(r"\bexit code[: ]+\d+", lower):
            return True, "error output"
    return False, ""


def scan_session_file(path: Path, source: str) -> Session | None:
    session = Session(session_id=path.stem.replace("rollout-", ""), path=str(path), source=source)
    started: datetime | None = None
    ended: datetime | None = None
    call_tools: dict[str, str] = {}

    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None

    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue

        ts = parse_time(record.get("timestamp"))
        if ts:
            started = ts if started is None else min(started, ts)
            ended = ts if ended is None else max(ended, ts)

        payload = record.get("payload")
        if not isinstance(payload, dict):
            continue

        if record.get("type") == "session_meta":
            meta = payload
            session.session_id = str(meta.get("id") or session.session_id)
            session.started_at = str(meta.get("timestamp") or record.get("timestamp") or "")
            session.cwd = str(meta.get("cwd") or "")
            session.originator = str(meta.get("originator") or "")
            session.cli_version = str(meta.get("cli_version") or "")
            session.model_provider = str(meta.get("model_provider") or "")
            git = meta.get("git")
            if isinstance(git, dict):
                session.git_branch = str(git.get("branch") or "")
                session.git_repo = str(git.get("repository_url") or "")
            continue

        if record.get("type") != "response_item":
            continue

        ptype = payload.get("type")
        if ptype == "message":
            role = payload.get("role")
            if role == "user":
                texts = [text for text in text_blocks(payload.get("content"), "input_text", "output_text") if is_user_prompt(text)]
                if texts:
                    session.user_messages += 1
                    for text in texts:
                        session.prompts.append(short_text(text))
                        session.categories.update(classify_text(text))
                        session.files.update(collect_file_mentions(text))
            elif role == "assistant":
                texts = text_blocks(payload.get("content"), "input_text", "output_text")
                if texts:
                    session.assistant_messages += 1
                    session.assistant_notes.extend(short_text(text) for text in texts[:2])
                    for text in texts:
                        session.files.update(collect_file_mentions(text))

        elif ptype in {"function_call", "custom_tool_call"}:
            name = str(payload.get("name") or "tool")
            call_id = str(payload.get("call_id") or "")
            if call_id:
                call_tools[call_id] = name
            session.tool_calls[name] += 1
            args = parse_tool_arguments(payload.get("arguments", payload.get("input")))

            command = normalize_shell_command(args)
            if command:
                family = command_family(command)
                session.shell_commands[family] += 1
                if len(session.shell_samples) < 8:
                    session.shell_samples.append(short_text(command, 160))
                session.files.update(collect_file_mentions(command))

            for key in ("file_path", "path", "source", "target"):
                value = args.get(key)
                if isinstance(value, str):
                    session.files.update(collect_file_mentions(value))

            patch = args.get("input") if isinstance(args.get("input"), str) else payload.get("input")
            if isinstance(patch, str):
                session.files.update(collect_file_mentions(patch))

        elif ptype in {"function_call_output", "custom_tool_call_output"}:
            call_id = str(payload.get("call_id") or "")
            tool = call_tools.get(call_id, "tool")
            failed, reason = output_failed(payload)
            if failed:
                session.tool_errors[reason or tool] += 1

    if not session.started_at and started:
        session.started_at = started.isoformat()
    if ended:
        session.ended_at = ended.isoformat()
    if started and ended:
        session.duration_minutes = round(max(0.0, (ended - started).total_seconds() / 60), 2)

    if session.user_messages == 0 and session.assistant_messages == 0 and not session.tool_calls:
        return None
    return session


def discover_session_files(codex_home: Path, include_archived: bool, include_browser: bool) -> list[tuple[Path, str]]:
    roots: list[tuple[Path, str]] = [(codex_home / "sessions", "sessions")]
    if include_archived:
        roots.append((codex_home / "archived_sessions", "archived"))
    if include_browser:
        roots.append((codex_home / "browser" / "sessions", "browser"))

    files: list[tuple[Path, str]] = []
    for root, source in roots:
        if not root.exists():
            continue
        for path in root.rglob("*.jsonl"):
            files.append((path, source))
    files.sort(key=lambda item: item[0].stat().st_mtime if item[0].exists() else 0, reverse=True)
    return files


def filter_files(files: list[tuple[Path, str]], days: int | None, limit: int | None) -> list[tuple[Path, str]]:
    if days is not None:
        cutoff = datetime.now().timestamp() - days * 86400
        files = [(path, source) for path, source in files if path.stat().st_mtime >= cutoff]
    if limit is not None and limit > 0:
        files = files[:limit]
    return files


def pct(part: int, total: int) -> int:
    return int(round((part / total) * 100)) if total else 0


def project_name(cwd: str) -> str:
    if not cwd:
        return "(unknown)"
    path = Path(cwd)
    parts = path.parts
    for marker in ("workspace", "Downloads", "Documents"):
        if marker in parts:
            idx = parts.index(marker)
            if idx + 2 < len(parts):
                return "/".join(parts[idx + 1 : idx + 3])
            if idx + 1 < len(parts):
                return parts[idx + 1]
    return path.name or cwd


INSTRUCTION_PATTERNS: list[dict[str, Any]] = [
    {
        "key": "git-status-before-editing",
        "phrases": ("git status", "branch/status", "当前分支", "changed files", "改动文件"),
        "addition": "Before editing, inspect the current branch and changed files, then mention unrelated worktree changes explicitly.",
        "prompt_scaffold": "Add under 'Git hygiene' in AGENTS.md.",
    },
    {
        "key": "run-verification",
        "phrases": ("npm test", "pnpm test", "pytest", "go test", "跑测试", "运行测试", "verify", "验证"),
        "addition": "After code changes, run the relevant verification command and report the exact command and result.",
        "prompt_scaffold": "Add under 'Verification' in AGENTS.md.",
    },
    {
        "key": "trace-before-editing",
        "phrases": ("trace", "数据流", "调用链", "先排查", "先看", "不要直接改", "先梳理"),
        "addition": "For debugging, trace the data/control flow and name the likely failure point before editing.",
        "prompt_scaffold": "Add under 'Debugging' in AGENTS.md.",
    },
    {
        "key": "review-findings-first",
        "phrases": ("review", "代码审查", "cr ", "/cr", "findings", "severity"),
        "addition": "For review tasks, lead with findings ordered by severity and include file/line evidence before summaries.",
        "prompt_scaffold": "Add under 'Code Review' in AGENTS.md.",
    },
    {
        "key": "docs-with-evidence",
        "phrases": ("日报", "周报", "总结", "report", "summary", "anchor", "evidence", "证据"),
        "addition": "For summaries and reports, anchor claims to commits, files, PRs, or session evidence instead of inferred intent.",
        "prompt_scaffold": "Add under 'Reports' in AGENTS.md.",
    },
]


CORRECTION_PATTERNS: list[dict[str, Any]] = [
    {
        "key": "output-not-good-enough",
        "phrases": ("不太好", "不好", "不对", "不是", "不符合", "不是这个意思", "没理解"),
        "signal": "User corrected the output quality or direction.",
        "recommendation": "When the user rejects a result, extract the underlying preference and preserve it as a future rule candidate.",
    },
    {
        "key": "needs-deeper-analysis",
        "phrases": ("深入", "深一点", "再挖掘", "挖掘", "不够深入", "更深入"),
        "signal": "User asked for deeper analysis instead of surface-level suggestions.",
        "recommendation": "For insight tasks, require cross-session frequency evidence and discard one-off or obvious observations.",
    },
    {
        "key": "benchmark-reference",
        "phrases": ("参考", "对标", "类似", "claude code", "claude", "怎么给出"),
        "signal": "User asked to compare against a reference implementation or benchmark behavior.",
        "recommendation": "When a benchmark is named, inspect it first and describe concrete differences before implementing changes.",
    },
    {
        "key": "iterate-and-supplement",
        "phrases": ("补充", "优化一下", "再优化", "继续", "好很多", "可以再", "再来"),
        "signal": "User iterated on a previous result rather than starting a new task.",
        "recommendation": "For follow-up requests, retain the previous output shape and only deepen or sharpen the weak sections.",
    },
]


def mine_instruction_patterns(sessions: list[Session]) -> list[dict[str, Any]]:
    mined: list[dict[str, Any]] = []
    for pattern in INSTRUCTION_PATTERNS:
        session_ids: set[str] = set()
        matched_sessions: list[Session] = []
        examples: list[str] = []
        projects: Counter[str] = Counter()
        phrases = tuple(str(p).lower() for p in pattern["phrases"])
        for session in sessions:
            matched = False
            for prompt in session.prompts:
                lower = prompt.lower()
                if any(phrase in lower for phrase in phrases):
                    matched = True
                    if len(examples) < 2 and prompt not in examples:
                        examples.append(prompt)
            if matched:
                session_ids.add(session.session_id)
                matched_sessions.append(session)
                projects[project_name(session.cwd)] += 1
        if session_ids:
            top_projects = ", ".join(name for name, _ in projects.most_common(3))
            mined.append({
                "key": pattern["key"],
                "count": len(session_ids),
                "addition": pattern["addition"],
                "prompt_scaffold": pattern["prompt_scaffold"],
                "evidence": f"Seen in {len(session_ids)} sessions" + (f"; top projects: {top_projects}" if top_projects else ""),
                "examples": examples,
                "sessions": [session_ref(session) for session in matched_sessions[:6]],
            })
    mined.sort(key=lambda item: item["count"], reverse=True)
    return mined


def session_ref(session: Session) -> str:
    date = session.started_at[:10] if session.started_at else "(unknown date)"
    return f"{date} · {project_name(session.cwd)} · {session.session_id}"


def session_matches_phrases(session: Session, phrases: tuple[str, ...]) -> bool:
    lowered = tuple(phrase.lower() for phrase in phrases)
    return any(any(phrase in prompt.lower() for phrase in lowered) for prompt in session.prompts)


def mine_correction_signals(sessions: list[Session]) -> list[dict[str, Any]]:
    mined: list[dict[str, Any]] = []
    for pattern in CORRECTION_PATTERNS:
        matched_sessions: list[Session] = []
        examples: list[str] = []
        projects: Counter[str] = Counter()
        phrases = tuple(str(p).lower() for p in pattern["phrases"])
        for session in sessions:
            matched = False
            for prompt in session.prompts:
                lower = prompt.lower()
                if any(phrase in lower for phrase in phrases):
                    matched = True
                    if len(examples) < 3 and prompt not in examples:
                        examples.append(prompt)
            if matched:
                matched_sessions.append(session)
                projects[project_name(session.cwd)] += 1
        if matched_sessions:
            top_projects = ", ".join(name for name, _ in projects.most_common(3))
            mined.append({
                "key": pattern["key"],
                "count": len({session.session_id for session in matched_sessions}),
                "signal": pattern["signal"],
                "recommendation": pattern["recommendation"],
                "evidence": f"Seen in {len({session.session_id for session in matched_sessions})} sessions" + (f"; top projects: {top_projects}" if top_projects else ""),
                "examples": examples,
                "sessions": [session_ref(session) for session in matched_sessions[:6]],
            })
    mined.sort(key=lambda item: item["count"], reverse=True)
    return mined


def candidate_rule_file(title: str, trigger: str, rule: str, evidence: str) -> str:
    return f"""## {title}

Trigger: {trigger}

Rule:
- {rule}

Evidence:
- {evidence}
"""


def build_skill_candidates(
    recurring_instructions: list[dict[str, Any]],
    correction_signals: list[dict[str, Any]],
    sessions: list[Session],
    min_sessions: int = 2,
) -> list[dict[str, str]]:
    instruction_by_key = {str(item.get("key")): item for item in recurring_instructions if int(item.get("count", 0)) >= min_sessions}
    correction_by_key = {str(item.get("key")): item for item in correction_signals if int(item.get("count", 0)) >= min_sessions}
    candidates: list[dict[str, str]] = []

    specs = [
        (
            "docs-with-evidence",
            "evidence-backed-reports",
            "Evidence-backed Reports",
            "When producing reports, summaries, handoffs, weekly reviews, or insight writeups.",
            "Anchor every non-obvious claim to concrete evidence such as files, commits, PRs, commands, or session examples.",
            "Codex → ~/.codex/AGENTS.md globally, or project AGENTS.md for repo-specific report rules.",
        ),
        (
            "review-findings-first",
            "findings-first-review",
            "Findings-first Review",
            "When reviewing code, PRs, branches, rules, skills, or docs.",
            "Lead with findings ordered by severity, cite file/line evidence, then add assumptions and summary only after findings.",
            "Codex → ~/.codex/AGENTS.md globally, or a review-focused skill for reusable review rubrics.",
        ),
        (
            "run-verification",
            "verified-edits",
            "Verified Edits",
            "When making code, configuration, or generated artifact changes.",
            "Run the relevant verification command after edits and report the exact command, exit result, and any unverified gaps.",
            "Codex → ~/.codex/AGENTS.md globally; project AGENTS.md can name repo-specific commands.",
        ),
        (
            "trace-before-editing",
            "trace-before-patch",
            "Trace Before Patch",
            "When debugging, investigating regressions, or changing unfamiliar code paths.",
            "Trace the data/control flow and name the likely failure point before proposing or applying a patch.",
            "Codex → project AGENTS.md for repo-specific architecture and debugging paths.",
        ),
        (
            "git-status-before-editing",
            "git-hygiene-before-edits",
            "Git Hygiene Before Edits",
            "When editing a repository that may already contain user changes.",
            "Inspect branch/status before editing and distinguish task changes from unrelated worktree changes in the final summary.",
            "Codex → ~/.codex/AGENTS.md globally.",
        ),
    ]
    for key, name, title, trigger, rule, save_to in specs:
        item = instruction_by_key.get(key)
        if not item:
            continue
        evidence = str(item.get("evidence", ""))
        candidates.append({
            "name": name,
            "title": title,
            "trigger": trigger,
            "rule": rule,
            "evidence": evidence,
            "sessions": "; ".join(str(x) for x in item.get("sessions", [])[:3]),
            "save_to": save_to,
            "rule_file": candidate_rule_file(title, trigger, rule, evidence),
        })

    correction_specs = [
        (
            "needs-deeper-analysis",
            "frequency-validated-insights",
            "Frequency-validated Insights",
            "When mining insights, suggestions, or reusable skills from historical sessions.",
            "Prioritize patterns repeated across multiple sessions, include frequency and session evidence, and drop one-off or obvious advice.",
            "Codex → ~/.codex/skills/codex-insights/SKILL.md, or ~/.codex/AGENTS.md if used outside this report.",
        ),
        (
            "benchmark-reference",
            "reference-implementation-comparison",
            "Reference Implementation Comparison",
            "When the user asks to reference Claude Code, another tool, a prior implementation, or a benchmark behavior.",
            "Inspect the reference behavior first, list concrete similarities and gaps, then implement only the gaps that matter for the current goal.",
            "Codex → ~/.codex/AGENTS.md globally.",
        ),
        (
            "iterate-and-supplement",
            "follow-up-deepening",
            "Follow-up Deepening",
            "When the user says to supplement, optimize, go deeper, or continue from the current output.",
            "Keep the existing useful structure, identify the weak sections, and deepen those sections with new evidence rather than rewriting from scratch.",
            "Codex → ~/.codex/AGENTS.md globally.",
        ),
    ]
    for key, name, title, trigger, rule, save_to in correction_specs:
        item = correction_by_key.get(key)
        if not item:
            continue
        evidence = str(item.get("evidence", ""))
        candidates.append({
            "name": name,
            "title": title,
            "trigger": trigger,
            "rule": rule,
            "evidence": evidence,
            "sessions": "; ".join(str(x) for x in item.get("sessions", [])[:3]),
            "save_to": save_to,
            "rule_file": candidate_rule_file(title, trigger, rule, evidence),
        })

    if not candidates and sessions:
        evidence = f"Analyzed {len(sessions)} sessions, but no candidate crossed the {min_sessions}-session threshold."
        candidates.append({
            "name": "no-high-confidence-skill",
            "title": "No High-confidence Skill Candidate",
            "trigger": "N/A",
            "rule": "Do not create a new rule until a pattern repeats across multiple sessions.",
            "evidence": evidence,
            "sessions": "",
            "save_to": "No file recommended yet.",
            "rule_file": candidate_rule_file("No High-confidence Skill Candidate", "N/A", "Do not create a new rule until a pattern repeats across multiple sessions.", evidence),
        })

    return candidates[:7]


def select_deep_sample_sessions(sessions: list[Session], limit: int = 30) -> list[dict[str, Any]]:
    def sort_key(session: Session) -> tuple[int, str]:
        interaction_score = session.user_messages * 4 + session.assistant_messages + sum(session.tool_calls.values())
        return (interaction_score, session.started_at)

    selected = sorted(sessions, key=sort_key, reverse=True)[:limit]
    result = []
    for session in selected:
        correction_keys = [
            pattern["key"]
            for pattern in CORRECTION_PATTERNS
            if session_matches_phrases(session, tuple(str(p) for p in pattern["phrases"]))
        ]
        result.append({
            "started_at": session.started_at,
            "project": project_name(session.cwd),
            "session_id": session.session_id,
            "user_messages": session.user_messages,
            "assistant_messages": session.assistant_messages,
            "tool_calls": sum(session.tool_calls.values()),
            "top_categories": session.categories.most_common(4),
            "top_tools": session.tool_calls.most_common(5),
            "correction_signals": correction_keys,
            "prompt_examples": session.prompts[:3],
            "path": session.path,
        })
    return result


def category_project_patterns(sessions: list[Session]) -> list[dict[str, Any]]:
    counts: Counter[tuple[str, str]] = Counter()
    examples: dict[tuple[str, str], str] = {}
    for session in sessions:
        project = project_name(session.cwd)
        for category, count in session.categories.items():
            if category == "general" or count <= 0:
                continue
            key = (category, project)
            counts[key] += 1
            if key not in examples and session.prompts:
                examples[key] = session.prompts[0]

    patterns = []
    for (category, project), count in counts.most_common(8):
        patterns.append({
            "category": category,
            "project": project,
            "sessions": count,
            "example": examples.get((category, project), ""),
        })
    return patterns


def command_profile(summary: dict[str, Any]) -> dict[str, Any]:
    commands = dict(summary["top_commands"])
    verification_commands = {
        name: commands.get(name, 0)
        for name in ("npm", "pnpm", "yarn", "pytest", "go", "cargo", "npx")
        if commands.get(name, 0)
    }
    exploration_commands = {
        name: commands.get(name, 0)
        for name in ("rg", "sed", "find", "nl", "cat", "ls")
        if commands.get(name, 0)
    }
    return {
        "git_commands": commands.get("git", 0),
        "verification_commands": verification_commands,
        "exploration_commands": exploration_commands,
    }


def evidence_for_category(sessions: list[Session], category: str) -> str:
    matched = [session for session in sessions if session.categories.get(category, 0) > 0]
    if not matched:
        return "No direct category evidence found."
    projects = Counter(project_name(session.cwd) for session in matched)
    project_text = ", ".join(f"{name}: {count}" for name, count in projects.most_common(3))
    example = ""
    for session in matched:
        if session.prompts:
            example = session.prompts[0]
            break
    return f"Seen in {len(matched)} sessions" + (f"; top projects: {project_text}" if project_text else "") + (f"; example: {example}" if example else "")


def aggregate(sessions: list[Session]) -> dict[str, Any]:
    total_user = sum(s.user_messages for s in sessions)
    total_assistant = sum(s.assistant_messages for s in sessions)
    total_duration = sum(s.duration_minutes for s in sessions)
    tool_counts: Counter[str] = Counter()
    command_counts: Counter[str] = Counter()
    error_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    project_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    file_counts: Counter[str] = Counter()
    days_active: set[str] = set()
    durations: list[float] = []

    for session in sessions:
        tool_counts.update(session.tool_calls)
        command_counts.update(session.shell_commands)
        error_counts.update(session.tool_errors)
        category_counts.update(session.categories)
        project_counts[project_name(session.cwd)] += 1
        source_counts[session.source] += 1
        file_counts.update(session.files)
        if session.started_at:
            days_active.add(session.started_at[:10])
        if session.duration_minutes:
            durations.append(session.duration_minutes)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "session_count": len(sessions),
        "user_messages": total_user,
        "assistant_messages": total_assistant,
        "duration_hours": round(total_duration / 60, 1),
        "days_active": len(days_active),
        "messages_per_active_day": round(total_user / len(days_active), 1) if days_active else 0,
        "median_session_minutes": round(statistics.median(durations), 1) if durations else 0,
        "top_tools": tool_counts.most_common(15),
        "top_commands": command_counts.most_common(15),
        "tool_errors": error_counts.most_common(15),
        "task_categories": category_counts.most_common(15),
        "projects": project_counts.most_common(20),
        "sources": source_counts.most_common(),
        "files": file_counts.most_common(30),
    }


def build_insights(summary: dict[str, Any], sessions: list[Session]) -> dict[str, Any]:
    top_categories = [name for name, _ in summary["task_categories"][:4]]
    top_projects = [name for name, _ in summary["projects"][:4]]
    top_tools = [name for name, _ in summary["top_tools"][:5]]
    top_commands = [name for name, _ in summary["top_commands"][:5]]
    tool_error_total = sum(count for _, count in summary["tool_errors"])
    primary_project = top_projects[0] if top_projects else "the current repo"
    recurring_instructions = mine_instruction_patterns(sessions)
    correction_signals = mine_correction_signals(sessions)
    project_workflows = category_project_patterns(sessions)
    commands = command_profile(summary)
    skill_candidates = build_skill_candidates(recurring_instructions, correction_signals, sessions)
    deep_sample_sessions = select_deep_sample_sessions(sessions, 30)
    agents_md_additions: list[dict[str, str]] = []
    features_to_try: list[dict[str, str]] = []
    usage_patterns: list[dict[str, str]] = []

    for instruction in recurring_instructions[:2]:
        agents_md_additions.append({
            "addition": instruction["addition"],
            "why": "This instruction appears repeatedly in recent Codex prompts.",
            "prompt_scaffold": instruction["prompt_scaffold"],
            "evidence": instruction["evidence"],
        })

    if "debug/investigate" in top_categories:
        agents_md_additions.append({
            "addition": "For debugging tasks, first identify the exact failing data path, then inspect the caller and callee before proposing a fix.",
            "why": f"Debug/investigation is one of the dominant recent task types, especially around {primary_project}.",
            "prompt_scaffold": "Add under a repo-specific 'Debugging' or 'Investigation' section in AGENTS.md.",
            "evidence": evidence_for_category(sessions, "debug/investigate"),
        })
        usage_patterns.append({
            "title": "Ask for a trace before a patch",
            "suggestion": "Start debugging sessions by asking Codex to trace the data/control path and name the likely breakpoints before editing.",
            "detail": "Your recent history has many investigation tasks. A trace-first prompt should reduce broad searches and make the eventual edit easier to review.",
            "copyable_prompt": "Trace this bug end-to-end first. List the relevant files, data flow, and the most likely failure point. Do not edit code until the trace is clear.",
            "evidence": evidence_for_category(sessions, "debug/investigate"),
        })

    if "review" in top_categories:
        agents_md_additions.append({
            "addition": "For review tasks, lead with findings ordered by severity and include file/line evidence before summaries.",
            "why": "Review appears repeatedly, so the expected output shape should not need to be restated each time.",
            "prompt_scaffold": "Add under 'Code Review' in AGENTS.md.",
            "evidence": evidence_for_category(sessions, "review"),
        })
        features_to_try.append({
            "feature": "Custom review skill",
            "one_liner": "Turn recurring PR/code-review expectations into a reusable skill.",
            "why_for_you": "Review work shows up enough that a dedicated skill can preserve severity rules, local checks, and response style.",
            "example_code": "Create ~/.codex/skills/review/SKILL.md with your review rubric, then ask Codex to use it for PR or branch reviews.",
            "evidence": evidence_for_category(sessions, "review"),
        })

    if "docs/report" in top_categories:
        features_to_try.append({
            "feature": "Automation memory",
            "one_liner": "Store recurring report context so scheduled or repeated summaries build on prior runs.",
            "why_for_you": "Your sessions include report/summary work where repeated formatting and source rules can be carried forward.",
            "example_code": "Use ~/.codex/automations/<automation-id>/memory.md to record last run scope, sources scanned, and known caveats.",
            "evidence": evidence_for_category(sessions, "docs/report"),
        })
        usage_patterns.append({
            "title": "Promote reports into templates",
            "suggestion": "When the same report shape appears twice, move the structure into a skill and keep each run focused on evidence.",
            "detail": "This is the Codex equivalent of Claude Code's CLAUDE.md suggestion bucket: repeated instructions become reusable workflow assets.",
            "copyable_prompt": "Turn this repeated report workflow into a concise Codex skill with the required sources, output sections, and caveats.",
            "evidence": evidence_for_category(sessions, "docs/report"),
        })

    if tool_error_total:
        agents_md_additions.append({
            "addition": "When shell commands fail from path, sandbox, or permission issues, report the exact failed command and adjust the working directory before retrying.",
            "why": f"The report detected {tool_error_total} tool-output error signals, so retry discipline is worth encoding.",
            "prompt_scaffold": "Add under 'Command Execution' in AGENTS.md.",
            "evidence": ", ".join(f"{name}: {count}" for name, count in summary["tool_errors"][:3]),
        })

    if "exec_command" in top_tools or "apply_patch" in top_tools:
        features_to_try.append({
            "feature": "Task plan checkpoints",
            "one_liner": "Use short plans for multi-step edits and update them as each stage completes.",
            "why_for_you": "Your tool mix is heavily shell/read/patch oriented, so explicit checkpoints make long sessions easier to audit.",
            "example_code": "For this change, keep a 3-step plan: inspect, patch, verify. Update it after each completed step.",
            "evidence": f"Top tools: {', '.join(top_tools[:4])}",
        })

    if commands["exploration_commands"] and "debug/investigate" in top_categories:
        features_to_try.append({
            "feature": "Parallel exploration prompts",
            "one_liner": "Ask Codex to split independent codebase searches across focused passes.",
            "why_for_you": "Your sessions show heavy read/search command usage during investigation work.",
            "example_code": "Explore these independently: data source, renderer, API contract, and recent git changes. Report only grounded findings.",
            "evidence": "Exploration commands: " + ", ".join(f"{k}: {v}" for k, v in commands["exploration_commands"].items()),
        })

    if "git" in top_commands:
        usage_patterns.append({
            "title": "Separate git state from code edits",
            "suggestion": "Ask Codex to snapshot branch/status before editing and again before finalizing.",
            "detail": "Git is one of the most common command families in your sessions. Making state checks explicit helps avoid mixing unrelated worktree changes into the task.",
            "copyable_prompt": "Before editing, show the current branch and changed files. After verification, summarize only the files changed for this task.",
            "evidence": f"git command family count: {commands['git_commands']}",
        })

    if not agents_md_additions:
        agents_md_additions.append({
            "addition": "For non-trivial tasks, define success criteria before editing and verify them before the final response.",
            "why": "This gives future sessions a stable completion standard even when task categories are mixed.",
            "prompt_scaffold": "Add under 'Working agreement' in AGENTS.md.",
            "evidence": "Fallback suggestion because no stronger repeated instruction pattern was detected.",
        })
    if not features_to_try:
        features_to_try.append({
            "feature": "Custom skills",
            "one_liner": "Move repeated workflows into ~/.codex/skills so Codex can invoke them by intent.",
            "why_for_you": "The report found enough repeated session structure to justify reusable workflow instructions.",
            "example_code": "Create ~/.codex/skills/<workflow-name>/SKILL.md with trigger conditions and the exact workflow.",
            "evidence": "Fallback suggestion based on repeated session structure.",
        })
    if not usage_patterns:
        usage_patterns.append({
            "title": "Make constraints explicit",
            "suggestion": "Start sessions with the repo, goal, constraints, and verification command.",
            "detail": "This makes later insight reports cleaner and gives Codex stronger task boundaries.",
            "copyable_prompt": "Goal: ... Constraints: ... Relevant files: ... Verification command: ... Please inspect first, then implement.",
            "evidence": "Fallback suggestion for mixed task categories.",
        })

    recent_prompts = []
    for session in sorted(sessions, key=lambda s: s.started_at, reverse=True):
        for prompt in session.prompts:
            if prompt not in recent_prompts:
                recent_prompts.append(prompt)
            if len(recent_prompts) >= 8:
                break
        if len(recent_prompts) >= 8:
            break

    return {
        "at_a_glance": {
            "work_focus": ", ".join(top_categories) if top_categories else "Not enough classified prompts yet",
            "project_focus": ", ".join(top_projects) if top_projects else "No project metadata found",
            "tool_shape": ", ".join(top_tools) if top_tools else "No tool calls found",
            "friction": f"{tool_error_total} tool-output error signals detected" if tool_error_total else "No obvious tool-output error pattern detected",
        },
        "suggestions": {
            "agents_md_additions": agents_md_additions[:3],
            "features_to_try": features_to_try[:3],
            "usage_patterns": usage_patterns[:3],
        },
        "deep_patterns": {
            "recurring_instructions": recurring_instructions[:6],
            "correction_signals": correction_signals[:6],
            "skill_candidates": skill_candidates[:7],
            "deep_sample_sessions": deep_sample_sessions,
            "project_workflows": project_workflows[:6],
            "command_profile": commands,
        },
        "recent_prompts": recent_prompts,
    }


def build_llm_context(summary: dict[str, Any], insights: dict[str, Any], sessions: list[Session]) -> dict[str, Any]:
    sample_sessions = []
    for session in sorted(sessions, key=lambda s: s.started_at, reverse=True)[:12]:
        sample_sessions.append({
            "started_at": session.started_at,
            "project": project_name(session.cwd),
            "user_messages": session.user_messages,
            "top_categories": session.categories.most_common(4),
            "top_tools": session.tool_calls.most_common(5),
            "shell_samples": session.shell_samples[:4],
            "prompts": session.prompts[:3],
        })

    return {
        "summary": {
            "generated_at": summary["generated_at"],
            "session_count": summary["session_count"],
            "user_messages": summary["user_messages"],
            "assistant_messages": summary["assistant_messages"],
            "duration_hours": summary["duration_hours"],
            "days_active": summary["days_active"],
            "top_tools": summary["top_tools"][:10],
            "top_commands": summary["top_commands"][:10],
            "tool_errors": summary["tool_errors"][:8],
            "task_categories": summary["task_categories"][:10],
            "projects": summary["projects"][:10],
        },
        "rule_insights": {
            "at_a_glance": insights.get("at_a_glance", {}),
            "deep_patterns": insights.get("deep_patterns", {}),
            "suggestions": insights.get("suggestions", {}),
        },
        "sample_sessions": sample_sessions,
    }


def build_llm_prompt(context: dict[str, Any]) -> str:
    context_json = json.dumps(context, ensure_ascii=False, indent=2)
    return f"""Analyze this Codex usage report and write a concise narrative insight layer.

Use the evidence in the JSON only. Do not claim access to raw transcripts beyond the provided prompt snippets and summaries.
Prefer second person ("you") where helpful. Be specific and constructive.
Prioritize repeatable patterns. Treat one-session observations as weak evidence unless they explain an explicit follow-up correction.

RESPOND WITH ONLY A VALID JSON OBJECT matching this schema:
{{
  "at_a_glance": {{
    "whats_working": "2-3 sentences",
    "whats_hindering": "2-3 sentences",
    "quick_wins": "2-3 sentences",
    "ambitious_workflows": "2-3 sentences"
  }},
  "what_works": {{
    "intro": "1 sentence",
    "impressive_workflows": [
      {{"title": "Short title", "description": "2-3 sentences", "evidence": "Concrete evidence from the JSON"}}
    ]
  }},
  "friction_analysis": {{
    "intro": "1 sentence",
    "categories": [
      {{"category": "Concrete category", "description": "1-2 sentences", "examples": ["Specific example or count"]}}
    ]
  }},
  "suggestions": {{
    "agents_md_additions": [
      {{"addition": "Specific AGENTS.md instruction", "why": "Why it helps", "prompt_scaffold": "Where to add it", "evidence": "Evidence from the JSON"}}
    ],
    "features_to_try": [
      {{"feature": "Codex workflow or feature", "one_liner": "What it does", "why_for_you": "Why for this user", "example_code": "Copyable command or prompt", "evidence": "Evidence from the JSON"}}
    ],
    "usage_patterns": [
      {{"title": "Short title", "suggestion": "1-2 sentences", "detail": "3-4 sentences", "copyable_prompt": "Prompt to try", "evidence": "Evidence from the JSON"}}
    ]
  }},
  "skill_candidates": [
    {{
      "name": "short-kebab-case-name",
      "trigger": "When this should activate",
      "rule": "Concrete imperative rule",
      "evidence": "Frequency and session evidence from the JSON",
      "save_to": "Codex save location such as ~/.codex/AGENTS.md or project AGENTS.md",
      "copyable_rule_file": "Markdown content that can be copied directly"
    }}
  ],
  "on_the_horizon": {{
    "intro": "1 sentence",
    "opportunities": [
      {{"title": "Short title", "whats_possible": "2-3 sentences", "how_to_try": "1-2 sentences", "copyable_prompt": "Prompt to try"}}
    ]
  }}
}}

DATA:
{context_json}
"""


def load_model_insights(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def render_counter_rows(items: list[tuple[str, int]], total: int | None = None) -> str:
    if not items:
        return '<p class="empty">No data</p>'
    max_count = max(count for _, count in items) or 1
    rows = []
    for name, count in items:
        width = pct(count, max_count)
        suffix = f" · {pct(count, total)}%" if total else ""
        rows.append(
            f'<div class="bar-row"><div class="bar-label">{html.escape(str(name))}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{width}%"></div></div>'
            f'<div class="bar-value">{count}{suffix}</div></div>'
        )
    return "\n".join(rows)


def render_suggestions_html(suggestions: dict[str, Any]) -> str:
    agents = suggestions.get("agents_md_additions", [])
    features = suggestions.get("features_to_try", [])
    patterns = suggestions.get("usage_patterns", [])

    agents_html = "".join(
        f"""<div class="suggestion-card agent-card">
          <div class="suggestion-title">{html.escape(item.get("addition", ""))}</div>
          <div class="suggestion-why"><strong>Why:</strong> {html.escape(item.get("why", ""))}</div>
          <div class="suggestion-evidence"><strong>Evidence:</strong> {html.escape(item.get("evidence", ""))}</div>
          <div class="suggestion-code">{html.escape(item.get("prompt_scaffold", ""))}</div>
        </div>"""
        for item in agents
        if isinstance(item, dict)
    )
    features_html = "".join(
        f"""<div class="suggestion-card feature-card">
          <div class="suggestion-title">{html.escape(item.get("feature", ""))}</div>
          <div>{html.escape(item.get("one_liner", ""))}</div>
          <div class="suggestion-why"><strong>Why for you:</strong> {html.escape(item.get("why_for_you", ""))}</div>
          <div class="suggestion-evidence"><strong>Evidence:</strong> {html.escape(item.get("evidence", ""))}</div>
          <div class="suggestion-code">{html.escape(item.get("example_code", ""))}</div>
        </div>"""
        for item in features
        if isinstance(item, dict)
    )
    patterns_html = "".join(
        f"""<div class="suggestion-card pattern-card">
          <div class="suggestion-title">{html.escape(item.get("title", ""))}</div>
          <div>{html.escape(item.get("suggestion", ""))}</div>
          <div class="suggestion-why">{html.escape(item.get("detail", ""))}</div>
          <div class="suggestion-evidence"><strong>Evidence:</strong> {html.escape(item.get("evidence", ""))}</div>
          <div class="suggestion-code">{html.escape(item.get("copyable_prompt", ""))}</div>
        </div>"""
        for item in patterns
        if isinstance(item, dict)
    )

    return f"""
    <section class="suggestions-grid">
      <div>
        <h3>Suggested AGENTS.md Additions</h3>
        {agents_html or '<p class="empty">No AGENTS.md suggestions</p>'}
      </div>
      <div>
        <h3>Codex Features to Try</h3>
        {features_html or '<p class="empty">No feature suggestions</p>'}
      </div>
      <div>
        <h3>New Ways to Use Codex</h3>
        {patterns_html or '<p class="empty">No usage-pattern suggestions</p>'}
      </div>
    </section>
    """


def render_deep_patterns_html(patterns: dict[str, Any]) -> str:
    instructions = patterns.get("recurring_instructions", [])
    corrections = patterns.get("correction_signals", [])
    skill_candidates = patterns.get("skill_candidates", [])
    deep_samples = patterns.get("deep_sample_sessions", [])
    workflows = patterns.get("project_workflows", [])
    profile = patterns.get("command_profile", {})

    instruction_rows = "".join(
        f"""<tr>
          <td>{html.escape(item.get("key", ""))}</td>
          <td>{item.get("count", 0)}</td>
          <td>{html.escape(item.get("evidence", ""))}</td>
          <td>{html.escape("; ".join(item.get("examples", [])[:2]))}</td>
        </tr>"""
        for item in instructions
        if isinstance(item, dict)
    )
    correction_rows = "".join(
        f"""<tr>
          <td>{html.escape(item.get("key", ""))}</td>
          <td>{item.get("count", 0)}</td>
          <td>{html.escape(item.get("recommendation", ""))}</td>
          <td>{html.escape("; ".join(item.get("examples", [])[:2]))}</td>
        </tr>"""
        for item in corrections
        if isinstance(item, dict)
    )
    candidate_cards = "".join(
        f"""<div class="skill-card">
          <div class="suggestion-title">{html.escape(item.get("title", item.get("name", "")))}</div>
          <div><strong>Trigger:</strong> {html.escape(item.get("trigger", ""))}</div>
          <div class="suggestion-why"><strong>Rule:</strong> {html.escape(item.get("rule", ""))}</div>
          <div class="suggestion-evidence"><strong>Evidence:</strong> {html.escape(item.get("evidence", ""))}</div>
          <div class="suggestion-evidence"><strong>Sessions:</strong> {html.escape(item.get("sessions", ""))}</div>
          <div class="suggestion-evidence"><strong>Save to:</strong> {html.escape(item.get("save_to", ""))}</div>
          <pre class="rule-file">{html.escape(item.get("rule_file", ""))}</pre>
        </div>"""
        for item in skill_candidates
        if isinstance(item, dict)
    )
    sample_rows = "".join(
        f"""<tr>
          <td>{html.escape(str(item.get("started_at", ""))[:19])}</td>
          <td>{html.escape(str(item.get("project", "")))}</td>
          <td>{item.get("user_messages", 0)}</td>
          <td>{item.get("assistant_messages", 0)}</td>
          <td>{item.get("tool_calls", 0)}</td>
          <td>{html.escape(", ".join(str(x) for x in item.get("correction_signals", [])[:3]))}</td>
          <td>{html.escape("; ".join(str(x) for x in item.get("prompt_examples", [])[:2]))}</td>
        </tr>"""
        for item in deep_samples[:12]
        if isinstance(item, dict)
    )
    workflow_rows = "".join(
        f"""<tr>
          <td>{html.escape(item.get("project", ""))}</td>
          <td>{html.escape(item.get("category", ""))}</td>
          <td>{item.get("sessions", 0)}</td>
          <td>{html.escape(item.get("example", ""))}</td>
        </tr>"""
        for item in workflows
        if isinstance(item, dict)
    )
    verification = profile.get("verification_commands", {})
    exploration = profile.get("exploration_commands", {})
    profile_html = f"""
      <div class="card">
        <strong>Command profile</strong>
        <p class="muted">Git commands: {profile.get("git_commands", 0)}</p>
        <p class="muted">Verification: {html.escape(", ".join(f"{k}: {v}" for k, v in verification.items()) or "none detected")}</p>
        <p class="muted">Exploration: {html.escape(", ".join(f"{k}: {v}" for k, v in exploration.items()) or "none detected")}</p>
      </div>
    """
    return f"""
    <section class="glance">
      {profile_html}
      <div class="card">
        <strong>What this means</strong>
        <p class="muted">Suggestions are grounded in repeated instructions, explicit user corrections, high-information sample sessions, project/category concentration, and command profiles.</p>
      </div>
    </section>
    <h3>Recurring Instructions</h3>
    <table>
      <thead><tr><th>Pattern</th><th>Sessions</th><th>Evidence</th><th>Examples</th></tr></thead>
      <tbody>{instruction_rows or '<tr><td colspan="4">No recurring instruction patterns detected</td></tr>'}</tbody>
    </table>
    <h3>User Correction Signals</h3>
    <table>
      <thead><tr><th>Signal</th><th>Sessions</th><th>Recommendation</th><th>Examples</th></tr></thead>
      <tbody>{correction_rows or '<tr><td colspan="4">No explicit correction signals detected</td></tr>'}</tbody>
    </table>
    <h3>Skill Candidates</h3>
    <section class="skill-grid">
      {candidate_cards or '<p class="empty">No skill candidates crossed the frequency threshold</p>'}
    </section>
    <h3>Deep Sample Sessions</h3>
    <table>
      <thead><tr><th>Started</th><th>Project</th><th>User</th><th>Assistant</th><th>Tools</th><th>Correction Signals</th><th>Prompt Examples</th></tr></thead>
      <tbody>{sample_rows or '<tr><td colspan="7">No sample sessions selected</td></tr>'}</tbody>
    </table>
    <h3>Project Workflow Concentration</h3>
    <table>
      <thead><tr><th>Project</th><th>Category</th><th>Sessions</th><th>Example</th></tr></thead>
      <tbody>{workflow_rows or '<tr><td colspan="4">No project/category concentration detected</td></tr>'}</tbody>
    </table>
    """


def render_model_insights_html(model_insights: dict[str, Any] | None) -> str:
    if not model_insights:
        return ""

    at_a_glance = model_insights.get("at_a_glance", {})
    what_works = model_insights.get("what_works", {})
    friction = model_insights.get("friction_analysis", {})
    horizon = model_insights.get("on_the_horizon", {})
    suggestions = model_insights.get("suggestions", {})
    skill_candidates = model_insights.get("skill_candidates", [])

    glance_items = ""
    if isinstance(at_a_glance, dict):
        labels = [
            ("whats_working", "What's working"),
            ("whats_hindering", "What's hindering you"),
            ("quick_wins", "Quick wins"),
            ("ambitious_workflows", "Ambitious workflows"),
        ]
        glance_items = "".join(
            f"""<div class="model-glance-item"><strong>{label}</strong>{html.escape(str(at_a_glance.get(key, "")))}</div>"""
            for key, label in labels
            if at_a_glance.get(key)
        )

    workflows = what_works.get("impressive_workflows", []) if isinstance(what_works, dict) else []
    workflows_html = "".join(
        f"""<div class="model-card">
          <div class="suggestion-title">{html.escape(str(item.get("title", "")))}</div>
          <div>{html.escape(str(item.get("description", "")))}</div>
          <div class="suggestion-evidence"><strong>Evidence:</strong> {html.escape(str(item.get("evidence", "")))}</div>
        </div>"""
        for item in workflows[:3]
        if isinstance(item, dict)
    )

    categories = friction.get("categories", []) if isinstance(friction, dict) else []
    friction_html = "".join(
        f"""<div class="model-card friction-model-card">
          <div class="suggestion-title">{html.escape(str(item.get("category", "")))}</div>
          <div>{html.escape(str(item.get("description", "")))}</div>
          <div class="suggestion-evidence">{html.escape("; ".join(str(x) for x in item.get("examples", [])[:2]))}</div>
        </div>"""
        for item in categories[:3]
        if isinstance(item, dict)
    )

    opportunities = horizon.get("opportunities", []) if isinstance(horizon, dict) else []
    horizon_html = "".join(
        f"""<div class="model-card horizon-model-card">
          <div class="suggestion-title">{html.escape(str(item.get("title", "")))}</div>
          <div>{html.escape(str(item.get("whats_possible", "")))}</div>
          <div class="suggestion-code">{html.escape(str(item.get("copyable_prompt", "")))}</div>
        </div>"""
        for item in opportunities[:3]
        if isinstance(item, dict)
    )

    model_suggestions_html = ""
    if isinstance(suggestions, dict):
        suggestion_cards: list[str] = []
        agent_additions = suggestions.get("agents_md_additions", [])
        if isinstance(agent_additions, list):
            suggestion_cards.extend(
                f"""<div class="model-card agent-card">
                  <div class="suggestion-title">AGENTS.md: {html.escape(str(item.get("addition", "")))}</div>
                  <div>{html.escape(str(item.get("why", "")))}</div>
                  <div class="suggestion-code">{html.escape(str(item.get("prompt_scaffold", "")))}</div>
                  <div class="suggestion-evidence"><strong>Evidence:</strong> {html.escape(str(item.get("evidence", "")))}</div>
                </div>"""
                for item in agent_additions[:2]
                if isinstance(item, dict)
            )
        features = suggestions.get("features_to_try", [])
        if isinstance(features, list):
            suggestion_cards.extend(
                f"""<div class="model-card feature-card">
                  <div class="suggestion-title">{html.escape(str(item.get("feature", "")))}</div>
                  <div>{html.escape(str(item.get("one_liner", "")))}</div>
                  <div class="suggestion-why">{html.escape(str(item.get("why_for_you", "")))}</div>
                  <div class="suggestion-code">{html.escape(str(item.get("example_code", "")))}</div>
                  <div class="suggestion-evidence"><strong>Evidence:</strong> {html.escape(str(item.get("evidence", "")))}</div>
                </div>"""
                for item in features[:2]
                if isinstance(item, dict)
            )
        usage_patterns = suggestions.get("usage_patterns", [])
        if isinstance(usage_patterns, list):
            suggestion_cards.extend(
                f"""<div class="model-card pattern-card">
                  <div class="suggestion-title">{html.escape(str(item.get("title", "")))}</div>
                  <div>{html.escape(str(item.get("suggestion", "")))}</div>
                  <div class="suggestion-why">{html.escape(str(item.get("detail", "")))}</div>
                  <div class="suggestion-code">{html.escape(str(item.get("copyable_prompt", "")))}</div>
                  <div class="suggestion-evidence"><strong>Evidence:</strong> {html.escape(str(item.get("evidence", "")))}</div>
                </div>"""
                for item in usage_patterns[:2]
                if isinstance(item, dict)
            )
        if suggestion_cards:
            model_suggestions_html = f"""<h3>Model Suggestions</h3><div class="model-grid">{''.join(suggestion_cards[:6])}</div>"""

    model_skill_candidates_html = ""
    if isinstance(skill_candidates, list):
        cards = "".join(
            f"""<div class="model-card">
              <div class="suggestion-title">{html.escape(str(item.get("name", "")))}</div>
              <div><strong>Trigger:</strong> {html.escape(str(item.get("trigger", "")))}</div>
              <div class="suggestion-why"><strong>Rule:</strong> {html.escape(str(item.get("rule", "")))}</div>
              <div class="suggestion-evidence"><strong>Evidence:</strong> {html.escape(str(item.get("evidence", "")))}</div>
              <pre class="rule-file">{html.escape(str(item.get("copyable_rule_file", "")))}</pre>
            </div>"""
            for item in skill_candidates[:3]
            if isinstance(item, dict)
        )
        if cards:
            model_skill_candidates_html = f"""<h3>Model Skill Candidates</h3><div class="model-grid">{cards}</div>"""

    return f"""
    <section class="model-narrative">
      <h2>Model Narrative</h2>
      <div class="model-glance">{glance_items}</div>
      {f'<h3>What Works</h3><div class="model-grid">{workflows_html}</div>' if workflows_html else ''}
      {f'<h3>Friction Analysis</h3><div class="model-grid">{friction_html}</div>' if friction_html else ''}
      {model_suggestions_html}
      {model_skill_candidates_html}
      {f'<h3>On the Horizon</h3><div class="model-grid">{horizon_html}</div>' if horizon_html else ''}
    </section>
    """


def render_html(
    summary: dict[str, Any],
    insights: dict[str, Any],
    sessions: list[Session],
    report_json_path: Path,
    model_insights: dict[str, Any] | None = None,
) -> str:
    glance = insights["at_a_glance"]
    recent_sessions = sorted(sessions, key=lambda s: s.started_at, reverse=True)[:12]
    recent_rows = "\n".join(
        "<tr>"
        f"<td>{html.escape(s.started_at[:19])}</td>"
        f"<td>{html.escape(project_name(s.cwd))}</td>"
        f"<td>{s.user_messages}</td>"
        f"<td>{html.escape(', '.join(name for name, _ in s.tool_calls.most_common(4)))}</td>"
        f"<td>{html.escape(s.prompts[0] if s.prompts else '')}</td>"
        "</tr>"
        for s in recent_sessions
    )
    model_narrative = render_model_insights_html(model_insights)
    suggestions = render_suggestions_html(insights["suggestions"])
    deep_patterns = render_deep_patterns_html(insights["deep_patterns"])
    prompts = "".join(f"<li>{html.escape(item)}</li>" for item in insights["recent_prompts"])

    css = """
    * { box-sizing: border-box; }
    body { margin: 0; padding: 40px 20px; background: #f7f8fb; color: #1f2937; font: 14px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    .container { max-width: 1080px; margin: 0 auto; }
    h1 { font-size: 30px; margin: 0 0 6px; color: #111827; }
    h2 { font-size: 18px; margin: 30px 0 12px; color: #111827; }
    .subtitle { color: #6b7280; margin-bottom: 22px; }
    .grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
    .card { background: white; border: 1px solid #e5e7eb; border-radius: 8px; padding: 16px; }
    .stat { font-size: 25px; font-weight: 700; color: #111827; }
    .label { color: #6b7280; font-size: 12px; text-transform: uppercase; letter-spacing: .02em; }
    .glance { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    .glance strong { display: block; color: #374151; margin-bottom: 4px; }
    .bar-row { display: grid; grid-template-columns: 150px 1fr 70px; align-items: center; gap: 10px; margin: 8px 0; }
    .bar-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: #374151; }
    .bar-track { height: 8px; background: #eef2f7; border-radius: 999px; overflow: hidden; }
    .bar-fill { height: 100%; background: #2563eb; border-radius: 999px; }
    .bar-value { color: #6b7280; text-align: right; font-size: 12px; }
    table { width: 100%; border-collapse: collapse; background: white; border: 1px solid #e5e7eb; border-radius: 8px; overflow: hidden; }
    th, td { padding: 10px 12px; border-bottom: 1px solid #eef2f7; text-align: left; vertical-align: top; }
    th { color: #6b7280; font-size: 12px; text-transform: uppercase; background: #fafafa; }
    td:last-child { max-width: 460px; }
    ul { margin: 8px 0 0 18px; padding: 0; }
    li { margin: 6px 0; }
    h3 { margin: 0 0 10px; font-size: 14px; color: #374151; }
    code { background: #eef2f7; padding: 2px 5px; border-radius: 4px; }
    .suggestions-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
    .skill-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-bottom: 16px; }
    .skill-card { background: #fff; border: 1px solid #c7d2fe; border-radius: 8px; padding: 14px; }
    .model-narrative { margin: 26px 0; }
    .model-glance { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
    .model-glance-item, .model-card { background: white; border: 1px solid #dbeafe; border-radius: 8px; padding: 14px; }
    .model-glance-item { background: #eff6ff; }
    .model-glance-item strong { display: block; margin-bottom: 5px; color: #1e40af; }
    .model-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-bottom: 16px; }
    .friction-model-card { border-color: #fecaca; background: #fef2f2; }
    .horizon-model-card { border-color: #ddd6fe; background: #f5f3ff; }
    .suggestion-card { border-radius: 8px; padding: 13px; margin: 10px 0; border: 1px solid #e5e7eb; background: #fff; }
    .agent-card { background: #eff6ff; border-color: #bfdbfe; }
    .feature-card { background: #f0fdf4; border-color: #bbf7d0; }
    .pattern-card { background: #f0f9ff; border-color: #bae6fd; }
    .suggestion-title { font-weight: 650; color: #111827; margin-bottom: 6px; }
    .suggestion-why { color: #4b5563; font-size: 13px; margin-top: 7px; }
    .suggestion-evidence { color: #475569; font-size: 12px; margin-top: 7px; }
    .suggestion-code { margin-top: 9px; padding: 9px; border-radius: 6px; background: rgba(255,255,255,.78); border: 1px solid rgba(148,163,184,.28); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; white-space: pre-wrap; }
    .rule-file { margin: 10px 0 0; padding: 10px; border-radius: 6px; background: #f8fafc; border: 1px solid #e2e8f0; white-space: pre-wrap; overflow-x: auto; font: 12px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace; }
    .muted { color: #6b7280; margin: 8px 0 0; }
    .empty { color: #9ca3af; }
    @media (max-width: 920px) { .grid, .glance, .suggestions-grid, .skill-grid, .model-glance, .model-grid { grid-template-columns: 1fr; } .bar-row { grid-template-columns: 110px 1fr 50px; } }
    """
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Codex Usage Insights</title>
  <style>{css}</style>
</head>
<body>
  <main class="container">
    <h1>Codex Usage Insights</h1>
    <div class="subtitle">Generated {html.escape(summary["generated_at"])} · structured data: <code>{html.escape(str(report_json_path))}</code></div>

    <section class="grid">
      <div class="card"><div class="stat">{summary["session_count"]}</div><div class="label">Sessions</div></div>
      <div class="card"><div class="stat">{summary["user_messages"]}</div><div class="label">User Messages</div></div>
      <div class="card"><div class="stat">{summary["days_active"]}</div><div class="label">Active Days</div></div>
      <div class="card"><div class="stat">{summary["duration_hours"]}</div><div class="label">Hours</div></div>
    </section>

    <h2>At a Glance</h2>
    <section class="glance">
      <div class="card"><strong>Work focus</strong>{html.escape(glance["work_focus"])}</div>
      <div class="card"><strong>Project focus</strong>{html.escape(glance["project_focus"])}</div>
      <div class="card"><strong>Tool shape</strong>{html.escape(glance["tool_shape"])}</div>
      <div class="card"><strong>Friction</strong>{html.escape(glance["friction"])}</div>
    </section>

    {model_narrative}

    <h2>Task Categories</h2>
    <div class="card">{render_counter_rows(summary["task_categories"], summary["user_messages"])}</div>

    <h2>Projects</h2>
    <div class="card">{render_counter_rows(summary["projects"], summary["session_count"])}</div>

    <h2>Tools and Commands</h2>
    <section class="glance">
      <div class="card"><strong>Tool calls</strong>{render_counter_rows(summary["top_tools"])}</div>
      <div class="card"><strong>Shell command families</strong>{render_counter_rows(summary["top_commands"])}</div>
    </section>

    <h2>Friction Signals</h2>
    <div class="card">{render_counter_rows(summary["tool_errors"])}</div>

    <h2>Deeper Patterns</h2>
    {deep_patterns}

    <h2>Suggestions</h2>
    {suggestions}

    <h2>Recent Prompts</h2>
    <div class="card"><ul>{prompts}</ul></div>

    <h2>Recent Sessions</h2>
    <table>
      <thead><tr><th>Started</th><th>Project</th><th>Msgs</th><th>Tools</th><th>First prompt</th></tr></thead>
      <tbody>{recent_rows}</tbody>
    </table>
  </main>
</body>
</html>
"""


def session_to_json(session: Session) -> dict[str, Any]:
    data = asdict(session)
    for key in ("tool_calls", "tool_errors", "shell_commands", "files", "categories"):
        value = getattr(session, key)
        data[key] = [(str(name), count) for name, count in value.most_common()]
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate local Codex usage insights.")
    parser.add_argument("--codex-home", type=Path, default=CODEX_HOME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--days", type=int, default=30, help="Only include sessions modified in the last N days. Use --all to disable.")
    parser.add_argument("--all", action="store_true", help="Include all discovered sessions.")
    parser.add_argument("--limit", type=int, default=1000, help="Maximum session files to parse after date filtering. Use 0 for no limit.")
    parser.add_argument("--no-archived", action="store_true", help="Skip ~/.codex/archived_sessions.")
    parser.add_argument("--include-browser", action="store_true", help="Also scan ~/.codex/browser/sessions.")
    parser.add_argument("--llm-context", action="store_true", help="Write llm-context.json and llm-prompt.md for a model-authored narrative layer.")
    parser.add_argument("--llm-insights", type=Path, default=None, help="Path to model-authored JSON to render in the HTML report. Defaults to output-dir/llm-insights.json when present.")
    args = parser.parse_args()

    codex_home = args.codex_home.expanduser()
    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    files = discover_session_files(codex_home, include_archived=not args.no_archived, include_browser=args.include_browser)
    filtered = filter_files(files, None if args.all else args.days, None if args.limit == 0 else args.limit)
    sessions = []
    for path, source in filtered:
        session = scan_session_file(path, source)
        if session is not None:
            sessions.append(session)

    summary = aggregate(sessions)
    insights = build_insights(summary, sessions)
    report_json = output_dir / "report.json"
    report_html = output_dir / "report.html"
    llm_context = build_llm_context(summary, insights, sessions)
    llm_context_path = output_dir / "llm-context.json"
    llm_prompt_path = output_dir / "llm-prompt.md"
    model_insights_path = args.llm_insights.expanduser() if args.llm_insights else output_dir / "llm-insights.json"
    model_insights = load_model_insights(model_insights_path)

    data = {
        "summary": summary,
        "insights": insights,
        "llm_context_path": str(llm_context_path) if args.llm_context else None,
        "llm_prompt_path": str(llm_prompt_path) if args.llm_context else None,
        "llm_insights_path": str(model_insights_path) if model_insights else None,
        "sessions": [session_to_json(session) for session in sorted(sessions, key=lambda s: s.started_at, reverse=True)],
    }
    report_json.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.llm_context:
        llm_context_path.write_text(json.dumps(llm_context, ensure_ascii=False, indent=2), encoding="utf-8")
        llm_prompt_path.write_text(build_llm_prompt(llm_context), encoding="utf-8")
    report_html.write_text(render_html(summary, insights, sessions, report_json, model_insights), encoding="utf-8")

    print(f"Codex insights generated")
    print(f"Sessions analyzed: {summary['session_count']} of {len(files)} discovered")
    print(f"HTML report: {report_html}")
    print(f"JSON data: {report_json}")
    if args.llm_context:
        print(f"LLM context: {llm_context_path}")
        print(f"LLM prompt: {llm_prompt_path}")
    if model_insights:
        print(f"Model insights rendered: {model_insights_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
