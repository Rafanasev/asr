from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
ALLOW_MARKER = "codex: allow-secret"
IGNORED_DIR_NAMES = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    "var",
}
MAX_FILE_SIZE_BYTES = 2 * 1024 * 1024


class SecretPattern:
    def __init__(self, name: str, pattern: str, value_group: str | None = None) -> None:
        self.name = name
        self.regex = re.compile(pattern)
        self.value_group = value_group


SECRET_PATTERNS = [
    SecretPattern("Hugging Face token", r"\bhf_[A-Za-z0-9]{20,}\b"),
    SecretPattern("OpenAI-style API key", r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    SecretPattern("GitHub personal access token", r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    SecretPattern("AWS access key", r"\bAKIA[0-9A-Z]{16}\b"),
    SecretPattern(
        "Generic secret assignment",
        r"""(?ix)
        \b(?P<key>api[_-]?key|access[_-]?token|refresh[_-]?token|token|secret|password|passwd|pwd)\b
        \s*[:=]\s*
        (?P<quote>["'])?
        (?P<value>[A-Za-z0-9_\-\/+=:.]{12,})
        (?P=quote)?
        """,
        value_group="value",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan files for likely secrets before commit or push.")
    parser.add_argument("--staged", action="store_true", help="Scan staged files from the git index.")
    parser.add_argument("--tracked", action="store_true", help="Scan all tracked files in the repository.")
    parser.add_argument("paths", nargs="*", help="Optional file or directory paths to scan.")
    return parser.parse_args()


def run_git(args: list[str]) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=str(WORKSPACE_ROOT),
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout


def is_git_repo() -> bool:
    try:
        run_git(["rev-parse", "--show-toplevel"])
        return True
    except Exception:
        return False


def list_staged_paths() -> list[str]:
    output = run_git(["diff", "--cached", "--name-only", "--diff-filter=ACMRTUXB", "-z"])
    return [item for item in output.split("\0") if item]


def list_tracked_paths() -> list[str]:
    output = run_git(["ls-files", "-z"])
    return [item for item in output.split("\0") if item]


def read_staged_bytes(rel_path: str) -> bytes:
    result = subprocess.run(
        ["git", "show", f":{rel_path}"],
        cwd=str(WORKSPACE_ROOT),
        check=True,
        capture_output=True,
    )
    return result.stdout


def should_skip_rel_path(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    return any(part in IGNORED_DIR_NAMES for part in parts)


def iter_workspace_files(paths: list[str]) -> Iterable[tuple[str, bytes]]:
    if paths:
        candidates = [Path(path).expanduser().resolve() for path in paths]
    else:
        candidates = [WORKSPACE_ROOT]

    for candidate in candidates:
        if candidate.is_dir():
            for path in candidate.rglob("*"):
                if not path.is_file():
                    continue
                rel_path = os.path.relpath(path, WORKSPACE_ROOT)
                if should_skip_rel_path(rel_path):
                    continue
                if path.stat().st_size > MAX_FILE_SIZE_BYTES:
                    continue
                yield rel_path, path.read_bytes()
        elif candidate.is_file():
            rel_path = os.path.relpath(candidate, WORKSPACE_ROOT)
            if should_skip_rel_path(rel_path):
                continue
            if candidate.stat().st_size > MAX_FILE_SIZE_BYTES:
                continue
            yield rel_path, candidate.read_bytes()


def is_binary_blob(data: bytes) -> bool:
    if not data:
        return False
    if b"\x00" in data:
        return True
    sample = data[:2048]
    suspicious = sum(1 for byte in sample if byte < 9 or (13 < byte < 32))
    return suspicious > max(16, len(sample) // 4)


def decode_text(data: bytes) -> str:
    return data.decode("utf-8-sig", errors="replace")


def is_placeholder(value: str) -> bool:
    lowered = value.lower()
    markers = (
        "example",
        "sample",
        "placeholder",
        "changeme",
        "replace",
        "your_",
        "your-",
        "dummy",
        "fake",
        "test",
        "<token>",
        "<secret>",
    )
    return any(marker in lowered for marker in markers)


def is_likely_reference(value: str) -> bool:
    lowered = value.lower()
    markers = (
        "os.environ",
        "process.env",
        "getenv",
        "environ",
        "config.",
        "settings.",
        "keyvault",
        "secretmanager",
    )
    return any(marker in lowered for marker in markers)


def looks_like_tokenish(value: str) -> bool:
    return (
        any(char.isdigit() for char in value)
        or any(char in "-_/+=:" for char in value)
        or value.startswith(("hf_", "sk-", "ghp_", "github_pat_", "AKIA"))
    )


def mask_secret(value: str) -> str:
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


def shorten_line(line: str, secret_value: str) -> str:
    masked = line.replace(secret_value, mask_secret(secret_value))
    return masked.strip()[:220]


def find_secrets_in_text(rel_path: str, text: str) -> list[str]:
    findings: list[str] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if ALLOW_MARKER in line:
            continue
        for secret_pattern in SECRET_PATTERNS:
            for match in secret_pattern.regex.finditer(line):
                secret_value = (
                    match.group(secret_pattern.value_group)
                    if secret_pattern.value_group
                    else match.group(0)
                )
                if not secret_value or is_placeholder(secret_value):
                    continue
                if secret_pattern.name == "Generic secret assignment":
                    key_name = (match.groupdict().get("key") or "").lower()
                    if is_likely_reference(secret_value):
                        continue
                    if key_name not in {"password", "passwd", "pwd"} and not looks_like_tokenish(secret_value):
                        continue
                findings.append(
                    f"{rel_path}:{line_number} [{secret_pattern.name}] {shorten_line(line, secret_value)}"
                )
    return findings


def collect_findings(args: argparse.Namespace) -> list[str]:
    findings: list[str] = []

    if args.staged:
        if not is_git_repo():
            raise RuntimeError("--staged requires a git repository.")
        for rel_path in list_staged_paths():
            if should_skip_rel_path(rel_path):
                continue
            data = read_staged_bytes(rel_path)
            if len(data) > MAX_FILE_SIZE_BYTES or is_binary_blob(data):
                continue
            findings.extend(find_secrets_in_text(rel_path, decode_text(data)))
        return findings

    if args.tracked:
        if not is_git_repo():
            raise RuntimeError("--tracked requires a git repository.")
        for rel_path in list_tracked_paths():
            if should_skip_rel_path(rel_path):
                continue
            path = WORKSPACE_ROOT / rel_path
            if not path.exists() or not path.is_file():
                continue
            if path.stat().st_size > MAX_FILE_SIZE_BYTES:
                continue
            data = path.read_bytes()
            if is_binary_blob(data):
                continue
            findings.extend(find_secrets_in_text(rel_path, decode_text(data)))
        return findings

    for rel_path, data in iter_workspace_files(args.paths):
        if is_binary_blob(data):
            continue
        findings.extend(find_secrets_in_text(rel_path, decode_text(data)))
    return findings


def main() -> int:
    args = parse_args()
    if args.staged and args.tracked:
        raise SystemExit("Use only one of --staged or --tracked.")

    findings = collect_findings(args)
    if findings:
        print("Secret scan failed. Potential secrets were found:", file=sys.stderr)
        for finding in findings:
            print(f" - {finding}", file=sys.stderr)
        print(
            f"Add '{ALLOW_MARKER}' to a line only when the detected value is an intentional placeholder.",
            file=sys.stderr,
        )
        return 1

    print("Secret scan passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
