"""Refuse to commit access tokens.

Run by pre-commit on the staged files and by CI on the whole tree:

    python scripts/check_secrets.py FILE [FILE ...]
    python scripts/check_secrets.py --all

Tokens belong in molab Secrets (or a local .env that git ignores), never in code,
notebooks, configs or docs.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PATTERNS = {
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "GitHub token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{60,})\b"),
    "W&B API key": re.compile(r"(?i)wandb[^\n]{0,40}?\b[0-9a-f]{40}\b"),
    "AWS access key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}
FORBIDDEN_NAMES = re.compile(r"(^|/)(\.env(\..+)?|.*\.token|hf_token.*)$")
SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".pdf", ".gif", ".npy", ".pt", ".pth", ".whl", ".zip"}


def scan(path: Path) -> list[str]:
    problems = []
    posix = path.as_posix()
    if FORBIDDEN_NAMES.search(posix) and not posix.endswith(".env.example"):
        problems.append(f"{posix}: secrets file must not be committed")
    if path.suffix.lower() in SKIP_SUFFIXES or not path.is_file():
        return problems
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return problems
    for lineno, line in enumerate(text.splitlines(), 1):
        for label, pattern in PATTERNS.items():
            if pattern.search(line):
                problems.append(f"{posix}:{lineno}: looks like a {label}")
    return problems


def main(argv: list[str]) -> int:
    if argv == ["--all"]:
        files = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    else:
        files = argv
    problems = [p for f in files for p in scan(Path(f))]
    for p in problems:
        print(p, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
