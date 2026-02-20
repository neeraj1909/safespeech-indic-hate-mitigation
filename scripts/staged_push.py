#!/usr/bin/env python3
"""
Staged push helper for SafeSpeech repository.

This script helps push the codebase to GitHub in milestones,
creating a meaningful commit history.

Usage:
    python3 scripts/staged_push.py --milestone 0  # Push Milestone 0
    python3 scripts/staged_push.py --list         # List all milestones
    python3 scripts/staged_push.py --status       # Check current status
"""

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Milestone:
    number: int
    name: str
    description: str
    files: list[str]
    commit_message: str


MILESTONES = [
    Milestone(
        number=0,
        name="Repository Hygiene",
        description="Initial repository setup with license and gitignore",
        files=[
            ".gitignore",
            "LICENSE",
        ],
        commit_message="Initial repository setup\n\nAdd MIT license and gitignore configuration.",
    ),
    Milestone(
        number=1,
        name="Core Package Scaffolding",
        description="Project configuration and core package structure",
        files=[
            "pyproject.toml",
            "configs/config.yaml",
            "src/safespeech/__init__.py",
            "src/safespeech/config.py",
            "src/safespeech/utils/__init__.py",
            "src/safespeech/utils/logging.py",
        ],
        commit_message="Add core package scaffolding\n\nSet up project configuration with pyproject.toml,\nconfiguration management, and logging utilities.",
    ),
    Milestone(
        number=2,
        name="Data Pipeline",
        description="Text preprocessing and dataset loading",
        files=[
            "src/safespeech/data/__init__.py",
            "src/safespeech/data/preprocessing.py",
            "src/safespeech/data/datasets.py",
            "tests/__init__.py",
            "tests/test_preprocessing.py",
        ],
        commit_message="Add data pipeline\n\nImplement text preprocessing for Indic languages\nand dataset loading for HASOC, MACD, BD-SHS datasets.",
    ),
    Milestone(
        number=3,
        name="Model Implementations",
        description="MHSC classifier, MHII explainer, MHIM mitigator",
        files=[
            "src/safespeech/models/__init__.py",
            "src/safespeech/models/classifier.py",
            "src/safespeech/models/explainer.py",
            "src/safespeech/models/mitigator.py",
            "tests/test_classifier.py",
        ],
        commit_message="Add model implementations\n\nImplement three core modules:\n- MHSC: Hate Speech Classifier using BERT\n- MHII: Hate Intensity Identifier using Integrated Gradients\n- MHIM: Hate Intensity Mitigator using MLM",
    ),
    Milestone(
        number=4,
        name="Training Infrastructure",
        description="Training loop and evaluation metrics",
        files=[
            "src/safespeech/training/__init__.py",
            "src/safespeech/training/trainer.py",
            "src/safespeech/training/metrics.py",
            "tests/test_metrics.py",
        ],
        commit_message="Add training infrastructure\n\nImplement training utilities with HuggingFace Trainer,\nk-fold cross-validation, and evaluation metrics.",
    ),
    Milestone(
        number=5,
        name="Pipeline and Scripts",
        description="End-to-end pipeline and CLI scripts",
        files=[
            "src/safespeech/pipeline/__init__.py",
            "src/safespeech/pipeline/safespeech.py",
            "scripts/train_classifier.py",
            "scripts/train_mlm.py",
            "scripts/run_pipeline.py",
            "scripts/evaluate.py",
        ],
        commit_message="Add end-to-end pipeline and CLI scripts\n\nImplement SafeSpeechPipeline orchestrating all modules,\nand CLI scripts for training and evaluation.",
    ),
    Milestone(
        number=6,
        name="Documentation",
        description="README and demo notebook",
        files=[
            "README.md",
            "notebooks/demo.ipynb",
        ],
        commit_message="Add documentation\n\nComplete README with installation and usage instructions,\nand add interactive demo notebook.",
    ),
    Milestone(
        number=7,
        name="Git Hooks",
        description="Pre-push hook for office hours enforcement",
        files=[
            ".githooks/pre-push",
            "scripts/install-hooks.sh",
            "scripts/staged_push.py",
        ],
        commit_message="Add Git hooks for push time enforcement\n\nAdd pre-push hook blocking pushes during office hours\n(09:00-19:00 IST) and installation script.",
    ),
]


def run_command(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    """Run a shell command."""
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def list_milestones() -> None:
    """List all milestones."""
    print("SafeSpeech Push Milestones")
    print("=" * 50)
    for m in MILESTONES:
        print(f"\nMilestone {m.number}: {m.name}")
        print(f"  {m.description}")
        print(f"  Files: {len(m.files)}")
        for f in m.files[:3]:
            print(f"    - {f}")
        if len(m.files) > 3:
            print(f"    ... and {len(m.files) - 3} more")


def check_status() -> None:
    """Check current Git status."""
    result = run_command(["git", "status", "--porcelain"], check=False)
    if result.returncode != 0:
        print("Error: Not a Git repository or Git not available")
        sys.exit(1)

    result = run_command(["git", "--no-pager", "log", "--oneline", "-5"], check=False)
    print("Recent commits:")
    print(result.stdout if result.stdout else "  (no commits yet)")

    result = run_command(["git", "remote", "-v"], check=False)
    print("\nRemotes:")
    print(result.stdout if result.stdout else "  (no remotes configured)")


def prepare_milestone(milestone_num: int, dry_run: bool = False) -> None:
    """Prepare files for a milestone commit."""
    if milestone_num < 0 or milestone_num >= len(MILESTONES):
        print(f"Error: Invalid milestone number {milestone_num}")
        print(f"Valid range: 0-{len(MILESTONES) - 1}")
        sys.exit(1)

    milestone = MILESTONES[milestone_num]
    repo_root = Path(__file__).parent.parent

    print(f"Preparing Milestone {milestone.number}: {milestone.name}")
    print("=" * 50)

    missing_files = []
    for f in milestone.files:
        path = repo_root / f
        if not path.exists():
            missing_files.append(f)

    if missing_files:
        print("\nWarning: Missing files:")
        for f in missing_files:
            print(f"  - {f}")
        print("\nThese files will be skipped.")

    existing_files = [f for f in milestone.files if (repo_root / f).exists()]

    if not existing_files:
        print("\nError: No files to add for this milestone")
        sys.exit(1)

    print(f"\nFiles to add ({len(existing_files)}):")
    for f in existing_files:
        print(f"  - {f}")

    print(f"\nCommit message:\n{milestone.commit_message}")

    if dry_run:
        print("\n[DRY RUN] No changes made.")
        return

    print("\nCommands to run:")
    print(f"  git add {' '.join(existing_files)}")
    print(f'  git commit -m "{milestone.commit_message.split(chr(10))[0]}"')
    print("  git push origin main")


def main() -> None:
    parser = argparse.ArgumentParser(description="Staged push helper for SafeSpeech")
    parser.add_argument("--milestone", "-m", type=int, help="Milestone number to prepare")
    parser.add_argument("--list", "-l", action="store_true", help="List all milestones")
    parser.add_argument("--status", "-s", action="store_true", help="Check current status")
    parser.add_argument("--dry-run", "-n", action="store_true", help="Show what would be done")

    args = parser.parse_args()

    if args.list:
        list_milestones()
    elif args.status:
        check_status()
    elif args.milestone is not None:
        prepare_milestone(args.milestone, args.dry_run)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
