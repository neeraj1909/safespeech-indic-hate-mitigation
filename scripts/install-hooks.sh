#!/usr/bin/env bash
#
# Install Git hooks for the safespeech repository
#
# This script configures Git to use the .githooks directory for hooks,
# which includes the pre-push hook that blocks pushes during office hours.
#
# Usage: ./scripts/install-hooks.sh
#
# Reference: https://git-scm.com/docs/git-config#Documentation/git-config.txt-corehooksPath

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
HOOKS_DIR="$REPO_ROOT/.githooks"

echo "Installing Git hooks for safespeech..."
echo ""

if [ ! -d "$HOOKS_DIR" ]; then
    echo "Error: Hooks directory not found: $HOOKS_DIR"
    exit 1
fi

if [ ! -d "$REPO_ROOT/.git" ]; then
    echo "Error: Not a Git repository: $REPO_ROOT"
    echo "Please run 'git init' first."
    exit 1
fi

chmod +x "$HOOKS_DIR/pre-push"

git config core.hooksPath "$HOOKS_DIR"

echo "Git hooks installed successfully."
echo ""
echo "Configuration:"
echo "  core.hooksPath = $HOOKS_DIR"
echo ""
echo "Installed hooks:"
ls -la "$HOOKS_DIR"
echo ""
echo "The pre-push hook will block pushes during office hours:"
echo "  09:00 - 19:00 Asia/Kolkata (IST)"
echo ""
echo "To uninstall: git config --unset core.hooksPath"
