Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$workspaceRoot = Split-Path -Parent $PSScriptRoot
$gitDir = Join-Path $workspaceRoot ".git"

if (-not (Test-Path -LiteralPath $gitDir)) {
    throw "Git repository is not initialized in $workspaceRoot. Run 'git init' or clone the repository first."
}

git -C $workspaceRoot rev-parse --show-toplevel | Out-Null
git -C $workspaceRoot config core.hooksPath .githooks

Write-Host "Git hooks installed via core.hooksPath=.githooks"
Write-Host "Pre-commit and pre-push will now run scripts/check_secrets.py"
