param(
    [string]$Config = "",
    [string]$InputPath = "",
    [string]$ContextJson = "",
    [Nullable[int]]$NumSpeakers = $null,
    [string]$OutputRoot = "",
    [string]$RunName = "",
    [switch]$KeepIntermediateAudio
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$runnerPath = Join-Path $scriptDir "run_meeting_transcription.py"
$preferredPython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

if (-not (Test-Path -LiteralPath $runnerPath)) {
    throw "Runner script was not found: $runnerPath"
}

if (-not (Test-Path -LiteralPath $preferredPython)) {
    throw "Preferred Python runtime was not found: $preferredPython"
}

$arguments = @($runnerPath)
if ($Config) {
    $arguments += @("--config", $Config)
}
if ($InputPath) {
    $arguments += @("--input", $InputPath)
}
if ($ContextJson) {
    $arguments += @("--context-json", $ContextJson)
}
if ($NumSpeakers -ne $null) {
    $arguments += @("--num-speakers", [string]$NumSpeakers)
}
if ($OutputRoot) {
    $arguments += @("--output-root", $OutputRoot)
}
if ($RunName) {
    $arguments += @("--run-name", $RunName)
}
if ($KeepIntermediateAudio.IsPresent) {
    $arguments += "--keep-intermediate-audio"
}

Write-Host "[launcher] Using Python runtime: $preferredPython"
Write-Host "[launcher] Starting reusable transcription runner..."

& $preferredPython @arguments
exit $LASTEXITCODE
