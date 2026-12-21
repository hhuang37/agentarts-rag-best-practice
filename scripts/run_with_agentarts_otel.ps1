<#
.SYNOPSIS
    Silently load `.env` variables into the current process and launch a Python script
    under Huawei Cloud AgentArts official OpenTelemetry auto-instrumentation
    (`opentelemetry-instrument` / `auto_instrumentation` `sitecustomize.py`).

.DESCRIPTION
    1. Silently injects key=value entries from `.env` into the process environment BEFORE
       Python starts, so Huawei Cloud AgentArts OTel Distro & Configurator read all 6
       official variables (`agentarts_agentops_*`, `agent_resource_id`, `agent_name`,
       `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`) at interpreter startup.
       Never prints any environment variable values.
    2. On Windows, `opentelemetry-instrument` calls `os.execl()`, which spawns a detached
       child process and exits immediately with code 0 (losing stdout/stderr and exit codes).
       This launcher uses the exact same official OpenTelemetry `auto_instrumentation`
       `sitecustomize.py` bootstrap (`PYTHONPATH` injection) and executes
       `uv run --no-sync python @ScriptArgs` synchronously so logs, spans, and exit codes
       propagate cleanly on Windows.

.EXAMPLE
    .\scripts\run_with_agentarts_otel.ps1 scripts/run_demo.py --mode live --memory agentarts
#>

[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs
)

$ErrorActionPreference = 'Stop'

if (-not $ScriptArgs -or $ScriptArgs.Count -eq 0) {
    Write-Error "Usage: .\scripts\run_with_agentarts_otel.ps1 <script.py> [args...]"
    exit 2
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $repoRoot '.env'
if (-not (Test-Path -LiteralPath $envFile)) {
    $envFile = Join-Path (Get-Location).Path '.env'
}

# When the official Huawei Cloud probe is enabled, skip legacy manual OTLP keys from .env
# so `HuaweiLangChainConfigurator` derives the canonical `AgentArts.<agent_resource_id>.default`
# service.name and gRPC OTLP trace endpoint/headers cleanly without collisions.
$legacyOtelKeys = @(
    'OTEL_SERVICE_NAME',
    'OTEL_EXPORTER_OTLP_ENDPOINT',
    'OTEL_EXPORTER_OTLP_HEADERS'
)

$parsedEntries = New-Object System.Collections.Generic.List[object]
$probeEnabledInEnvFile = $false

if (Test-Path -LiteralPath $envFile) {
    foreach ($rawLine in (Get-Content -LiteralPath $envFile -Encoding UTF8)) {
        $line = $rawLine.Trim()
        if ([string]::IsNullOrWhiteSpace($line) -or $line.StartsWith('#')) {
            continue
        }
        if ($line.StartsWith('export ')) {
            $line = $line.Substring(7).Trim()
        }
        $eqIdx = $line.IndexOf('=')
        if ($eqIdx -le 0) {
            continue
        }
        $key = $line.Substring(0, $eqIdx).Trim()
        $val = $line.Substring($eqIdx + 1).Trim()
        if (($val.Length -ge 2) -and (
            ($val.StartsWith('"') -and $val.EndsWith('"')) -or
            ($val.StartsWith("'") -and $val.EndsWith("'"))
        )) {
            $val = $val.Substring(1, $val.Length - 2)
        }
        if ([string]::IsNullOrEmpty($key)) {
            continue
        }
        if ($key -eq 'agentarts_agentops_otel_agent_apm_enable' -and $val.ToLowerInvariant() -eq 'true') {
            $probeEnabledInEnvFile = $true
        }
        $parsedEntries.Add([PSCustomObject]@{ Key = $key; Value = $val })
    }
}

foreach ($entry in $parsedEntries) {
    if ([string]::IsNullOrEmpty($entry.Value)) {
        continue
    }
    if ($probeEnabledInEnvFile -and ($legacyOtelKeys -contains $entry.Key)) {
        continue
    }
    # Preserve explicit caller overrides in the current shell while populating unset keys from .env
    $existing = [System.Environment]::GetEnvironmentVariable($entry.Key, 'Process')
    if ([string]::IsNullOrEmpty($existing)) {
        [System.Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, 'Process')
    }
}

# Set resilient gRPC OTLP export defaults (gzip + 30s timeout) when not overridden by caller/.env
# so large LangGraph state spans never hit gRPC DEADLINE_EXCEEDED over WAN links.
if ($probeEnabledInEnvFile) {
    if ([string]::IsNullOrEmpty([System.Environment]::GetEnvironmentVariable('OTEL_EXPORTER_OTLP_COMPRESSION', 'Process'))) {
        [System.Environment]::SetEnvironmentVariable('OTEL_EXPORTER_OTLP_COMPRESSION', 'gzip', 'Process')
    }
    if ([string]::IsNullOrEmpty([System.Environment]::GetEnvironmentVariable('OTEL_EXPORTER_OTLP_TIMEOUT', 'Process'))) {
        [System.Environment]::SetEnvironmentVariable('OTEL_EXPORTER_OTLP_TIMEOUT', '30', 'Process')
    }
}

# Locate standard `opentelemetry.instrumentation.auto_instrumentation` (same directory that
# `opentelemetry-instrument` prepends to PYTHONPATH before exec) and launch synchronously.
$autoInstDir = (& uv run --no-sync python -c "import os, opentelemetry.instrumentation.auto_instrumentation as ai; print(os.path.dirname(os.path.abspath(ai.__file__)))").Trim()
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($autoInstDir)) {
    Write-Error "Failed to locate opentelemetry.instrumentation.auto_instrumentation in .venv."
    exit 1
}

$cwdPath = (Get-Location).Path
$existingPyPath = [System.Environment]::GetEnvironmentVariable('PYTHONPATH', 'Process')
$pyPathParts = New-Object System.Collections.Generic.List[string]
$pyPathParts.Add($autoInstDir)
$pyPathParts.Add($cwdPath)
if (-not [string]::IsNullOrWhiteSpace($existingPyPath)) {
    foreach ($p in ($existingPyPath -split [System.IO.Path]::PathSeparator)) {
        if (-not [string]::IsNullOrWhiteSpace($p) -and ($p -ne $autoInstDir) -and ($p -ne $cwdPath)) {
            $pyPathParts.Add($p)
        }
    }
}
[System.Environment]::SetEnvironmentVariable(
    'PYTHONPATH',
    ($pyPathParts -join [System.IO.Path]::PathSeparator),
    'Process'
)

& uv run --no-sync python @ScriptArgs
exit $LASTEXITCODE
