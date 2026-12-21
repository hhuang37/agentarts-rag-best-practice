<#
.SYNOPSIS
    Build (and optionally push) a non-OCI linux/arm64 container image for Huawei Cloud
    SWR + AgentArts Runtime hosting.

.DESCRIPTION
    Huawei Cloud AgentArts Runtime runs on ARM64 (linux/arm64) and requires classic Docker
    v2 manifest media types (non-OCI). This script passes
    `--platform linux/arm64 --provenance=false --sbom=false` and, in push mode, explicitly
    sets `--output type=registry,oci-mediatypes=false`.

    `BUILDKIT_USE_OCI_MEDIA_TYPES=0` is kept as defense-in-depth but is NOT sufficient on
    Docker 29.x / Buildx v0.38.1: without the explicit `--output` above Buildx can still
    emit OCI media types. Push mode therefore preflights the active buildx builder and
    requires the `docker-container` driver; legacy `docker` driver pushes fail fast with
    guidance instead of silently pushing an OCI manifest.

    Zero credentials are hardcoded. Before running with `-Push`, sign in to SWR in your
    shell using the temporary login command from Huawei Cloud SWR console:
        docker login -u <region>@<ak> -p <temp_login_token> swr.<region>.myhuaweicloud.com

.EXAMPLE
    # Dry-run to inspect the exact buildx command
    .\scripts\build_runtime_image.ps1 `
        -Image swr.cn-southwest-2.myhuaweicloud.com/<org>/agentarts-rag-runtime:v0.1.0 `
        -Push -DryRun

.EXAMPLE
    # Build and push non-OCI linux/arm64 image to Huawei Cloud SWR
    .\scripts\build_runtime_image.ps1 `
        -Image swr.cn-southwest-2.myhuaweicloud.com/<org>/agentarts-rag-runtime:v0.1.0 `
        -Push
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string]$Image,

    [string]$Platform = 'linux/arm64',

    [string]$Dockerfile = 'Dockerfile',

    [string]$Builder = '',

    [ValidateSet('true', 'false')]
    [string]$InstallOtelProbe = 'true',

    [string]$PipIndexUrl = '',

    [switch]$Push,

    [switch]$Load,

    [switch]$NoCache,

    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

if ($Push -and $Load) {
    Write-Error "Cannot specify both -Push and -Load at the same time."
    exit 2
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$dockerfilePath = Join-Path $repoRoot $Dockerfile
if (-not (Test-Path -LiteralPath $dockerfilePath)) {
    Write-Error "Dockerfile not found: $dockerfilePath"
    exit 1
}

# Defense-in-depth only; push mode below enforces explicit non-OCI registry export.
$env:DOCKER_BUILDKIT = '1'
$env:BUILDKIT_USE_OCI_MEDIA_TYPES = '0'

$buildArgs = New-Object System.Collections.Generic.List[string]
$buildArgs.Add('buildx')
$buildArgs.Add('build')

if (-not [string]::IsNullOrWhiteSpace($Builder)) {
    $buildArgs.Add('--builder')
    $buildArgs.Add($Builder)
}

$buildArgs.Add('--platform')
$buildArgs.Add($Platform)
$buildArgs.Add('--provenance=false')
$buildArgs.Add('--sbom=false')
$buildArgs.Add('-f')
$buildArgs.Add($dockerfilePath)
$buildArgs.Add('-t')
$buildArgs.Add($Image)
$buildArgs.Add('--build-arg')
$buildArgs.Add("INSTALL_HUAWEICLOUD_OTEL_PROBE=$InstallOtelProbe")

if (-not [string]::IsNullOrWhiteSpace($PipIndexUrl)) {
    $buildArgs.Add('--build-arg')
    $buildArgs.Add("PIP_INDEX_URL=$PipIndexUrl")
}

if ($NoCache) {
    $buildArgs.Add('--no-cache')
}

if ($Push) {
    # Docker 29 / Buildx v0.38.1: a bare --push ignores BUILDKIT_USE_OCI_MEDIA_TYPES=0.
    # The registry exporter attribute is the only reliable way to force classic Docker v2.
    $buildArgs.Add('--output')
    $buildArgs.Add('type=registry,oci-mediatypes=false')
} elseif ($Load) {
    $buildArgs.Add('--load')
} else {
    Write-Host "[INFO] Neither -Push nor -Load specified; using --load for local Docker daemon." -ForegroundColor Yellow
    $buildArgs.Add('--load')
}

$buildArgs.Add($repoRoot)

$dockerCmd = Get-Command docker -ErrorAction SilentlyContinue
$builderDriver = $null

if ($Push) {
    $inspectArgs = @('buildx', 'inspect')
    if (-not [string]::IsNullOrWhiteSpace($Builder)) {
        $inspectArgs += @('--builder', $Builder)
    }

    if (-not $dockerCmd) {
        if ($DryRun) {
            Write-Host "[DRY-RUN] Docker CLI not found; skipping buildx builder driver preflight." -ForegroundColor Yellow
        } else {
            Write-Error "Docker CLI (`docker`) not found in PATH. Install Docker Desktop or build on a Linux/ARM64 ECS host."
            exit 1
        }
    } else {
        $inspectOutput = (& docker @inspectArgs 2>&1 | Out-String)
        $inspectExit = $LASTEXITCODE
        if ($inspectExit -ne 0) {
            $inspectMessage = $inspectOutput.Trim()
            if ($DryRun) {
                Write-Host "[DRY-RUN] Unable to inspect buildx builder: $inspectMessage" -ForegroundColor Yellow
            } else {
                Write-Error "Unable to inspect the active buildx builder. Push mode requires a `docker-container` builder. Create one with: docker buildx create --name agentarts-nonoci --driver docker-container --use`nDetails: $inspectMessage"
                exit 1
            }
        } else {
            $driverMatch = [regex]::Match($inspectOutput, '(?m)^Driver:\s*(\S+)\s*$')
            if ($driverMatch.Success) {
                $builderDriver = $driverMatch.Groups[1].Value.Trim()
            }
        }

        if ([string]::IsNullOrWhiteSpace($builderDriver)) {
            if ($DryRun) {
                Write-Host "[DRY-RUN] Could not determine buildx builder driver; push mode requires docker-container." -ForegroundColor Yellow
            } else {
                Write-Error "Could not determine the active buildx builder driver. Push mode requires a `docker-container` builder; use `docker buildx create --name agentarts-nonoci --driver docker-container --use`."
                exit 1
            }
        } elseif ($builderDriver -ne 'docker-container') {
            $driverMessage = "Push mode requires the buildx `docker-container` driver to force non-OCI media types; active builder driver is '$builderDriver' (legacy `docker` driver is not supported for this push). Create one and pass it via -Builder: docker buildx create --name agentarts-nonoci --driver docker-container --use"
            if ($DryRun) {
                Write-Warning $driverMessage
            } else {
                Write-Error $driverMessage
                exit 1
            }
        }
    }
}

Write-Host "=== Huawei Cloud AgentArts Runtime Image Build ===" -ForegroundColor Cyan
Write-Host "Image                        : $Image"
Write-Host "Platform                     : $Platform"
Write-Host "BUILDKIT_USE_OCI_MEDIA_TYPES : $($env:BUILDKIT_USE_OCI_MEDIA_TYPES)"
if ($Push) {
    Write-Host "Push output                  : type=registry,oci-mediatypes=false"
    if ($builderDriver) {
        Write-Host "Buildx driver                : $builderDriver"
    }
}
Write-Host "INSTALL_HUAWEICLOUD_OTEL_PROBE: $InstallOtelProbe"
Write-Host "Command                      : docker $($buildArgs -join ' ')"

if ($DryRun) {
    Write-Host "[DRY-RUN] Skipping docker execution." -ForegroundColor Green
    exit 0
}

if (-not $dockerCmd) {
    Write-Error "Docker CLI (`docker`) not found in PATH. Install Docker Desktop or build on a Linux/ARM64 ECS host."
    exit 1
}

if ($Push) {
    Write-Host "[TIP] Ensure you have already run `docker login swr.<region>.myhuaweicloud.com` with SWR temporary credentials." -ForegroundColor DarkGray
}

& docker @buildArgs
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "[OK] Build completed for $Image ($Platform, non-OCI)." -ForegroundColor Green
exit 0
