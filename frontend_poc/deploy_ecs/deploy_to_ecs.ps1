<#
.SYNOPSIS
Deploy frontend_poc/ to a Linux ECS host over SSH and verify the public endpoint.

.DESCRIPTION
Uploads server.py, index.html, and deploy_ecs/install_on_ecs.sh, writes
/etc/agentarts-frontend.env through SSH stdin (chmod 600), runs the idempotent
installer, and checks the public HTTP responses. Secrets are never printed and
never passed as remote command-line arguments.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File .\frontend_poc\deploy_ecs\deploy_to_ecs.ps1 -HostIp 203.0.113.10 -KeyPath C:\keys\ecs.pem
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$HostIp,

    [string]$User = "root",

    [string]$KeyPath = "",

    [int]$Port = 80,

    [string]$DemoPassword = "",

    [string]$DemoUsername = "demo",

    [string]$EnvFile = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$DeployDir = $PSScriptRoot
$RepoRoot = Split-Path -Parent (Split-Path -Parent $DeployDir)
if ([string]::IsNullOrWhiteSpace($EnvFile)) {
    $EnvFile = Join-Path $RepoRoot ".env"
}

function Read-DotEnvValue {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Key
    )
    if (-not (Test-Path -LiteralPath $Path)) {
        throw "Env file not found: $Path"
    }
    $lines = [System.IO.File]::ReadAllLines($Path, [System.Text.Encoding]::UTF8)
    foreach ($line in $lines) {
        $trimmed = $line.Trim()
        if ($trimmed.Length -eq 0 -or $trimmed.StartsWith("#")) { continue }
        if ($trimmed.StartsWith("export ")) { $trimmed = $trimmed.Substring(7).TrimStart() }
        $eq = $trimmed.IndexOf("=")
        if ($eq -lt 1) { continue }
        $name = $trimmed.Substring(0, $eq).Trim()
        if ($name -ne $Key) { continue }
        $value = $trimmed.Substring($eq + 1).Trim()
        if ($value.Length -ge 2) {
            $first = $value.Substring(0, 1)
            $last = $value.Substring($value.Length - 1, 1)
            if (($first -eq '"' -and $last -eq '"') -or ($first -eq "'" -and $last -eq "'")) {
                $value = $value.Substring(1, $value.Length - 2)
            }
        }
        return $value
    }
    return ""
}

function Format-EnvValue {
    param([AllowEmptyString()][string]$Value)
    $escaped = $Value.Replace("\", "\\").Replace('"', '\"')
    return '"' + $escaped + '"'
}

function Assert-ExitCode {
    param(
        [Parameter(Mandatory = $true)][int]$Code,
        [Parameter(Mandatory = $true)][string]$Action
    )
    if ($Code -ne 0) {
        throw "$Action failed (exit code $Code)."
    }
}

function Invoke-HttpResult {
    param(
        [Parameter(Mandatory = $true)][string]$Uri,
        [string]$Method = "GET",
        [AllowEmptyString()][string]$Body = "",
        [AllowEmptyString()][string]$Authorization = ""
    )
    $headers = @{}
    if (-not [string]::IsNullOrEmpty($Authorization)) {
        $headers["Authorization"] = $Authorization
    }
    try {
        $params = @{
            Uri             = $Uri
            Method          = $Method
            UseBasicParsing = $true
            TimeoutSec      = 20
            Headers         = $headers
            ErrorAction     = "Stop"
        }
        if (-not [string]::IsNullOrEmpty($Body)) {
            $params["Body"] = $Body
            $params["ContentType"] = "application/json"
        }
        $response = Invoke-WebRequest @params
        return @{ StatusCode = [int]$response.StatusCode; Content = [string]$response.Content }
    } catch {
        $webResponse = $_.Exception.Response
        if ($null -eq $webResponse) { throw }
        $statusCode = [int]$webResponse.StatusCode
        $content = ""
        try {
            $stream = $webResponse.GetResponseStream()
            if ($null -ne $stream) {
                $reader = New-Object System.IO.StreamReader($stream)
                try { $content = $reader.ReadToEnd() } finally { $reader.Close() }
            }
        } catch {
            $content = ""
        }
        return @{ StatusCode = $statusCode; Content = $content }
    }
}

if ([string]::IsNullOrWhiteSpace($DemoPassword)) {
    $secure = Read-Host -Prompt "Enter DEMO_ACCESS_PASSWORD" -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try {
        $DemoPassword = [Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)
    } finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }
}
if ([string]::IsNullOrWhiteSpace($DemoPassword)) {
    throw "DEMO_ACCESS_PASSWORD must not be empty."
}
if ([string]::IsNullOrWhiteSpace($DemoUsername)) {
    $DemoUsername = "demo"
}

$RuntimeUrl = Read-DotEnvValue -Path $EnvFile -Key "RUNTIME_INVOCATIONS_URL"
if ([string]::IsNullOrWhiteSpace($RuntimeUrl)) {
    throw "RUNTIME_INVOCATIONS_URL is missing from $EnvFile."
}
$RuntimeApiKey = Read-DotEnvValue -Path $EnvFile -Key "RUNTIME_API_KEY"
if ([string]::IsNullOrWhiteSpace($RuntimeApiKey)) {
    throw "RUNTIME_API_KEY is missing from $EnvFile."
}

foreach ($commandName in @("ssh", "scp")) {
    if ($null -eq (Get-Command $commandName -ErrorAction SilentlyContinue)) {
        throw "$commandName was not found in PATH."
    }
}

$FrontendDir = Join-Path $RepoRoot "frontend_poc"
$ServerPy = Join-Path $FrontendDir "server.py"
$IndexHtml = Join-Path $FrontendDir "index.html"
$InstallSh = Join-Path (Join-Path $FrontendDir "deploy_ecs") "install_on_ecs.sh"
foreach ($localFile in @($ServerPy, $IndexHtml, $InstallSh)) {
    if (-not (Test-Path -LiteralPath $localFile)) {
        throw "Required local file not found: $localFile"
    }
}

$SshOptions = @("-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=15")
if (-not [string]::IsNullOrWhiteSpace($KeyPath)) {
    if (-not (Test-Path -LiteralPath $KeyPath)) {
        throw "SSH key not found: $KeyPath"
    }
    $SshOptions += @("-i", $KeyPath)
}
$SshTarget = "{0}@{1}" -f $User, $HostIp
$RemoteDir = "/tmp/agentarts-frontend-deploy-{0}" -f (Get-Date -Format "yyyyMMddHHmmss")

Write-Host "[deploy] Creating remote staging directory..."
& ssh @SshOptions $SshTarget "mkdir -p '$RemoteDir'"
Assert-ExitCode -Code $LASTEXITCODE -Action "Remote mkdir"

Write-Host "[deploy] Uploading server.py, index.html, install_on_ecs.sh..."
& scp @SshOptions $ServerPy $IndexHtml $InstallSh ("{0}:{1}/" -f $SshTarget, $RemoteDir)
Assert-ExitCode -Code $LASTEXITCODE -Action "Upload frontend files"

Write-Host "[deploy] Writing /etc/agentarts-frontend.env via SSH stdin (chmod 600)..."
$EnvLines = @(
    "HOST=0.0.0.0",
    ("PORT={0}" -f $Port),
    "UPSTREAM_TIMEOUT_SECONDS=120",
    ("RUNTIME_INVOCATIONS_URL={0}" -f (Format-EnvValue $RuntimeUrl)),
    ("RUNTIME_API_KEY={0}" -f (Format-EnvValue $RuntimeApiKey)),
    ("DEMO_ACCESS_PASSWORD={0}" -f (Format-EnvValue $DemoPassword)),
    ("DEMO_ACCESS_USERNAME={0}" -f (Format-EnvValue $DemoUsername))
)
$EnvContent = ($EnvLines -join "`n") + "`n"
$EnvBase64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($EnvContent))
$RemoteEnvCommand = 'if [ $(id -u) -eq 0 ]; then umask 077; tr -d ''\r\n'' | base64 -d > /etc/agentarts-frontend.env && chmod 600 /etc/agentarts-frontend.env; else tr -d ''\r\n'' | base64 -d | sudo sh -c ''umask 077; cat > /etc/agentarts-frontend.env && chmod 600 /etc/agentarts-frontend.env''; fi'
$PreviousOutputEncoding = $OutputEncoding
try {
    $OutputEncoding = [System.Text.Encoding]::ASCII
    $EnvBase64 | & ssh @SshOptions $SshTarget $RemoteEnvCommand
    Assert-ExitCode -Code $LASTEXITCODE -Action "Write /etc/agentarts-frontend.env"
} finally {
    $OutputEncoding = $PreviousOutputEncoding
}

Write-Host "[deploy] Running install_on_ecs.sh on the ECS host..."
$RemoteInstall = ('if [ "$(id -u)" -eq 0 ]; then bash REMOTE_DIR/install_on_ecs.sh; else sudo bash REMOTE_DIR/install_on_ecs.sh; fi').Replace("REMOTE_DIR", $RemoteDir)
& ssh @SshOptions $SshTarget $RemoteInstall
Assert-ExitCode -Code $LASTEXITCODE -Action "Remote install"

& ssh @SshOptions $SshTarget "rm -rf '$RemoteDir'"
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Could not remove remote staging directory: $RemoteDir"
}

$BaseUrl = if ($Port -eq 80) { "http://{0}" -f $HostIp } else { "http://{0}:{1}" -f $HostIp, $Port }

Write-Host "[verify 1/4] GET /healthz..."
$health = Invoke-HttpResult -Uri ("{0}/healthz" -f $BaseUrl)
if ($health.StatusCode -ne 200) { throw "healthz returned HTTP $($health.StatusCode)." }
$healthJson = $health.Content | ConvertFrom-Json
if ($healthJson.demo_auth_enabled -ne $true) {
    throw "healthz reports demo_auth_enabled is not true."
}
if ($healthJson.runtime_api_key_configured -ne $true) {
    throw "healthz reports runtime_api_key_configured is not true."
}

Write-Host "[verify 2/4] Unauthenticated GET / must return 401..."
$rootUnauth = Invoke-HttpResult -Uri ("{0}/" -f $BaseUrl)
if ($rootUnauth.StatusCode -ne 401) {
    throw "Unauthenticated GET / expected 401, got $($rootUnauth.StatusCode)."
}

Write-Host "[verify 3/4] Unauthenticated POST /api/chat must return 401..."
$chatBody = '{"query":"ping","mode":"mock"}'
$chatUnauth = Invoke-HttpResult -Uri ("{0}/api/chat" -f $BaseUrl) -Method "POST" -Body $chatBody
if ($chatUnauth.StatusCode -ne 401) {
    throw "Unauthenticated POST /api/chat expected 401, got $($chatUnauth.StatusCode)."
}

Write-Host "[verify 4/4] Authenticated GET / must return 200..."
$authToken = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes(("{0}:{1}" -f $DemoUsername, $DemoPassword)))
$rootAuth = Invoke-HttpResult -Uri ("{0}/" -f $BaseUrl) -Authorization ("Basic {0}" -f $authToken)
if ($rootAuth.StatusCode -ne 200) {
    throw "Authenticated GET / expected 200, got $($rootAuth.StatusCode)."
}

Write-Host ("Deployment verified. Public demo URL: {0}/" -f $BaseUrl)
Write-Host "Open the URL in a browser and sign in with the configured demo username and password."
