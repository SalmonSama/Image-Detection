# Start the Rust Axum backend (if not already running) and expose it over HTTPS via Cloudflare Tunnel
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Port = 8501
$HealthUrl = "http://127.0.0.1:$Port/api/health"

$running = $false
try {
    $r = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
    if ($r.status -eq "ok") { $running = $true }
} catch {}

if (-not $running) {
    Write-Host "[start] Launching Rust server on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
    $Exe = Join-Path $Root "rust-web\target\release\people-detection-web.exe"
    Start-Process -FilePath $Exe -WorkingDirectory $Root -WindowStyle Minimized
    for ($i = 0; $i -lt 15; $i++) {
        Start-Sleep -Milliseconds 500
        try {
            $r = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
            if ($r.status -eq "ok") { $running = $true; break }
        } catch {}
    }
    if (-not $running) {
        throw "Rust server did not become healthy on $HealthUrl"
    }
}
Write-Host "[ok] Rust backend is running at http://127.0.0.1:$Port" -ForegroundColor Green

$Cloudflared = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $Cloudflared) {
    $MachinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:PATH = "$UserPath;$MachinePath"
    $Cloudflared = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
}
if (-not $Cloudflared) {
    $WinGetHit = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter "cloudflared.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($WinGetHit) { $Cloudflared = $WinGetHit.FullName }
}
if (-not $Cloudflared) {
    throw "cloudflared not found. Install via: winget install --id Cloudflare.cloudflared -e"
}

Write-Host "[tunnel] Starting Cloudflare HTTPS Quick Tunnel -> http://127.0.0.1:$Port ..." -ForegroundColor Yellow
Write-Host "[info] Copy the generated https://*.trycloudflare.com URL and paste it into your Vercel site sidebar (or ?api=<URL>)." -ForegroundColor Cyan
& $Cloudflared tunnel --url "http://127.0.0.1:$Port"
