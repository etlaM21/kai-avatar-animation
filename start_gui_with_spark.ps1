# Starts the Kimodo service on the Spark (with the SSH tunnel), then the GUI.
#
#   powershell -ExecutionPolicy Bypass -File .\start_gui_with_spark.ps1
#
# Window 1 (opens by itself): ONE ssh session that carries both the tunnel
# (laptop 127.0.0.1:9000 -> Spark 127.0.0.1:9000) and the service in its foreground.
# Closing that window or Ctrl+C there stops the service - on purpose, the service
# lives only as long as the login (CLAUDE.md, "Service lifetime"; no tmux/nohup).
#
# This window: waits until /health says the model is loaded, then starts gui.py
# with the venv's own python (same as activating the venv, but cannot fall back to
# system Python by accident).

param(
    [string]$SshHost = "spark",   # the "Host spark" entry in ~/.ssh/config
    [int]$Port = 9000,             # kimodo_service.py default
    [int]$WaitSeconds = 180        # password + ~25 s model load
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$python = Join-Path $root "venv\Scripts\python.exe"
$healthUrl = "http://127.0.0.1:$Port/health"

if (-not (Test-Path $python)) {
    Write-Host "No venv at $python - create it first (see CLAUDE.md, Environment)." -ForegroundColor Red
    exit 1
}

# Returns the /health answer, or $null while the tunnel or the service is not up yet.
function Get-SparkHealth {
    try {
        return Invoke-RestMethod -Uri $healthUrl -TimeoutSec 3
    } catch {
        return $null
    }
}

$health = Get-SparkHealth
if ($health -and $health.loaded) {
    Write-Host "Kimodo service already answers on port $Port - not starting a second one."
} else {
    # Runs on the Spark. Uses the service's own venv, or the old OSC venv until that exists
    # (remote_kimodo_service/README.md). No double quotes in here: Windows PowerShell 5.1
    # mangles them when passing arguments to ssh.exe.
    $remote = 'cd ~/project_kaspar/modules/kai-avatar-animation/remote_kimodo_service && ' +
              'if [ -x venv/bin/python ]; then PY=venv/bin/python; ' +
              'elif [ -x ../pipeline-network-osc/venv/bin/python ]; then PY=../pipeline-network-osc/venv/bin/python; ' +
              'else echo No Kimodo venv found on the Spark; exit 1; fi && ' +
              'exec $PY kimodo_service.py --port ' + $Port

    # -t: a terminal on the Spark, so Ctrl+C and closing the window reach the service.
    # ExitOnForwardFailure: fail loudly if something on the laptop already holds the port.
    $windowCmd = @"
`$host.UI.RawUI.WindowTitle = 'Kimodo service on $SshHost (close to stop)'
ssh -t -L ${Port}:127.0.0.1:${Port} -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes $SshHost '$remote'
Write-Host ''
Write-Host 'ssh ended - the Kimodo service is stopped.' -ForegroundColor Yellow
"@
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($windowCmd))
    Start-Process powershell -ArgumentList "-NoExit", "-EncodedCommand", $encoded

    Write-Host "Started ssh in a new window - enter your password there if asked."
    Write-Host "Waiting up to $WaitSeconds s for the model to load ..."
    $deadline = (Get-Date).AddSeconds($WaitSeconds)
    while ((Get-Date) -lt $deadline) {
        $health = Get-SparkHealth
        if ($health -and $health.loaded) { break }
        Start-Sleep -Seconds 2
    }
    if ($health -and $health.loaded) {
        Write-Host "Kimodo ready: $($health.model) on $($health.device)" -ForegroundColor Green
    } else {
        Write-Host "Spark not ready after $WaitSeconds s - starting the GUI anyway (cache only until it is; the Prompt tab's Spark indicator shows when it comes up)." -ForegroundColor Yellow
    }
}

# gui.py is run from the module root (it finds the .task model in mirroring\ by itself).
Set-Location $root
& $python gui.py
