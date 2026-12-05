# Start our drone's Gazebo survey sim from Windows PowerShell (runs run.sh inside WSL Ubuntu-24.04).
#   .\run.ps1                      Gazebo 3D window + PID tuner window (press "Fly survey")
#   .\run.ps1 -Headless            no windows
#   .\run.ps1 -Mission             fly the survey once (Gazebo window shown), then metrics + plots
#   .\run.ps1 -Mission -Headless   same without windows
#   .\run.ps1 -Mission -Wind 4     with 4 m/s gusty crosswind
# Stop with Ctrl+C.
param([switch]$Headless, [switch]$Mission, [double]$Wind = 0)
$distro = "Ubuntu-24.04"
$wslDir = (wsl -d $distro -- wslpath -a "$PSScriptRoot").Trim()
$wslArgs = @()
if ($Headless) { $wslArgs += "--headless" }
if ($Mission) { $wslArgs += "--mission"; $wslArgs += "--wind"; $wslArgs += "$Wind" }
wsl -d $distro -- bash "$wslDir/run.sh" @wslArgs
if ($Mission -and $LASTEXITCODE -eq 0) {
    python "$PSScriptRoot\tools\mission_metrics.py"
    # chase + nadir camera frames -> pitch video and nadir time-lapse, if ffmpeg is installed
    if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
        & "$PSScriptRoot\tools\make_video.ps1"
    }
}
