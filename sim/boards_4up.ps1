# Open the 4-board P5 simulation (sim/boards_4up/index.html) in the default browser.
#   & "D:\Projects 2026\Greenathone 1.0\sim\boards_4up.ps1"            # open
#   & "D:\Projects 2026\Greenathone 1.0\sim\boards_4up.ps1" -Rebuild   # rebuild from sim/boards.json first
#                                                                       # (after putting in the measured numbers)
param([switch]$Rebuild)

$page = Join-Path $PSScriptRoot "boards_4up\index.html"

if ($Rebuild) {
    python (Join-Path $PSScriptRoot "boards_4up.py")
    if ($LASTEXITCODE -ne 0) { Write-Error "boards_4up.py failed"; exit 1 }
}
if (-not (Test-Path $page)) { Write-Error "Missing $page : run with -Rebuild"; exit 1 }
Start-Process $page
