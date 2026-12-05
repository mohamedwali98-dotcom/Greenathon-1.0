# Pitch video from a mission's camera frames (Windows, needs ffmpeg):
#   chase camera (8 Hz) at 4x speed, with the nadir camera (2 Hz) inset top-right, plus a nadir-only time-lapse.
#   .\make_video.ps1 [-Frames ..\out\frames] [-Out ..\out\survey_pitch.mp4] [-Title "..."]
param(
    [string]$Frames = "$PSScriptRoot\..\out\frames",
    [string]$Out = "$PSScriptRoot\..\out\survey_pitch.mp4",
    [string]$Title = "Greenathon survey quad - Gazebo, cascaded PID, lawnmower at 5 m - 4x speed"
)
$chase = "${Frames}_chase"
$font = "C\:/Windows/Fonts/arial.ttf"
$nadirStart = 0.75   # nadir frames start once airborne (z > 1 m, ~3 s sim = 0.75 s of video)
if (Test-Path "$chase\chase_00000.jpg") {
    $f = "[0:v]drawtext=fontfile='$font':text='$Title':x=16:y=h-36:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.45:boxborderw=6[bg];" +
         "[1:v]scale=320:240,setpts=PTS+$nadirStart/TB,drawbox=x=0:y=0:w=iw:h=ih:color=white@0.9:t=2," +
         "drawtext=fontfile='$font':text='nadir camera':x=8:y=8:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.45[n];" +
         "[bg][n]overlay=W-w-16:16:eof_action=pass[v]"
    ffmpeg -y -loglevel error -framerate 32 -i "$chase\chase_%05d.jpg" -framerate 8 -i "$Frames\frame_%04d.jpg" `
        -filter_complex $f -map "[v]" -c:v libx264 -pix_fmt yuv420p -crf 20 $Out
    Write-Host "pitch video -> $Out"
}
$lapse = [IO.Path]::ChangeExtension($Out, $null).TrimEnd('.') + "_nadir.mp4"
ffmpeg -y -loglevel error -framerate 16 -i "$Frames\frame_%04d.jpg" -vf "scale=960:-2" -c:v libx264 -pix_fmt yuv420p $lapse
Write-Host "nadir time-lapse -> $lapse"
