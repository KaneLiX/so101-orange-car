# Runs project commands inside the LeRobot conda environment (no `conda activate` needed).
# Usage: powershell -ExecutionPolicy Bypass -File run.ps1 check
if (-not $env:LEROBOT_ENV) { $env:LEROBOT_ENV = "$env:USERPROFILE\miniforge3\envs\lerobot" }
$env:PATH = "$env:LEROBOT_ENV;$env:LEROBOT_ENV\Library\bin;$env:LEROBOT_ENV\Scripts;$env:PATH"
$env:PYTHONUTF8 = "1"
Push-Location $PSScriptRoot
try { python -m orange_car @args; $code = $LASTEXITCODE } finally { Pop-Location }
exit $code
