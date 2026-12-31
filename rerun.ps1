Set-Location -LiteralPath $PSScriptRoot
$env:MPLCONFIGDIR="$PWD/build"
$env:MPLBACKEND="Agg"
.venv/Scripts/python.exe experiment.py
if ($LASTEXITCODE -ne 0) {throw 'Experiment failed'}
.venv/Scripts/python.exe plots.py
