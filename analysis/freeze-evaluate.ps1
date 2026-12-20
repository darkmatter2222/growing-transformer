# Freeze stage: evaluate every completed run on the held-out test split, then rebuild reports.
# Requires CUDA_VISIBLE_DEVICES to be set by the caller (5090). Sequential, one GPU job at a time.
param([string]$Root = "runs/core")

$ErrorActionPreference = "Stop"
$completed = Get-ChildItem -Path $Root -Recurse -Filter summary.json | ForEach-Object {
    $s = Get-Content $_.FullName -Raw | ConvertFrom-Json
    if ($s.status -eq "completed") { $_.Directory.FullName }
}
Write-Output "Completed runs to finalize: $($completed.Count)"
foreach ($dir in $completed) {
    Write-Output "=== evaluate test: $dir ==="
    & .venv\Scripts\python.exe -m growlab.evaluate --run $dir --split test
    if ($LASTEXITCODE -ne 0) { Write-Output "FAILED: $dir (exit=$LASTEXITCODE)"; continue }
}
Write-Output "=== rebuild report: $Root ==="
& .venv\Scripts\python.exe -m growlab.report --root $Root
Write-Output "freeze-evaluate done"