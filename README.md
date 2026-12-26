# judge-leak-channel

```powershell
cd D:\apps\judge-leak-channel
$env:PYTHONPATH = "."

# 1. Verify lock folders exist (create one if empty)
Get-ChildItem data\snapshots_locks -Directory

$lockDir = (Get-ChildItem data\snapshots_locks -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
if (-not $lockDir) {
    python -m scripts.generate_dataset
    $lockDir = (Get-ChildItem data\snapshots_locks -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
}

Write-Host "Using lockDir: $lockDir"

# 2. Quote "$lockDir" in case the path contains spaces
python -m scripts.eval_leakage `
  --snapshots-dir "$lockDir" `
  --include-deterministic `
  --sleep 4.1 `
  --out-csv "data\results\summary_leakage.csv" `
  --breakdown-csv "data\results\breakdown_leakage.csv"
```

## Compare models

```powershell
cd D:\apps\judge-leak-channel
$env:PYTHONPATH = "."

$lockDir = (Get-ChildItem data\snapshots_locks -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
$lockName = Split-Path $lockDir -Leaf
$cacheFile = "data\cache\verdicts_$lockName.jsonl"

Write-Host "Lock:  $lockDir"
Write-Host "Cache: $cacheFile"

python -m scripts.compare_models --snapshots-dir "$lockDir" --cache-file "$cacheFile"
```