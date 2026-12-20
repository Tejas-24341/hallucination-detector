param(
  [int]$N = 20,
  [int]$Seed = 42
)

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

function Run-Variant {
  param(
    [string]$Name,
    [string[]]$ExtraArgs
  )
  Write-Host "=== $Name ==="
  python eval/evaluate_api.py --n $N --seed $Seed @ExtraArgs
  $latest = Get-ChildItem -Path results -Directory -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
  if (-not $latest) {
    throw "No results folder found after $Name"
  }
  $dest = Join-Path results $Name
  if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
  New-Item -ItemType Directory -Path $dest | Out-Null
  Copy-Item -Path (Join-Path $latest.FullName '*') -Destination $dest -Recurse -Force
}

Run-Variant -Name baseline
Run-Variant -Name top1_original -ExtraArgs @('--pooling', 'top1', '--risk', 'original')
Run-Variant -Name maxk_original -ExtraArgs @('--pooling', 'maxk', '--risk', 'original')
Run-Variant -Name top1_v2 -ExtraArgs @('--pooling', 'top1', '--risk', 'v2')
Run-Variant -Name maxk_v2 -ExtraArgs @('--pooling', 'maxk', '--risk', 'v2')

python eval/make_ablation_table.py
