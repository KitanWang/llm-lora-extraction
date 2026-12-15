# Run each stage in a separate process to release the full CUDA context.
param(
    [ValidateSet('train', 'collect', 'base', 'qlora', 'score')]
    [string]$StartAt = 'train',
    [int]$BatchSize = 4,
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '2'
$env:HF_HUB_DISABLE_PROGRESS_BARS = '1'
$python = Join-Path $PWD 'venv\Scripts\python.exe'
$run = Join-Path $PWD 'outputs\run_7b'
New-Item -ItemType Directory -Force -Path $run | Out-Null
$timeline = Join-Path $run 'timeline.log'
function Write-RunEvent([string]$message) {
    $line = "$(Get-Date -Format o) $message"
    Add-Content -LiteralPath $timeline -Value $line -Encoding utf8
    Write-Output $line
}
function Invoke-BenchmarkStage([string]$stage, [string[]]$arguments) {
    Write-RunEvent "Starting $stage"
    $log = Join-Path $run "$stage.log"
    & $python -u @arguments *> $log
    $status = $LASTEXITCODE
    if ($status -ne 0) {
        Write-RunEvent "Failed $stage (exit $status)"
        Get-Content -LiteralPath $log -Tail 25
        throw "See $log"
    }
    Write-RunEvent "Completed $stage"
}
$stages = @('train', 'collect', 'base', 'qlora', 'score')
if ($StartAt -eq 'train' -and (Test-Path 'reports/retrain_7b/training.json')) {
    throw 'Published results exist. Use the separate reproduction directory described in reports/retrain_7b/README.md.'
}
Invoke-BenchmarkStage 'check' @('scripts/benchmark_7b.py', 'check')
foreach ($stage in $stages[$stages.IndexOf($StartAt)..($stages.Length - 1)]) {
    if ($stage -eq 'train') {
        if (Test-Path 'outputs/qwen25-7b-qlora/train_metrics.json') {
            throw 'Completed training already exists. Use -StartAt collect.'
        }
        $arguments = @('-m', 'llm_extract.train.sft', '--config', 'configs/qwen25-7b-qlora.yaml')
        if ($Resume) { $arguments += @('--resume-from-checkpoint', 'auto') }
    } else {
        $arguments = @('scripts/benchmark_7b.py', $stage, '--batch-size', $BatchSize)
    }
    Invoke-BenchmarkStage $stage $arguments
}
Write-RunEvent 'Done'
