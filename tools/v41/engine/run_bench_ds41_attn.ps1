[CmdletBinding()]
param(
    [string]$Executable = "build-attn/bench_ds41_attn.exe",
    [ValidateRange(3, 1000)][int]$Repeats = 20,
    [string]$Device,
    [switch]$Quick,
    [switch]$DispatchTest
)

$ErrorActionPreference = "Stop"
if ($DispatchTest -and ($Quick -or $PSBoundParameters.ContainsKey("Repeats"))) {
    throw "Dispatch testing runs a fixed correctness fixture."
}
if ($Quick -and $PSBoundParameters.ContainsKey("Repeats")) {
    throw "Quick mode uses 10 repeats and cannot be combined with -Repeats."
}

$exePath = (Resolve-Path -LiteralPath $Executable).Path
$exeHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $exePath).Hash.ToLowerInvariant()
$mode = if ($Quick) { "quick" } else { "full" }
$stem = if ($DispatchTest) { "ATTN_DISPATCH" } else { "ATTN_$mode" }
$latencyPath = Join-Path (Get-Location) "$stem.csv"
$errorsPath = Join-Path (Get-Location) "${stem}_ERR.csv"
$reportPath = Join-Path (Get-Location) "$stem.md"

$envNames = @("CUDA_VISIBLE_DEVICES", "GGML_CUDA_MXFP4_WMMA", "GGML_CUDA_INDEXER_VEC")
$previous = @{}
foreach ($name in $envNames) {
    $previous[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
}
try {
    if ($PSBoundParameters.ContainsKey("Device")) { $env:CUDA_VISIBLE_DEVICES = $Device }
    $visibility = $env:CUDA_VISIBLE_DEVICES
    $env:GGML_CUDA_MXFP4_WMMA = "1"
    Remove-Item Env:GGML_CUDA_INDEXER_VEC -ErrorAction SilentlyContinue
    $runArg = if ($DispatchTest) { "--dispatch-test" } elseif ($Quick) { "--quick" } else { "$Repeats" }
    & $exePath $latencyPath $errorsPath $runArg
    $runStatus = $LASTEXITCODE
} finally {
    foreach ($name in $envNames) {
        [Environment]::SetEnvironmentVariable($name, $previous[$name], "Process")
    }
}

if ((Get-FileHash -Algorithm SHA256 -LiteralPath $exePath).Hash.ToLowerInvariant() -ne $exeHash) {
    throw "The executable changed during the benchmark."
}
if ($DispatchTest) {
    if ($runStatus -in 0, 1) { Get-Content -LiteralPath $latencyPath }
    exit $runStatus
}
if ($runStatus -notin 0, 1) { throw "Benchmark exited with status $runStatus. CSVs may be incomplete." }
$totals = @(Import-Csv -LiteralPath $latencyPath | Where-Object { $_.stage -eq "total" })
$expectedTotals = if ($Quick) { 2 * 9 * 2 * 2 * 2 } else { 4 * 23 * 2 * 2 * 2 }
if ($totals.Count -ne $expectedTotals) {
    throw "Unexpected number of total timing rows ($($totals.Count))."
}

$result = [Collections.Generic.List[string]]::new()
$result.Add("# DS4.1 attention $mode sweep")
$result.Add("")
$result.Add(('CUDA_VISIBLE_DEVICES: `{0}` (empty means unset)' -f $visibility))
$result.Add("")
$result.Add('Executable SHA-256 `{0}`' -f $exeHash)
$result.Add("")
$result.Add(('Run command `& "{0}" {1}.csv {1}_ERR.csv {2}`' -f $exePath, $stem, $runArg))
$result.Add("")
$result.Add("Exit code $runStatus. Per-stage timings are in [$stem.csv]($stem.csv). Per-query-head errors are in [${stem}_ERR.csv](${stem}_ERR.csv).")
$result.Add("")
foreach ($path in @("CUR", "FUSED")) {
    $misses = @($totals | Where-Object { $_.path -eq $path -and $_.fp64_target_met -ne "1" }).Count
    $status = if ($misses -eq 0) { "MET" } else { "NOT MET ($misses timing cases)" }
    $result.Add("- $path vs FP64 relative L2 <= 1e-5 for all query heads: $status")
}
$result.Add("")
$result.Add("| Occupied tokens | Query rows | Ratio | Cache | CUR median (us) | FUSED median (us) | CUR / FUSED | FUSED rel L2 vs FP32 | FUSED rel L2 vs CUR | CUR rel L2 vs FP64 | FUSED rel L2 vs FP64 | Parity pass |")
$result.Add("| ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
foreach ($pair in ($totals | Group-Object occupied, rows, ratio, cache)) {
    $cur = $pair.Group | Where-Object path -eq "CUR"
    $fused = $pair.Group | Where-Object path -eq "FUSED"
    if (!$cur -or !$fused -or $pair.Count -ne 2) { throw "Incomplete timing pair for $($pair.Name)." }
    $speed = "{0:F3}" -f ([double]$cur.median_us / [double]$fused.median_us)
    $pass = if ($cur.pass -eq "1" -and $fused.pass -eq "1") { "yes" } else { "no" }
    $result.Add("| $($cur.occupied) | $($cur.rows) | $($cur.ratio) | $($cur.cache) | $($cur.median_us) | $($fused.median_us) | $speed | $($fused.max_rel_l2_ref) | $($fused.max_rel_l2_cur) | $($cur.max_rel_l2_fp64) | $($fused.max_rel_l2_fp64) | $pass |")
}
Set-Content -Encoding UTF8 -LiteralPath $reportPath -Value $result
exit $runStatus
