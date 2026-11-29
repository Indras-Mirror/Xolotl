[CmdletBinding()]
param(
    [string]$Executable = "build-attn/bench_ds41_attn.exe",
    [ValidateRange(3, 1000)][int]$Repeats = 20,
    [switch]$ProfileLegacy,
    [switch]$Quick,
    [switch]$DispatchTest
)

$ErrorActionPreference = "Stop"
$allow5080 = $env:BWL12_ALLOW_5080 -ceq "1"
if ($DispatchTest -and ($allow5080 -or $Quick -or $ProfileLegacy -or $PSBoundParameters.ContainsKey("Repeats"))) {
    throw "Dispatch testing requires the RTX 5060 Ti and runs a fixed correctness fixture."
}
if ($allow5080 -and (Get-Process | Where-Object ProcessName -eq "ds41_generate")) {
    throw "RTX 5080 refused: ds41_generate is running."
}
if ($Quick -and ($ProfileLegacy -or $PSBoundParameters.ContainsKey("Repeats"))) {
    throw "Quick mode uses 10 repeats and cannot be combined with -Repeats or -ProfileLegacy."
}

$deviceIndex = if ($allow5080) { "0" } else { "1" }
$expected = if ($allow5080) { "RTX 5080" } else { "RTX 5060 Ti" }
$exePath = (Resolve-Path -LiteralPath $Executable).Path
$exeHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $exePath).Hash.ToLowerInvariant()
$lockPath = "C:/AI/ds41-ista/gpu1.lock"
$mode = if ($Quick) { "quick" } else { "full" }
$stem = if ($DispatchTest) { "ATTN_DISPATCH_5060Ti" } elseif ($allow5080) { "ATTN_STEP3_5080_$mode" } else { "ATTN_STEP3_5060Ti_$mode" }
$latencyPath = Join-Path (Get-Location) "$stem.csv"
$errorsPath = Join-Path (Get-Location) "${stem}_ERR.csv"
$reportPath = Join-Path (Get-Location) "$stem.md"
$gpuNames = @(& nvidia-smi -i $deviceIndex --query-gpu=name --format=csv,noheader)
if ($LASTEXITCODE -ne 0 -or $gpuNames.Count -ne 1 -or
    $gpuNames[0].Trim() -cnotin @($expected, "NVIDIA GeForce $expected")) {
    throw "Expected $expected at GPU index $deviceIndex."
}

$envNames = @("CUDA_VISIBLE_DEVICES", "GGML_CUDA_MXFP4_WMMA", "GGML_CUDA_INDEXER_VEC", "BWL12_GPU_LOCK_TOKEN", "BWL12_GPU_LOCK_FALLBACK", "BWL12_FUSED_LEGACY")
$previous = @{}
foreach ($name in $envNames) {
    $previous[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
}

# CreateNew is atomic. A pre-existing lock belongs to another benchmark.
$lockFile = $null
try {
    $lockFile = [IO.File]::Open($lockPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
} catch {
    if (Test-Path -LiteralPath $lockPath) { throw "GPU1 benchmark lock is active." }
    if ($DispatchTest) { throw }
    if ($_.Exception.GetBaseException() -isnot [UnauthorizedAccessException]) { throw }
    Write-Output "LOCK_UNWRITABLE"
}
try {
    Remove-Item Env:BWL12_GPU_LOCK_FALLBACK, Env:BWL12_FUSED_LEGACY -ErrorAction SilentlyContinue
    if ($lockFile) {
        $env:BWL12_GPU_LOCK_TOKEN = "BWL-12 $env:USERNAME pid=$PID $([DateTimeOffset]::Now.ToString('o'))"
        $label = [Text.Encoding]::UTF8.GetBytes($env:BWL12_GPU_LOCK_TOKEN)
        $lockFile.Write($label, 0, $label.Length)
        $lockFile.Flush()
    } else {
        $usedMiB = & nvidia-smi -i $deviceIndex --query-gpu=memory.used --format=csv,noheader,nounits
        $used = 0
        if ($LASTEXITCODE -ne 0 -or ![int]::TryParse(($usedMiB -join "").Trim(), [ref]$used) -or
            $used -ge 954 -or (Test-Path -LiteralPath $lockPath)) {
            throw "GPU fallback requires an absent lock and less than 1 GB used."
        }
        $env:BWL12_GPU_LOCK_FALLBACK = "1"
    }
    $env:CUDA_VISIBLE_DEVICES = $deviceIndex
    $env:GGML_CUDA_MXFP4_WMMA = "1"
    Remove-Item Env:GGML_CUDA_INDEXER_VEC -ErrorAction SilentlyContinue
    if ($DispatchTest) {
        & $exePath $latencyPath $errorsPath "--dispatch-test"
    } elseif ($ProfileLegacy) {
        $env:BWL12_FUSED_LEGACY = "1"
        $profileArgs = @("--section", "LaunchStats", "--section", "Occupancy", "--section", "WarpStateStats",
                         "--kernel-name", "regex:fused_kernel", "--launch-count", "1",
                         "--export", "build-attn/step1", "--force-overwrite", $exePath,
                         "build-attn/step1-profile.csv", "build-attn/step1-profile-err.csv", "3", "4096", "1", "1")
        & ncu @profileArgs
    } else {
        $runArg = if ($Quick) { "--quick" } else { "$Repeats" }
        & $exePath $latencyPath $errorsPath $runArg
    }
    $runStatus = $LASTEXITCODE
} finally {
    if ($lockFile) {
        $lockFile.Dispose()
        Remove-Item -LiteralPath $lockPath
    }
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
if ($ProfileLegacy) { exit $runStatus }
if ($runStatus -notin 0, 1) { throw "Benchmark exited with status $runStatus. CSVs may be incomplete." }
$totals = @(Import-Csv -LiteralPath $latencyPath | Where-Object { $_.stage -eq "total" })
$expectedTotals = if ($Quick) { 2 * 9 * 2 * 2 * 2 } else { 4 * 23 * 2 * 2 * 2 }
if ($totals.Count -ne $expectedTotals) {
    throw "Unexpected number of total timing rows ($($totals.Count))."
}

$result = [Collections.Generic.List[string]]::new()
$result.Add("# BWL-12 step 3, $expected $mode sweep")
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
