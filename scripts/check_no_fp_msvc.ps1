<#
  Golden Invariant #2 on MSVC: 0 floating-point instructions in the ulac256 core library.
  Disassembles every core object file with `dumpbin /disasm` and fails on any x87 / SSE / AVX FP
  arithmetic, conversion, comparison or FMA. Pure register / memory moves, bitwise logic and
  shuffles (movaps, vxorps, vblendvps ...) carry no FP arithmetic and are reported, not failed.
  Run inside a VS developer environment:  check_no_fp_msvc.ps1 -Build <cmake build dir>
#>
param([Parameter(Mandatory = $true)][string]$Build)
$ErrorActionPreference = 'Stop'

$core = @('ulac_lpc','ulac_rans4','ulac_codec','ulac_packet','ulac_fec','ulac_plc','ulac_rx_matrix',
          'ulac_asrc','ulac_pll','ulac_playout','ulac_abr','ulac_avsync','ulac_av_bridge','ulac_simd_avx2')
$dir  = Join-Path $Build 'CMakeFiles\ulac256.dir'
if (-not (Test-Path $dir -PathType Container)) {
    $dir = Join-Path $Build 'ulac256.dir\Release'
}

$fp = '^(v?(add|sub|mul|div|sqrt|rsqrt|rcp|max|min|cmp\w*|comi|ucomi|round|addsub|hadd|hsub|dp)[sp][sd]' +
      '|vf(n?m)(add|sub|addsub|subadd)\d*[sp][sd]' +
      '|v?cvtt?\w*2\w*' +
      '|f(ld\w*|st(p|\b)\w*|ild|istt?p?|add\w*|sub\w*|mul\w*|div\w*|com\w*|ucom\w*|chs|abs|sqrt|sin|cos|scale|rndint|prem\w*|xch|2xm1|yl2x\w*|ptan|patan))$'

$bad = 0; $total = 0; $moves = @{}
foreach ($m in $core) {
    $obj = Join-Path $dir (Get-ChildItem $dir -Recurse -Filter "$m.cpp.obj" | Select-Object -First 1 | ForEach-Object { $_.FullName.Substring((Resolve-Path $dir).Path.Length + 1) })
    if (-not (Test-Path $obj -PathType Leaf)) { Write-Output "ERROR: object missing: $m"; exit 2 }
    $n = 0
    foreach ($line in (& dumpbin /nologo /disasm:nobytes $obj)) {
        if ($line -notmatch '^\s+[0-9A-Fa-f]{8,16}:\s+(\w+)') { continue }
        $op = $Matches[1].ToLower(); $n++
        if ($op -match $fp) { Write-Output "FAIL $m : $($line.Trim())"; $bad++ }
        elseif ($op -match '[sp][sd]$' -and $op -notmatch '^(v?p|movs|cmps|rep|stos|scas|lods)') { $moves[$op] = 1 + $moves[$op] }
    }
    if ($n -eq 0) { Write-Output "ERROR: 0 instructions disassembled for $m"; exit 2 }
    Write-Output ("{0,-16} {1,7} instructions" -f $m, $n)
    $total += $n
}
Write-Output ("non-arithmetic SSE/AVX moves/logic seen: " + (($moves.GetEnumerator() | Sort-Object Name | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join ' '))
if ($bad -ne 0) { Write-Output "check_no_fp_msvc: FAILED ($bad FP instructions)"; exit 1 }
Write-Output "check_no_fp_msvc: PASSED (0 FP instructions in $total, $($core.Count) objects)"
exit 0
