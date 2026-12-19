param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $Arguments
)

# Official study launcher. Keep the master and all study files in this
# study_aar tree; this wrapper must never redirect into demo_aar.
$studyRoot = $PSScriptRoot
$aarPretestPython = '<BINSIM_DIR>\aarbinsim_env\Scripts\python.exe'
$aarPretestMaster = Join-Path $studyRoot 'pretest_master.py'

foreach ($requiredPath in @($aarPretestPython, $aarPretestMaster)) {
    if (-not (Test-Path -LiteralPath $requiredPath)) {
        throw "Required study path was not found: $requiredPath"
    }
}

& $aarPretestPython $aarPretestMaster @Arguments
exit $LASTEXITCODE
