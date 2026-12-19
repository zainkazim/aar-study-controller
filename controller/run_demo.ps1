param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $Arguments
)

# Official study launcher. Keep the controller and database in this study_aar
# tree; this wrapper must never redirect into demo_aar.
$studyRoot = $PSScriptRoot
$aarPretestPython = '<BINSIM_DIR>\aarbinsim_env\Scripts\python.exe'
$aarController = Join-Path $studyRoot 'study2.py'
$aarDatabase = Join-Path $studyRoot '..\..\rt_database\bs\generated_databases\mat\STUDY_v2\filters_rt_Sem_line_front_STUDY_v2_HPEQ.mat'

foreach ($requiredPath in @($aarPretestPython, $aarController, $aarDatabase)) {
    if (-not (Test-Path -LiteralPath $requiredPath)) {
        throw "Required study path was not found: $requiredPath"
    }
}

& $aarPretestPython $aarController --database (Resolve-Path -LiteralPath $aarDatabase).Path @Arguments
exit $LASTEXITCODE
