param([int]$Port = 8765, [string]$Results, [string]$Prices)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$python = if (Test-Path '.venv/Scripts/python.exe') { (Resolve-Path '.venv/Scripts/python.exe').Path } else { 'python' }
$env:Path += ';' + [Environment]::GetEnvironmentVariable('Path', 'User') + ';' + [Environment]::GetEnvironmentVariable('Path', 'Machine')
$workspace = Split-Path -Parent (Split-Path -Parent $PWD.Path)
if (-not $Results) {
    $candidate = Join-Path $workspace 'Green computing/results/joint448_loadcheck_01'
    if (Test-Path -LiteralPath $candidate) { $Results = $candidate }
}
if (-not $Prices) {
    $candidate = Join-Path $workspace 'Dataset/Eletricity Prices/ercot_2024_LZ_NORTH_seasonal_prices_final/seasonal_price_profiles_48.csv'
    if (Test-Path -LiteralPath $candidate) { $Prices = $candidate }
}
$arguments = @('-m', 'tiger_ppo.web_console', '--port', "$Port")
if ($Results) { $arguments += @('--results', $Results) }
if ($Prices) { $arguments += @('--prices', $Prices) }
& $python @arguments
exit $LASTEXITCODE
