# Run from any working directory with PowerShell; tools must already be installed.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

function Invoke-Checked {
    param([string]$Exe, [string[]]$ArgList)
    & $Exe @ArgList
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed (exit $LASTEXITCODE)" }
}

$python = if (Test-Path '.venv/Scripts/python.exe') { (Resolve-Path '.venv/Scripts/python.exe').Path } else { 'python' }
$env:Path += ';' + [Environment]::GetEnvironmentVariable('Path', 'User') + ';' + [Environment]::GetEnvironmentVariable('Path', 'Machine')
foreach ($tool in @('docker', 'kind', 'kubectl', $python)) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Missing prerequisite: $tool. See START_HERE_CN.md."
    }
}

Invoke-Checked -Exe docker -ArgList @('info')
Invoke-Checked -Exe $python -ArgList @('-m', 'unittest', 'discover', '-s', 'tests', '-v')
$clusters = & kind get clusters
if ($LASTEXITCODE -ne 0) { throw 'Cannot list kind clusters.' }
if ($clusters -notcontains 'tiger-ppo') {
    Invoke-Checked -Exe kind -ArgList @('create', 'cluster', '--name', 'tiger-ppo', '--config', 'k8s/kind-local.yaml')
} else {
    Write-Host 'Reusing existing tiger-ppo kind cluster.'
}
Invoke-Checked -Exe docker -ArgList @('build', '-t', 'tiger-ppo-workload:local', '.')
Invoke-Checked -Exe kind -ArgList @('load', 'docker-image', 'tiger-ppo-workload:local', '--name', 'tiger-ppo')
Invoke-Checked -Exe kubectl -ArgList @('--context', 'kind-tiger-ppo', 'apply', '-f', 'k8s/namespace.yaml')
Invoke-Checked -Exe $python -ArgList @('-m', 'tiger_ppo.virtual_k8s')
Invoke-Checked -Exe $python -ArgList @('-m', 'tiger_ppo.k8s_demo', '--capacity', '448', '--virtual-gpu')

Invoke-Checked -Exe kubectl -ArgList @('--context', 'kind-tiger-ppo', 'get', 'nodes')
Invoke-Checked -Exe kubectl -ArgList @('--context', 'kind-tiger-ppo', '-n', 'tiger-ppo-demo', 'get', 'jobs', '-o', 'wide')
Invoke-Checked -Exe kubectl -ArgList @('--context', 'kind-tiger-ppo', '-n', 'tiger-ppo-demo', 'get', 'pods', '-o', 'wide')
