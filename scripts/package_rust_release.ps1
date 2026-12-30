# Assemble standalone portable Windows release folder: dist/HeavenJo_Rust/
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$out  = Join-Path $root "dist\HeavenJo_Rust"
New-Item -ItemType Directory -Force -Path $out | Out-Null

$exe = Join-Path $root "target\release\HeavenJo.exe"
if (-not (Test-Path $exe)) {
    throw "Release binary not found at $exe. Run: cargo build --release -p heavenjo-studio"
}
Copy-Item $exe -Destination $out -Force

$mjDll = "D:\ProgramData\anaconda3\envs_dir\drones\Lib\site-packages\mujoco\mujoco.dll"
if (Test-Path $mjDll) {
    Copy-Item $mjDll -Destination $out -Force
}
Copy-Item (Join-Path $root "assets") -Destination (Join-Path $out "assets") -Recurse -Force

Write-Host "Portable native Rust release assembled at: $out" -ForegroundColor Green
Get-ChildItem $out | Select-Object Name, Length | Format-Table -AutoSize
