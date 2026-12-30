# Assemble 100% self-contained portable Windows release folder & zip archive
$ErrorActionPreference = "Stop"
$root    = Split-Path -Parent $PSScriptRoot
$version = "v0.2.0"
$pkgName = "HeavenJo-$version-win64"
$out     = Join-Path $root "dist\$pkgName"
$zipPath = Join-Path $root "dist\$pkgName.zip"

if (Test-Path $out) { Remove-Item -Recurse -Force $out }
New-Item -ItemType Directory -Force -Path $out | Out-Null

$exe = Join-Path $root "target\release\HeavenJo.exe"
if (-not (Test-Path $exe)) {
    throw "Release binary not found at $exe. Run: cargo build --release -p heavenjo-studio"
}
Copy-Item $exe -Destination $out -Force

# Bundle MuJoCo C runtime DLL
$mjDll = "D:\ProgramData\anaconda3\envs_dir\drones\Lib\site-packages\mujoco\mujoco.dll"
if (-not (Test-Path $mjDll)) {
    throw "mujoco.dll not found at $mjDll"
}
Copy-Item $mjDll -Destination $out -Force

# Bundle MSVC runtime DLLs so HeavenJo.exe runs even on fresh Windows PCs without VC++ Redist
$vcDlls = @("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_atomic_wait.dll")
foreach ($dll in $vcDlls) {
    $src = Join-Path "$env:WINDIR\System32" $dll
    if (Test-Path $src) {
        Copy-Item $src -Destination $out -Force
    }
}

# Bundle built-in airframes (x500, iris) and scenes + license
Copy-Item (Join-Path $root "assets") -Destination (Join-Path $out "assets") -Recurse -Force
Copy-Item (Join-Path $root "LICENSE") -Destination $out -Force

# Write concise Chinese + English quick-start guide
$readme = @"
====================================================================
  HeavenJo $version (Windows x64 Native Rust + MuJoCo Edition)
  "Made in MuJoCo. Accelerated beyond real-time."
====================================================================

[快速上手 / Quick Start]
1. 双击 HeavenJo.exe 即可启动（零 Python、零 ROS、零 Gazebo 依赖）。
2. 点顶部绿色「起飞 1.5m」按钮（或按 R 键）从地面起飞悬停。
3. 鼠标与键盘操作：
   - 左键拖动：360° 旋转视角 (Orbit)
   - 右键 / 中键 / Shift+左键拖动：平移视角 (Pan)
   - 滚轮：缩放 (Zoom)
   - 双击 3D 画面：聚焦无人机 (Focus)
   - W/S/A/D：水平飞行 | R/F：上升/下降 | Q/E：偏航旋转
4. 三种飞控模式（左侧「控制源与飞控模式」下拉框）：
   - ① 界面手控（内置软 PX4）：手动期望面板 + 键盘直接飞
   - ② 外部脚本（UDP 14540）：你的 pymavlink 脚本连 udpin:0.0.0.0:14540
   - ③ 真 PX4 仿真（WSL2 SITL :4560）：通过 TCP 4560 锁步连接 WSL2 真实 PX4 固件
5. 右上角可一键切换 中文 / English。

GitHub: https://github.com/wangshanze/HeavenJo
"@
Set-Content -Path (Join-Path $out "README_使用说明.txt") -Value $readme -Encoding UTF8

# Create clean portable zip archive
if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
Compress-Archive -Path $out -DestinationPath $zipPath -CompressionLevel Optimal

$zipInfo = Get-Item $zipPath
Write-Host "`nPortable folder : $out" -ForegroundColor Green
Write-Host "Portable ZIP    : $zipPath ($([math]::Round($zipInfo.Length / 1MB, 2)) MB)" -ForegroundColor Cyan
Get-ChildItem $out | Select-Object Name, @{N="Size(MB)";E={[math]::Round($_.Length / 1MB, 2)}} | Format-Table -AutoSize
