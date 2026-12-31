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

# Bundle built-in airframes (x500, iris, px4vision, typhoon_h480, qav250), scenes (slalom_tilted_gap, courtyard_pillars, warehouse_logistics, industrial_park), MAVLink demo script & license
Copy-Item (Join-Path $root "assets") -Destination (Join-Path $out "assets") -Recurse -Force
New-Item -ItemType Directory -Force -Path (Join-Path $out "examples") | Out-Null
Copy-Item (Join-Path $root "examples\02_mavlink_offboard_demo.py") -Destination (Join-Path $out "examples") -Force
Copy-Item (Join-Path $root "LICENSE") -Destination $out -Force

# Write concise Chinese + English quick-start guide
$readme = @"
====================================================================
  HeavenJo $version (Windows x64 Native Rust + MuJoCo Edition)
  "Made in MuJoCo. Accelerated beyond real-time."
====================================================================

[快速上手 / Quick Start]
1. 双击 HeavenJo.exe 即可启动（零 ROS、零 Gazebo 依赖，原生 4x MSAA HiDPI）。
2. 点顶部「起飞」按钮（或按 R 键）从地面起飞至 1.5m 悬停。
3. 鼠标与键盘操作：
   - 左键拖动：360° 旋转视角 (Orbit)
   - 右键 / 中键 / Shift+左键拖动：平移视角 (Pan)
   - 滚轮：缩放 (Zoom)
   - 双击 3D 画面：聚焦无人机 (Focus)
   - W/S/A/D：水平飞行 | R/F：上升/下降 | Q/E：偏航旋转
4. 顶部「导入 XML」支持自适应识别：
   - 纯场景 XML -> 保留当前机型并自动注入
   - 纯机型 XML -> 保留当前场景并替换飞机模型
   - 完整场景+飞机 XML -> 原样加载
5. 右侧检查器「控制」支持三种飞控模式：
   - 手控：内置软 PX4（支持直接输入数值或 +/- 步进，以及键盘试飞）
   - MAV：开放虚拟 PX4 UDP :14540，可一键运行示例脚本或连接你自己的 pymavlink 代码
   - SITL：开放 TCP :4560 锁步桥，支持一键检测并启动 WSL2 真实 PX4 固件
6. 顶栏右上角可一键切换 中文 / EN 或收起检查器全屏查看 3D 视口。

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
