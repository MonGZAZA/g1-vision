# Launch Unitree G1 Vision over LAN (Front Camera + Livox MID-360 LiDAR UDP 56301)
param(
    [string]$CameraUrl = "unitree:http://192.168.123.100:8000/capture",
    [string]$CameraMount = "level",
    [string]$LidarMount = "default",
    [string]$JointsUrl = "http://127.0.0.1:8100/api/status",
    [int]$LidarPort = 56301,
    [int]$Port = 8107,
    [switch]$NoLidar,
    [switch]$LidarOnly
)

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

Write-Host "=== Unitree G1 Vision LAN + LiDAR Launcher ===" -ForegroundColor Cyan

# 1. Check Ethernet adapter & static IP 192.168.123.222/24
$eth = Get-NetAdapter -Name "Ethernet" -ErrorAction SilentlyContinue
if ($eth) {
    Write-Host "[net] Ethernet status: $($eth.Status)" -ForegroundColor Yellow
}
$ip = Get-NetIPAddress -InterfaceAlias "Ethernet" -AddressFamily IPv4 -ErrorAction SilentlyContinue
if (-not $ip -or $ip.IPAddress -ne "192.168.123.222") {
    Write-Host "[net] Configure the robot-facing adapter to 192.168.123.222/24 before hardware testing. Network settings are unchanged." -ForegroundColor Yellow
} else {
    Write-Host "[net] Ethernet IPv4: $($ip.IPAddress)/$($ip.PrefixLength) ($($ip.AddressState))" -ForegroundColor Green
}

# 2. Check G1 camera host reachability
$pingOk = Test-Connection -ComputerName "192.168.123.100" -Count 1 -Quiet -ErrorAction SilentlyContinue
if ($pingOk) {
    Write-Host "[net] G1 reachable at 192.168.123.100" -ForegroundColor Green
} else {
    Write-Host "[net] G1 (192.168.123.100) not reachable yet - service will auto-connect as soon as LAN cable is plugged in." -ForegroundColor Yellow
}

# 3. Check Windows Firewall rule for Livox MID-360 LiDAR UDP port
if (-not $NoLidar) {
    $ruleName = "G1 Vision Livox LiDAR UDP $LidarPort"
    $fw = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
    if (-not $fw) {
        try {
            Write-Host "[lidar] No named firewall rule found. Have the operator permit inbound UDP $LidarPort on the robot-facing interface if required." -ForegroundColor Yellow
        } catch {
            Write-Host "[lidar] Tip: If LiDAR packets on UDP $LidarPort are blocked, run PowerShell as Admin once to allow UDP $LidarPort." -ForegroundColor Yellow
        }
    } else {
        Write-Host "[lidar] Firewall rule active for UDP $LidarPort" -ForegroundColor Green
    }
}

$visionPython = "python"
$poseBackend = "mediapipe"
if (Test-Path -LiteralPath ".venv-rfdetr\Scripts\python.exe") {
    $visionPython = ".venv-rfdetr\Scripts\python.exe"
    $poseBackend = "rfdetr"
} elseif (Test-Path -LiteralPath ".venv\Scripts\python.exe") {
    $visionPython = ".venv\Scripts\python.exe"
}
$argsList = @(
    "-m", "vision.service",
    "--camera", $CameraUrl,
    "--camera-mount", $CameraMount,
    "--pose-backend", $poseBackend,
    "--hfov", "69",
    "--max-fps", "30",
    "--port", "$Port",
    "--joints-url", $JointsUrl
)
if ($LidarOnly) {
    if ($NoLidar) { throw "LidarOnly and NoLidar cannot be combined" }
    $argsList = @("-m", "vision.service", "--port", "$Port", "--joints-url", $JointsUrl)
}
if (-not $NoLidar) {
    $argsList += @("--lidar-port", "$LidarPort", "--lidar-mount", $LidarMount)
    Write-Host "[lidar] Expects raw Livox SDK2 UDP packets relayed from PC2 to this laptop:$LidarPort. This launcher does not reconfigure the sensor or start the PC2 relay." -ForegroundColor Yellow
}

Write-Host "[vision] Starting on http://127.0.0.1:$Port/ ..." -ForegroundColor Cyan
& $visionPython @argsList
exit $LASTEXITCODE
