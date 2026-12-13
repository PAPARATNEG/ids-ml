param(
    [string]$CicFlowMeterDir = (Join-Path $env:LOCALAPPDATA 'IDS_PCAP_20261203_021548/CICFlowMeter-91140973f64c3b4e94f5e5ce578284086570226b/build/install/CICFlowMeter'),
    [string]$ControlCapture
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $PSScriptRoot 'cicflowmeter'
$data = Join-Path $project 'docker-data'
$captures = Join-Path $data 'captures'
if (-not $ControlCapture) {
    $previousControl = Join-Path $project 'runs/ids_iot_protocols/mqtt_slow.pcap'
    if (Test-Path -LiteralPath $previousControl -PathType Leaf) { $ControlCapture = $previousControl }
}

function Copy-VerifiedFile($Source, $Destination) {
    if (Test-Path -LiteralPath $Destination) {
        if ((Get-FileHash -LiteralPath $Source).Hash -ne (Get-FileHash -LiteralPath $Destination).Hash) {
            throw "Файл $Destination уже существует и отличается от $Source."
        }
        return
    }
    Copy-Item -LiteralPath $Source -Destination $Destination
}

$jarFolder = Join-Path $CicFlowMeterDir 'lib'
$native = Join-Path $jarFolder 'native'
$license = Join-Path $CicFlowMeterDir 'LICENSE.txt'
$sharedLibraries = @('libjnetpcap.so', 'libjnetpcap-pcap100.so')

# Проверяем входы до копирования файлов сборки.
$required = @($license, (Join-Path $jarFolder 'CICFlowMeter-4.0.jar'))
if ($ControlCapture) { $required += $ControlCapture }
$required += $sharedLibraries | ForEach-Object { Join-Path $native $_ }
foreach ($file in $required) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Не найден файл $file. Для другой установки укажите -CicFlowMeterDir."
    }
}

$libTarget = Join-Path $runtime 'lib'
$nativeTarget = Join-Path $libTarget 'native'
New-Item -ItemType Directory -Force -Path $nativeTarget, $captures, (Join-Path $data 'runs') | Out-Null
foreach ($jar in (Get-ChildItem -LiteralPath $jarFolder -Filter '*.jar' -File)) {
    Copy-VerifiedFile $jar.FullName (Join-Path $libTarget $jar.Name)
}
foreach ($name in $sharedLibraries) {
    Copy-VerifiedFile (Join-Path $native $name) (Join-Path $nativeTarget $name)
}
Copy-VerifiedFile $license (Join-Path $runtime 'LICENSE.txt')
Write-Host "CICFlowMeter подготовлен в $runtime"
if ($ControlCapture) {
    Copy-VerifiedFile $ControlCapture (Join-Path $captures 'mqtt_slow.pcap')
    Write-Host "Контрольный PCAP находится в $captures"
}
