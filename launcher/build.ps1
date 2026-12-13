$ErrorActionPreference = 'Stop'
$idsCompiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path -LiteralPath $idsCompiler -PathType Leaf)) {
    $idsCompiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework\v4.0.30319\csc.exe'
}
$idsRoot = Split-Path -Parent $PSScriptRoot
$idsExe = Join-Path $idsRoot 'IDS.exe'
$idsTemp = Join-Path $PSScriptRoot ("IDS.build_{0}.exe" -f [Guid]::NewGuid().ToString('N'))
try {
    & $idsCompiler /nologo /target:winexe /codepage:65001 /optimize+ /reference:System.Windows.Forms.dll /reference:System.Drawing.dll /reference:System.Web.Extensions.dll "/out:$idsTemp" (Join-Path $PSScriptRoot 'IdsLauncher.cs')
    if ($LASTEXITCODE -ne 0) { throw "Сборка IDS.exe завершилась с кодом $LASTEXITCODE" }
    Move-Item -LiteralPath $idsTemp -Destination $idsExe -Force
    Get-Item -LiteralPath $idsExe
} finally {
    if (Test-Path -LiteralPath $idsTemp -PathType Leaf) { Remove-Item -LiteralPath $idsTemp }
}
