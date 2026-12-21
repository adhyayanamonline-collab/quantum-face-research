# Only for the two known V5 zip archives. Never unpickle model code.
param([string]$Source = "$PSScriptRoot\..\FullFrame_10Q_V5")
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$hash = @{
    cnn='f1e2397f87f2118ab40ac32108313d02e9bf4296981847f220934a931d36ab86'
    gate5='8a7cbddd80004bd14522e162e12d9ced150861bcf2fd20168950bf5b0643161f'
}
$packed = [IO.MemoryStream]::new()
foreach ($name in 'cnn','gate5') {
    $path = (Resolve-Path -LiteralPath "$Source\$name.pt").Path
    if ((Get-FileHash -LiteralPath $path).Hash -ne $hash[$name]) { throw "Unexpected $name checkpoint" }
    $zip = [IO.Compression.ZipFile]::OpenRead($path)
    try {
        # CNN blocks: conv, gamma, beta, mean, variance, skip batch counter.
        # 72/73 are the center head. No decoder. Gate: LayerNorm, FCs, Rot, readout.
        $ids = if ($name -eq 'cnn') { 0..73 | Where-Object { $_ % 6 -ne 5 } } else { 0..8 }
        foreach ($id in $ids) {
            $stream = $zip.GetEntry("$name/data/$id").Open()
            try { $stream.CopyTo($packed) } finally { $stream.Dispose() }
        }
    } finally { $zip.Dispose() }
}
$dest = "$PSScriptRoot\models\v5.f32"
[IO.File]::WriteAllBytes($dest,$packed.ToArray())
$packed.Dispose()
Get-FileHash $dest | Format-List
