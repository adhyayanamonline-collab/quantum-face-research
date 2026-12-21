# Only unpacks existing local files. Training and scoring run in C.
param([string]$V4="$PSScriptRoot\..\FullFrame_10Q_V4",
      [string]$V5="$PSScriptRoot\..\FullFrame_10Q_V5")
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$work="$PSScriptRoot\work"
[IO.Directory]::CreateDirectory($work) | Out-Null
foreach($item in @(
    @("$V4\wider.npz","wider","images","centers"),
    @("$V4\celeba.npz","celeba","images","centers"),
    @("$V5\train.npz","train","images","labels"),
    @("$V5\val.npz","val","images","labels"),
    @("$V5\bg_val.npz","bg","images")
)){
    $archive=[IO.Compression.ZipFile]::OpenRead($item[0])
    try{
        foreach($name in $item[2..($item.Length-1)]){
            $out="$work\$($item[1])_$name.npy"
            [IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry("$name.npy"),$out,$true)
        }
    } finally {$archive.Dispose()}
}
Copy-Item -LiteralPath "$V5\background.npy" -Destination "$work\background.npy" -Force
Write-Host "Ready for TrainV6.exe"
