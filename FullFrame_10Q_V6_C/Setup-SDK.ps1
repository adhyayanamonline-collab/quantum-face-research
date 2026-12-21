# Optional build dependency only. No admin install or changes to system PATH.
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$hash=@{
 'microsoft.windows.sdk.cpp'='21DFB5DB3397425EE428E0FD54CEDC51AF52DDD10C82433A7CDB483ECBB284AD'
 'microsoft.windows.sdk.cpp.x64'='CE31D6D47C1333C79501814538AD5F9DBDFB78AC0123FB0EC7978FCCBC6A7E82'
}
$version='10.0.26100.3916'
foreach($pkg in $hash.Keys){
    $dir="$env:TEMP\v5sdk\$pkg"
    $archive="$env:TEMP\$pkg.v5.zip"
    if(!(Test-Path -LiteralPath $archive) -or (Get-FileHash -LiteralPath $archive).Hash -ne $hash[$pkg]){
        $url="https://api.nuget.org/v3-flatcontainer/$pkg/$version/$pkg.$version.nupkg"
        curl.exe -fsSL --retry 2 $url -o $archive
        if($LASTEXITCODE -or (Get-FileHash -LiteralPath $archive).Hash -ne $hash[$pkg]){throw "Invalid Windows SDK package $pkg"}
    }
    if(!(Test-Path -LiteralPath $dir)){[IO.Compression.ZipFile]::ExtractToDirectory($archive,$dir)}
    Write-Host "SDK build files in $dir"
}
