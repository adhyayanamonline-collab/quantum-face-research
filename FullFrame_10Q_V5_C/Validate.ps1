#requires -Version 7
param([string]$Source = "$PSScriptRoot\..\FullFrame_10Q_V5")
$ErrorActionPreference='Stop'
$dir="$PSScriptRoot\validation"
$summary=foreach($city in 'New_Delhi','Bangalore','Sydney'){
    $dest="$dir\$city.json"
    $temp="$dir\$city.$([guid]::NewGuid()).json"
    $log=& "$PSScriptRoot\V5.exe" --headless --npy "$Source\$city.npy" --json $temp
    $log | Write-Host
    if($LASTEXITCODE -ne 0){throw "Inference failed on $city"}
    $expected=Get-Content -LiteralPath "$Source\results\${city}_gate.json" -Raw | ConvertFrom-Json -NoEnumerate
    $actual=Get-Content -LiteralPath $temp -Raw | ConvertFrom-Json -NoEnumerate
    if($actual.Count -ne 120 -or $expected.Count -ne 120){throw "Invalid frame count"}
    $total=$pass=$boxdiff=$labeldiff=$gatediff=0
    $maxerr=0.0
    for($i=0;$i -lt 120;$i++){
        if($actual[$i].Count -ne $expected[$i].Count){throw "Proposal count mismatch in $city frame $i"}
        for($j=0;$j -lt $actual[$i].Count;$j++){
            $a=$actual[$i][$j]
            $e=$expected[$i][$j]
            $total++
            if($a.accepted){$pass++}
            if(($a.box -join ',') -ne ($e.box -join ',')){$boxdiff++}
            if($a.label -ne $e.label){$labeldiff++}
            if($a.accepted -ne $e.accepted){$gatediff++}
            foreach($k in 0..2){$maxerr=[Math]::Max($maxerr,[Math]::Abs($a.scores[$k]-$e.scores[$k]))}
        }
    }
    Move-Item -LiteralPath $temp -Destination $dest -Force
    [pscustomobject]@{city=$city;frames=120;proposals=$total;passed=$pass;boxMismatch=$boxdiff;labelMismatch=$labeldiff;acceptMismatch=$gatediff;maxScoreError=$maxerr}
}
$summary | Format-Table -AutoSize
$summary | ConvertTo-Json | Set-Content "$dir\parity.json"
foreach($row in $summary){
    if($row.boxMismatch -or $row.labelMismatch -or $row.acceptMismatch -or $row.maxScoreError -gt 0.0001){throw "Parity check failed for $($row.city)"}
}
