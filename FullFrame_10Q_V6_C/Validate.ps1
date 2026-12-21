#requires -Version 7
param([string]$Source="$PSScriptRoot\..\FullFrame_10Q_V5",
      [string]$WiderRaw="D:\Quantum\Quantum_Face_Detector\detector_scratch\data\wider_raw",
      [switch]$SkipWider)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    if((Get-FileHash models\v5.f32).Hash -ne '72135F84835203A5B3526BDCF7A0B1288C9EC4D4D213F665C05A2AB1E2EAF2F3'){
        throw 'Unexpected base model'
    }
    [IO.Directory]::CreateDirectory("$PSScriptRoot\work") | Out-Null
    $rows=foreach($city in 'New_Delhi','Bangalore','Sydney'){
        $original=Get-Content -LiteralPath "$Source\results\$($city)_gate.json" -Raw | ConvertFrom-Json -NoEnumerate
        foreach($variant in 'V5','V6'){
            $output="work\$city-$variant-$([guid]::NewGuid()).json"
            $options=@('--headless','--npy',"$Source\$city.npy",'--json',$output)
            if($variant -eq 'V5'){$options+=@('--base-head','--single','--detector','0.65')}
            $log=& .\V6.exe @options
            if($LASTEXITCODE){throw "Inference failed on $city"}
            $log | Write-Host
            $actual=Get-Content -LiteralPath $output -Raw | ConvertFrom-Json -NoEnumerate
            if($actual.Count -ne 120 -or $original.Count -ne 120){throw "Unexpected frame count"}
            $boxes=$faces=$active=0
            $err=0.0
            for($i=0;$i -lt 120;$i++){
                $frame=$actual[$i]
                if($variant -eq 'V5' -and $frame.Count -ne $original[$i].Count){throw 'V5 box count mismatch'}
                $on=0
                if($frame.Count -gt 64){throw 'Exceeded detection limit'}
                for($j=0;$j -lt $frame.Count;$j++){
                    $a=$frame[$j]
                    if($a.accepted -ne ($a.label -eq 'full' -and $a.scores[2] -ge [single]0.90)){throw 'Gate mismatch'}
                    if([math]::Abs($a.scores[0]+$a.scores[1]+$a.scores[2]-1) -gt 0.00001){throw 'Invalid score'}
                    if($variant -eq 'V5'){
                        $e=$original[$i][$j]
                        if(($a.box -join ',') -ne ($e.box -join ',') -or $a.label -ne $e.label -or $a.accepted -ne $e.accepted){throw "V5 mismatch $city frame $i"}
                        foreach($k in 0..2){$err=[Math]::Max($err,[Math]::Abs($a.scores[$k]-$e.scores[$k]))}
                    }elseif($a.scale -notin 160,256,448){throw 'Unexpected scale'}
                    $boxes++
                    if($a.accepted){$faces++;$on=1}
                }
                $active+=$on
            }
            if($err -gt .0001){throw 'V5 score mismatch'}
            Move-Item -LiteralPath $output -Destination "validation\$city-$variant.json" -Force
            [pscustomobject]@{city=$city;mode=$variant;frames=120;boxes=$boxes;accepted=$faces;framesWithPass=$active;baselineScoreError=if($variant -eq 'V5'){$err}else{$null}}
        }
    }
    $rows | Export-Csv validation\streets.csv
    $rows | Format-Table
    if(!$SkipWider){
        $results=.\CheckV6.exe $WiderRaw 10 24
        if($LASTEXITCODE){throw 'WIDER check failed'}
        $results | Select-Object -Skip 2 | Set-Content validation\wider.csv
        $results | Write-Host
    }
} finally {Pop-Location}
