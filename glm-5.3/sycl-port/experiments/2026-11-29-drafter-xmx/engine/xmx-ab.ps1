# Served A/B of the drafter's Q8_0 products on XMX: one exe (the live tree + dflash-xmx-patch.py), the switch
# STRATA_GLM_DFLASH_XMX off (O) and on (X). Same server and live config as llama-swap's GLM (exe and engine log
# replaced, arm env added), real EIC copy-edit replays. Restores GLM in llama-swap at the end.
param([string]$Order = 'O,X,X,O', [string]$Names = 'edit_04,edit_13,edit_16,edit_21')
$ErrorActionPreference = 'Stop'
$dir = 'D:\maya-sycl\experiments\claude-glm-dflash-xmx-20261129'
$k3 = 'D:\maya-sycl\experiments\claude-glm-k3-20261128'
$py = 'D:\AI\Training\zeus-lora\.venv\Scripts\python.exe'
$proxy = 'http://100.89.126.50:8080'
$model = 'glm-5.3-flash-maya-sycl'
$h = @{ Authorization = 'Bearer llama-swap' }
$liveCfg = 'D:\maya-sycl\configs\glm-maya-sycl-128k.json'
$exe = "$dir\tree\link\generate.exe"
$armEnv = @{
    O = @{ NO_TL = '1'; STRATA_GLM_DFLASH_XMX = '0' }
    X = @{ NO_TL = '1'; STRATA_GLM_DFLASH_XMX = '1' }
}
$res = "$dir\xmx-results.jsonl"
"exe $exe md5 $((Get-FileHash $exe -Algorithm MD5).Hash.Substring(0,8))"

function Wait-NoGpu([int]$sec) {
    $deadline = (Get-Date).AddSeconds($sec)
    while (Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(generate|llama-server|maya-ds4|strata)\.exe$' -or ($_.Name -eq 'python.exe' -and $_.CommandLine -match 'server\.py') }) {
        if ((Get-Date) -gt $deadline) { throw 'GPU processes did not exit' }
        Start-Sleep 2
    }
}

$state = @((Invoke-RestMethod "$proxy/running" -Headers $h -TimeoutSec 5).running | ForEach-Object { "$($_.model)/$($_.state)" })
if (($state -join ',') -ne "$model/ready") { throw "Expected only the ready GLM entry, found: $($state -join ',')" }
try { Invoke-RestMethod -Method Post "$proxy/api/models/unload/$model" -Headers $h -TimeoutSec 60 | Out-Null } catch { "unload reply: $($_.Exception.Message)" }
"Unloaded GLM $(Get-Date -Format HH:mm:ss)"
try {
    Wait-NoGpu 150
    Start-Sleep 5
    $i = 0
    foreach ($arm in ($Order -split ',')) {
        $i++
        $c = Get-Content $liveCfg -Raw | ConvertFrom-Json
        $c.exe = $exe
        $c.log = "$dir\engine-$i-$arm.log"
        $e = $armEnv[$arm]
        if (-not $e.ContainsKey('NO_TL')) { $c.env | Add-Member -NotePropertyName STRATA_GLM_DFLASH_TL -NotePropertyValue "$dir\tl-$i-$arm.txt" -Force }
        foreach ($kv in $e.GetEnumerator()) { if ($kv.Key -ne 'NO_TL') { $c.env | Add-Member -NotePropertyName $kv.Key -NotePropertyValue $kv.Value -Force } }
        $cfg = "$dir\cfg-$i-$arm.json"
        $c | ConvertTo-Json -Depth 20 | Set-Content $cfg -Encoding utf8
        $log = "$dir\server-$i-$arm.log"
        $argv = @('D:\maya-sycl\tools\glm_start_guard.py', 'D:\maya-sycl\maya\serve\server.py', '--engine', 'strata',
                  '--config', $cfg, '--host', '127.0.0.1', '--port', '9163')
        $env:PYTHONUTF8 = '1'
        $p = Start-Process -FilePath $py -ArgumentList $argv -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
        $deadline = (Get-Date).AddSeconds(600); $up = $false
        while ((Get-Date) -lt $deadline -and -not $p.HasExited) {
            try { Invoke-RestMethod http://127.0.0.1:9163/health -TimeoutSec 5 | Out-Null; $up = $true; break } catch { Start-Sleep 3 }
        }
        if (-not $up) { "pass $i $arm : server did not come up"; taskkill /T /F /PID $p.Id | Out-Null; Wait-NoGpu 120; continue }
        "pass $i $arm up $(Get-Date -Format HH:mm:ss)"
        & $py "$k3\eic-replay.py" "$k3\eic-replay.jsonl" 'http://127.0.0.1:9163/v1' "$i-$arm" $res $Names 2>&1
        taskkill /T /F /PID $p.Id | Out-Null
        Wait-NoGpu 120
        Start-Sleep 5
        "pass $i $arm done $(Get-Date -Format HH:mm:ss)"
    }
} finally {
    Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'server\.py.*9163' } | ForEach-Object { taskkill /T /F /PID $_.ProcessId | Out-Null }
    try { Wait-NoGpu 120 } catch { "warning: $_" }
    $body = @{ model = $model; messages = @(@{ role = 'user'; content = 'Reply with the word ready.' }); temperature = 0; max_tokens = 8;
               reasoning_effort = 'none'; chat_template_kwargs = @{ enable_thinking = $false } } | ConvertTo-Json -Depth 5
    $reply = Invoke-RestMethod -Method Post "$proxy/v1/chat/completions" -Headers $h -ContentType 'application/json' -Body $body -TimeoutSec 300
    $after = @((Invoke-RestMethod "$proxy/running" -Headers $h -TimeoutSec 5).running | ForEach-Object { "$($_.model)/$($_.state)" })
    "Restore reply: $($reply.choices[0].message.content.Trim()) | running: $($after -join ',')"
    "Restored $(Get-Date -Format HH:mm:ss)"
}
