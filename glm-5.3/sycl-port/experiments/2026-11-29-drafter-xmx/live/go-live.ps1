# Take the drafter XMX kernel live: new runtime dir with the exact A/B exe, config backup, two config changes,
# reload GLM in llama-swap, replay the six EIC copy-edit requests through llama-swap, check the engine.
# Rollback: copy the .bak-pre-dflash-xmx-20261129 json over the config and unload GLM.
$ErrorActionPreference = 'Stop'
$dir = 'D:\maya-sycl\experiments\claude-glm-live-xmx-20261129'
$src = 'D:\maya-sycl\experiments\claude-glm-dflash-xmx-20261129\tree\link\generate.exe'
$rt = 'D:\maya-sycl\rt-glm-dflash-xmx-20261129'
$cfgPath = 'D:\maya-sycl\configs\glm-maya-sycl-128k.json'
$bak = "$cfgPath.bak-pre-dflash-xmx-20261129"
$py = 'D:\AI\Training\zeus-lora\.venv\Scripts\python.exe'
$proxy = 'http://100.89.126.50:8080'
$model = 'glm-5.3-flash-maya-sycl'
$h = @{ Authorization = 'Bearer llama-swap' }
$md5 = { param($p) (Get-FileHash $p -Algorithm MD5).Hash.Substring(0, 8) }

if ((& $md5 $src) -ne 'A714CCA9') { throw "source exe is not the A/B binary: $(& $md5 $src)" }
New-Item -ItemType Directory -Force $rt | Out-Null
Copy-Item $src "$rt\generate.exe" -Force
"rt exe md5 $(& $md5 "$rt\generate.exe")"
if (Test-Path $bak) {
    # a first attempt stopped after the backup; reuse it only if it is the current config byte for byte
    if ((Get-FileHash $bak).Hash -ne (Get-FileHash $cfgPath).Hash) { throw "backup exists and differs: $bak" }
    "backup exists and matches the config"
} else { Copy-Item $cfgPath $bak }
$raw = [IO.File]::ReadAllText($cfgPath)
# the config's JSON writes each backslash twice; build both paths in that form
$bs = [string][char]92
$old = ('D:' + $bs + 'maya-sycl' + $bs + 'rt-glm-dflash-q6recenter-20261128' + $bs + 'generate.exe').Replace($bs, $bs + $bs)
$new = ($rt + $bs + 'generate.exe').Replace($bs, $bs + $bs)
"match [$old] -> [$new]"
if (-not $raw.Contains("`"exe`": `"$old`"")) { throw 'config exe is not the expected q6recenter exe' }
$raw = $raw.Replace("`"exe`": `"$old`"", "`"exe`": `"$new`"")
$anchor = '"STRATA_GLM_DFLASH_PROF": "1"'
if (-not $raw.Contains($anchor)) { throw 'config env anchor missing' }
$nl = if ($raw.Contains("`r`n")) { "`r`n" } else { "`n" }
$raw = $raw.Replace($anchor, "$anchor,$nl    `"STRATA_GLM_DFLASH_XMX`": `"1`"")
[IO.File]::WriteAllText($cfgPath, $raw, (New-Object Text.UTF8Encoding $false))
$c = Get-Content $cfgPath -Raw | ConvertFrom-Json
"config exe $($c.exe) | XMX $($c.env.STRATA_GLM_DFLASH_XMX) | PROF $($c.env.STRATA_GLM_DFLASH_PROF)"
"config changed $(Get-Date -Format HH:mm:ss)"

try { Invoke-RestMethod -Method Post "$proxy/api/models/unload/$model" -Headers $h -TimeoutSec 60 | Out-Null } catch { "unload reply: $($_.Exception.Message)" }
"Unloaded $(Get-Date -Format HH:mm:ss)"
$deadline = (Get-Date).AddSeconds(150)
while (Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'generate.exe' }) {
    if ((Get-Date) -gt $deadline) { throw 'old engine did not exit' }
    Start-Sleep 2
}
$req = 'D:\maya-sycl\experiments\claude-glm-k3-20261128\eic-replay.jsonl'
& $py "$dir\eic-replay-text.py" $req "$proxy/v1" 'live-xmx' "$dir\live-results.jsonl" "$dir\eic-texts-live.jsonl" 2>&1
$g = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'generate.exe' }
foreach ($x in $g) { "engine: $($x.ExecutablePath) md5 $(& $md5 $x.ExecutablePath)" }
Select-String -Path 'D:\maya-sycl\configs\glm-maya-sycl-128k-engine.log' -Pattern 'XMX \(' | Select-Object -Last 2 | ForEach-Object { "engine log: $($_.Line.Trim())" }
$after = @((Invoke-RestMethod "$proxy/running" -Headers $h -TimeoutSec 5).running | ForEach-Object { "$($_.model)/$($_.state)" })
"running: $($after -join ',')  $(Get-Date -Format HH:mm:ss)"
