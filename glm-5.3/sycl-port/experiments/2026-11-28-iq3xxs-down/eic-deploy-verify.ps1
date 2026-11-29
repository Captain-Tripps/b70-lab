# After the config's exe changed: reload GLM in llama-swap, confirm the engine runs the new exe, then replay real
# copy-edit requests THROUGH llama-swap (:8080) and compare with the A/B's outputs and speed.
$ErrorActionPreference = 'Stop'
$dir = 'D:\maya-sycl\experiments\claude-glm-k3-20261128'
$py = 'D:\AI\Training\zeus-lora\.venv\Scripts\python.exe'
$proxy = 'http://<swap>'
$model = 'glm-5.3-flash-maya-sycl'
$h = @{ Authorization = 'Bearer llama-swap' }
Invoke-RestMethod -Method Post "$proxy/api/models/unload/$model" -Headers $h -TimeoutSec 60 | Out-Null
"Unloaded $(Get-Date -Format HH:mm:ss)"
$deadline = (Get-Date).AddSeconds(150)
while (Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'generate.exe' }) {
    if ((Get-Date) -gt $deadline) { throw 'old engine did not exit' }
    Start-Sleep 2
}
# the replay's warm-up request makes llama-swap load the entry again
& $py "$dir\eic-replay.py" "$dir\eic-replay.jsonl" "$proxy/v1" 'D-live' "$dir\eic-deploy-results.jsonl" 'edit_04,edit_21' 2>&1
$g = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'generate.exe' }
foreach ($x in $g) { "engine: $($x.ExecutablePath) md5 $((Get-FileHash $x.ExecutablePath -Algorithm MD5).Hash.Substring(0,8))" }
$after = @((Invoke-RestMethod "$proxy/running" -Headers $h -TimeoutSec 5).running | ForEach-Object { "$($_.model)/$($_.state)" })
"running: $($after -join ',')  $(Get-Date -Format HH:mm:ss)"
