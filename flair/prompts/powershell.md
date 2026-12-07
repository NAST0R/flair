
## PowerShell
To run PowerShell — cmdlets, object pipelines, here-strings, `Add-Type`, several statements — use `run_powershell` and pass it the script as it is: flair runs it from a temporary file and deletes it by itself. Do not send it through `run_command` as `powershell -Command "..."`: the native shell parses that line first and mangles quotes, pipes and `$`.
