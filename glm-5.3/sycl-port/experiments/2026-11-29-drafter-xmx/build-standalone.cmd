@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "ONEAPI=C:\Program Files (x86)\Intel\oneAPI"
for %%C in (tbb umf compiler) do (
  if exist "%ONEAPI%\%%C\latest\env\vars.bat" call "%ONEAPI%\%%C\latest\env\vars.bat" >nul 2>&1
)
icpx -fsycl -fsycl-device-code-split=per_kernel -O3 -std=c++20 -DNOMINMAX -I..\claude-glm-k3-20261128\tree\include drafter-mvc-bench.cpp -o drafter-mvc-bench.exe
