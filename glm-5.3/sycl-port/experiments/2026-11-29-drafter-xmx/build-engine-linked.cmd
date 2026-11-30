@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "ONEAPI=C:\Program Files (x86)\Intel\oneAPI"
for %%C in (tbb umf dnnl mkl dpl compiler) do (
  if exist "%ONEAPI%\%%C\latest\env\vars.bat" call "%ONEAPI%\%%C\latest\env\vars.bat" >nul 2>&1
)
set "LIVE=D:\maya-sycl\experiments\codex-glm-arc-audit-20261128\packed-recenter"
icpx -fsycl -std=c++20 -c -fp-model=precise -fsycl-default-sub-group-size=32 -DREAL_MV -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS -I%LIVE%\include -I..\claude-glm-k3-20261128\tree\include drafter-mvc-bench.cpp -o drafter-mvc-bench-real.obj || exit /b 1
icpx -fsycl -fsycl-device-code-split=per_kernel -Xsycl-target-backend=spir64 "-cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required" drafter-mvc-bench-real.obj %LIVE%\link\maya_all.lib -qmkl=parallel -qmkl-sycl-impl=blas D:\maya-sycl\ggml-build\src\ggml-cpu.lib D:\maya-sycl\ggml-build\src\ggml-base.lib -ldxgi -ladvapi32 -o drafter-mvc-bench-real.exe
