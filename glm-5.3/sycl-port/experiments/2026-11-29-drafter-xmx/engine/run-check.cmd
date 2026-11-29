@echo off
rem run-check.cmd [iters] : on the drafter's card (level_zero:3) with the live runtime DLLs
set "PATH=D:\maya-sycl\rt-live;C:\Windows\System32;C:\Windows;C:\Program Files (x86)\Intel\oneAPI\mkl\2026.0\bin;C:\Program Files (x86)\Intel\oneAPI\compiler\2026.0\bin"
set "ONEAPI_DEVICE_SELECTOR=level_zero:3"
cd /d D:\maya-sycl\experiments\claude-glm-dflash-xmx-20261129
xmx-eng-check.exe %1
echo exit=%ERRORLEVEL%
