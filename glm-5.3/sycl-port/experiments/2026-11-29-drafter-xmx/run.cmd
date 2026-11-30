@echo off
set "PATH=D:\maya-sycl\rt-live;C:\Windows\System32;C:\Windows;C:\Program Files (x86)\Intel\oneAPI\mkl\2026.0\bin;C:\Program Files (x86)\Intel\oneAPI\compiler\2026.0\bin"
set "ONEAPI_DEVICE_SELECTOR=level_zero:3"
if "%1"=="ls" ( sycl-ls & exit /b )
"%~dp0drafter-mvc-bench.exe" %1
echo exit=%ERRORLEVEL%
