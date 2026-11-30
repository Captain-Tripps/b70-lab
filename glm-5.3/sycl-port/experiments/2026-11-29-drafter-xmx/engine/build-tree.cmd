@echo off
rem build-tree.cmd : the live tree + dflash-xmx-patch.py, only glm_dflash.dp.cpp recompiled
set "ONLY=src/core/glm_dflash[.]dp[.]cpp$"
call D:\maya-sycl\experiments\claude-glm-l12-20261115\compile_each_l12.cmd D:\maya-sycl\experiments\claude-glm-dflash-xmx-20261129\tree 1
if errorlevel 1 exit /b 1
call D:\maya-sycl\tools\link_each.cmd D:\maya-sycl\experiments\claude-glm-dflash-xmx-20261129\tree generate
