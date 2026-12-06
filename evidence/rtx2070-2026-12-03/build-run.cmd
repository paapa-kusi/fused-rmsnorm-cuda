@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
set "PATH=%CD%\toolkit\bin;%PATH%"
"%CD%\toolkit\bin\nvcc.exe" -std=c++17 -O3 -arch=sm_75 rmsnorm.cu -o rmsnorm.exe || exit /b 1
rmsnorm.exe > parity-stdout.txt 2> parity-stderr.txt || exit /b 1
for %%i in (1 2 3) do (
  rmsnorm.exe --bench > timings-%%i.csv 2> metadata-%%i.txt || exit /b 1
)