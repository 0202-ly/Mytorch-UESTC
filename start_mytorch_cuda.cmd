
@echo off

REM 1. 加载 CUDA 12.6 兼容的 MSVC 14.39
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

if not exist "%VCVARS%" (
    echo ERROR: Cannot find vcvars64.bat
    exit /b 1
)

call "%VCVARS%" -vcvars_ver=14.39
if errorlevel 1 exit /b 1

REM 2. 激活 DonkeyCar / MyTorch 环境
call "E:\anaconda\Scripts\activate.bat" donkey-env
if errorlevel 1 exit /b 1

REM 3. 切换到项目目录
cd /d "D:\zs\testmytorch"

REM 4. 检查编译器
echo.
echo ===== MyTorch CUDA Environment =====
where cl
echo.
echo Environment ready!
