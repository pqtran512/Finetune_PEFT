@echo off
title AJAC: Automatic Java Code Generator (Cached HF)
echo ==================================================
echo   Khoi chay AJAC: Automatic Java Code Generator
echo   Cache: D:/cache/huggingface (da co CodeLlama)
echo ==================================================

:: Kiem tra virtual environment 'env'
if not exist "env\Scripts\activate.bat" (
    echo [ERROR] Khong tim thay thu muc moi truong ao "env".
    echo Vui long dam bao thu muc "env" ton tai va da duoc thiet lap nhu trong README.md.
    pause
    exit /b 1
)

echo Kich hoat moi truong ao (env)...
call env\Scripts\activate.bat
setlocal EnableDelayedExpansion

:: Kiem tra Flask
python -c "import flask" 2>nul
if %errorlevel% neq 0 (
    echo [INFO] Thieu thu vien Flask. Dang cai dat Flask...
    pip install flask
)

:: PMD 7.28.0, Checkstyle 10.23.1, SpotBugs 4.9.8 — cùng bộ công cụ chương chất lượng mã
set "PMD_BAT=evaluate\tools\pmd\pmd-bin-7.28.0\bin\pmd.bat"
set "CHECKSTYLE_JAR=evaluate\tools\checkstyle\checkstyle-10.23.1-all.jar"
set "SPOTBUGS_JAR=evaluate\tools\spotbugs\spotbugs-4.9.8\lib\spotbugs.jar"
if not exist "%PMD_BAT%" goto download_quality_tools
if not exist "%CHECKSTYLE_JAR%" goto download_quality_tools
if not exist "%SPOTBUGS_JAR%" goto download_quality_tools
echo [INFO] Cong cu chat luong ma da san sang (PMD, Checkstyle, SpotBugs).
goto quality_tools_ready

:download_quality_tools
echo [INFO] Tai PMD, Checkstyle, SpotBugs de Pipeline Monitor kiem tra chat luong ma...
powershell -NoProfile -ExecutionPolicy Bypass -File "evaluate\tools\download_tools.ps1"
if errorlevel 1 (
    echo [WARN] Khong tai duoc cong cu chat luong. Buoc kiem tra se bao thieu binary.
)

:quality_tools_ready

:: Ban dist cu khong co bang chat luong. Build lai khi source moi hon dist.
set "NEED_FRONTEND_BUILD=0"
if not exist "frontend\dist\index.html" set "NEED_FRONTEND_BUILD=1"
if "%NEED_FRONTEND_BUILD%"=="0" (
    powershell -NoProfile -Command "$src=(Get-Item 'frontend\src\App.jsx','frontend\src\App.css' | Sort-Object LastWriteTime -Descending | Select-Object -First 1).LastWriteTime; $dist=(Get-Item 'frontend\dist\index.html').LastWriteTime; if ($src -gt $dist) { exit 2 } else { exit 0 }"
    if errorlevel 2 set "NEED_FRONTEND_BUILD=1"
)
if "%NEED_FRONTEND_BUILD%"=="1" (
    echo [INFO] Source frontend moi hon ban dist. Dang build lai SPA...
    pushd frontend
    call npm run build
    set "BUILD_ERR=!errorlevel!"
    popd
    if not "!BUILD_ERR!"=="0" (
        echo [WARN] Build frontend that bai. Trang co the van la ban cu.
    )
)

if not exist "frontend\dist\index.html" (
    echo [WARN] Chua build frontend\dist — dung UI Flask cu.
    echo        Chay build_frontend.bat de dung console React moi.
) else (
    echo [INFO] Phuc vu SPA React tu frontend\dist
)

:: Mo trinh duyet sau 2 giay de dam bao Web Server da san sang lang nghe
echo Dang khoi dong Web Server tren http://127.0.0.1:5000...
echo Trinh duyet se tu dong mo trong 2 giay...
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:5000"

:: Hugging Face / Torch cache — dung ban CodeLlama da co san
set HF_HOME=D:/cache/huggingface
set HUGGINGFACE_HUB_CACHE=D:\cache\huggingface
set TRANSFORMERS_CACHE=D:/cache/huggingface
set HF_HUB_CACHE=D:/cache/huggingface/hub
set TORCH_HOME=D:/cache/torch
set TEMP=D:\Temp
set TMP=D:\Temp

:: Chay Flask backend
python prototype/app.py

pause
