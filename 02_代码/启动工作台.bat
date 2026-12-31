@echo off
chcp 65001 >nul
title PolarStereo-Micro Studio
cd /d "%~dp0"
if exist "D:\ANCONDA\python.exe" (
    "D:\ANCONDA\python.exe" "src\desktop_app.py"
) else (
    python "src\desktop_app.py"
)
pause
