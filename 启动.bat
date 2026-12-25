@echo off
chcp 65001 >nul
title AI Monster Lab
cd /d "%~dp0"
set PYTHONUTF8=1
if exist .venv\.installed goto run
echo First start: installing (about 4 GB, once only)...
if not exist .venv\Scripts\python.exe py -3.13 -m venv .venv
if errorlevel 1 goto nopython
.venv\Scripts\python -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto fail
echo ok> .venv\.installed
:run
.venv\Scripts\python -m lab
if errorlevel 1 goto fail
exit /b 0
:nopython
echo Python 3.13 (64-bit) is needed: https://www.python.org/downloads/
:fail
echo.
echo Something went wrong. Please send the text above to your helper.
pause
