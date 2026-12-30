@echo off
cd /d "%~dp0"
if not exist data mkdir data
if not exist data\clinical.xlsx (
 echo Place the workbook at data\clinical.xlsx then run again.
 goto fail
)
if not exist .venv\Scripts\python.exe (
 py -3.11 -m venv .venv || python -m venv .venv || goto fail
)
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
.venv\Scripts\python.exe analysis.py || goto fail
pause
exit /b 0
:fail
pause
exit /b 1
