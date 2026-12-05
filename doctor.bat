@echo off
if exist "%~dp0scripts\doctor.py" (
    python "%~dp0scripts\doctor.py" %*
) else (
    python "%~dp0doctor.py" %*
)
