@echo off
rem ---------------------------------------------------------------------------
rem run_demos.bat -- quick check of a new installation.
rem   demo01: the fuzzy cut square (Tables 1 and 2), then the crisp one (Table 5)
rem   demo02: the MRI slice, step by step, without figure windows
rem Compare the printed values with the paper's values printed next to them.
rem
rem Activate the venv first, or set PY to a Python executable.
rem ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if "%PY%"=="" set "PY=python"

echo ===== demo01.py (fuzzy cut square, about a minute with Rosin's fit)
"%PY%" demo01.py || goto :failed
echo.
echo ===== demo01.py hexagon_bw.png --no-rosin (crisp cut square, Table 5)
"%PY%" demo01.py hexagon_bw.png --no-rosin || goto :failed
echo.
echo ===== demo02.py (MRI slice, figures in out\demo02\mri_scan)
set DEMO_SHOW=0
"%PY%" demo02.py || goto :failed
echo.
echo ===== all demos finished
endlocal
goto :eof

:failed
echo ===== FAILED, see the messages above
endlocal
exit /b 1
