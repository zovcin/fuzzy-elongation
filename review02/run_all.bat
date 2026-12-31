@echo off
rem ---------------------------------------------------------------------------
rem run_all.bat -- Windows version of run_all.sh.
rem Runs every review02 script in order. Logs go to out\log_<script>.txt.
rem The timing script runs LAST and alone. One BLAS thread per process.
rem
rem Activate the venv first, or set PY to a Python executable, for example
rem     set PY=C:\path\to\.venv\Scripts\python.exe
rem ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"
if not exist out mkdir out
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
set NUMBA_NUM_THREADS=1
rem UTF-8 output, so that the log files can hold degree signs and Greek letters
set PYTHONUTF8=1
if "%PY%"=="" set "PY=python"

call :run r2_selftest           r2_selftest.py
call :run r2_x1_table           r2_x1_table.py
call :run r2_x3_search          r2_x3_search.py
call :run r2_x2_digitisation    r2_x2_digitisation.py
call :run r2_x6_datasets_mpeg7  r2_x6_datasets.py mpeg7
call :run r2_x6_datasets_leaves r2_x6_datasets.py leaves
call :run r2_x5_noise           r2_x5_noise.py
call :run r2_x5_noise_extend    r2_x5_noise.py extend
call :run r2_x5_noise_rosin     r2_x5_noise.py rosin
call :run r2_x7_timing          r2_x7_timing.py
echo === finished %TIME:~0,8%
endlocal
goto :eof

rem :run <log name> <script> [argument]
:run
echo === %2 %3  %TIME:~0,8%
"%PY%" %2 %3 > "out\log_%1.txt" 2>&1 || echo     FAILED: see out\log_%1.txt
goto :eof
