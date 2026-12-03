@echo off
setlocal
pushd "%~dp0" || exit /b 1
where python.exe >nul 2>&1
if errorlevel 1 (
    echo Python 3.10 or later is required.
    pause
    popd
    exit /b 1
)
python server.py %*
set "terralens_exit=%ERRORLEVEL%"
if not "%terralens_exit%"=="0" pause
popd
exit /b %terralens_exit%
