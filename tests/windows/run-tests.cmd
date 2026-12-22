@echo off
rem Runs every test in this folder and writes each command, its output and its exit status to results.txt.
rem Nothing is installed, and nothing is written outside this folder and the folder for temporary files.
rem `run-tests.cmd aarch64` or `run-tests.cmd x86_64` runs the programs for one kind of processor alone.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "RESULTS=%~dp0results.txt"
set FAILED=0
set "KINDS=%~1"
if "%KINDS%"=="" if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" (set "KINDS=aarch64 x86_64") else (set "KINDS=x86_64")

> "%RESULTS%" echo Elisa Distributed on Windows
>> "%RESULTS%" ver
>> "%RESULTS%" echo processor %PROCESSOR_ARCHITECTURE%
for %%K in (%KINDS%) do call :kind %%K
>> "%RESULTS%" echo.
>> "%RESULTS%" echo failed tests: %FAILED%
type "%RESULTS%"
exit /b %FAILED%

rem The programs run from a folder whose name holds blanks and letters outside ASCII.
:kind
set "PLACE=%~dp0prøve ✓ %1"
if not exist "%PLACE%" mkdir "%PLACE%"
copy /y "%~dp0%1\*.*" "%PLACE%" >nul
pushd "%PLACE%"
>> "%RESULTS%" echo.
>> "%RESULTS%" echo ==== %1
call :test .\group_consumer.exe
call :test .\process_checks.exe .\_launch.exe .\ridge_train.exe .\_ridge_fit.dll
call :test .\ridge_consumer.exe
call :test .\population_consumer.exe
call :test .\blocks_consumer.exe .
call :test .\process_checks.exe --loads .\_transport.dll elisa_group_connect
call :test .\process_checks.exe --loads .\_population_fit.dll elisa_population_fit
call :test .\process_checks.exe --loads .\_blocks.dll elisa_blocks_train
popd
exit /b 0

rem Each test has two minutes, and whatever it started ends with it.
:test
>> "%RESULTS%" echo.
>> "%RESULTS%" echo ^> %*
.\process_checks.exe --within output.txt %* >> "%RESULTS%" 2>&1
set "STATUS=%ERRORLEVEL%"
if exist output.txt type output.txt >> "%RESULTS%"
>> "%RESULTS%" echo exit status %STATUS%
if not "%STATUS%"=="0" set /a FAILED+=1
exit /b 0
