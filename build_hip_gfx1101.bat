@echo off
setlocal EnableDelayedExpansion

REM RedStrata Windows ROCm HIP Build Script (gfx1101 / RX 7800 XT)
REM Override ROCM_SDK, VS_VCVARS, or HIP_ARCH via environment variables before running.

set "REPO=%~dp0"
if "%REPO:~-1%"=="\" set "REPO=%REPO:~0,-1%"

if not defined HIP_ARCH set "HIP_ARCH=gfx1101"
if not defined ROCM_SDK set "ROCM_SDK=%REPO%\.rocm-win\Lib\site-packages\_rocm_sdk_devel"
if not defined VS_VCVARS set "VS_VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

if not exist "%ROCM_SDK%\lib\llvm\bin\clang++.exe" (
  echo ERROR: ROCM_SDK clang++.exe not found at "%ROCM_SDK%\lib\llvm\bin\clang++.exe"
  echo Set ROCM_SDK to your TheRock ROCm SDK devel directory and retry.
  exit /b 1
)
if not exist "%VS_VCVARS%" (
  echo ERROR: Visual Studio vcvars64.bat not found at "%VS_VCVARS%"
  echo Set VS_VCVARS to your vcvars64.bat path and retry.
  exit /b 1
)

set "ROCM_F=%ROCM_SDK:\=/%"
set "BITCODE=%ROCM_F%/lib/llvm/amdgcn/bitcode"
set "BUILD=%REPO%\build-hip-%HIP_ARCH%"

call "%VS_VCVARS%" >nul || exit /b 1
set "HIP_PLATFORM=amd"
set "HIP_PATH=%ROCM_SDK%"
set "ROCM_PATH=%ROCM_SDK%"
set "PATH=%ROCM_SDK%\bin;%ROCM_SDK%\lib\llvm\bin;%PATH%"

cmake -G Ninja -S "%REPO%\engine\src\nemochonk" -B "%BUILD%" ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DNEMOCHONK_ENABLE_HIP=ON ^
  -DNEMOCHONK_VERSION=0.2.47-redstrata-%HIP_ARCH% ^
  -DCMAKE_HIP_ARCHITECTURES=%HIP_ARCH% ^
  "-DCMAKE_C_COMPILER=%ROCM_F%/lib/llvm/bin/clang.exe" ^
  "-DCMAKE_CXX_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" ^
  "-DCMAKE_HIP_COMPILER=%ROCM_F%/lib/llvm/bin/clang.exe" ^
  "-DCMAKE_HIP_COMPILER_ROCM_ROOT=%ROCM_F%" ^
  "-DCMAKE_PREFIX_PATH=%ROCM_F%" ^
  "-DCMAKE_HIP_FLAGS=--rocm-path=%ROCM_F% --rocm-device-lib-path=%BITCODE%" || exit /b 1

cmake --build "%BUILD%" --target strata-nemochonk nc_unit_test -j 6 || exit /b 1
echo BUILD_SUCCESS: "%BUILD%\strata-nemochonk.exe"
endlocal
