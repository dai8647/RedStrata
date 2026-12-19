@echo off
setlocal EnableDelayedExpansion
set "LAB=%~dp0."
set "ROCM=%LAB%\.rocm-win\Lib\site-packages\_rocm_sdk_devel"
set "ROCM_F=%ROCM:\=/%"
set "BITCODE=%ROCM_F%/lib/llvm/amdgcn/bitcode"
set "BUILD=%LAB%\build-hip-gfx1101"

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "HIP_PLATFORM=amd"
set "HIP_PATH=%ROCM%"
set "ROCM_PATH=%ROCM%"
set "PATH=%ROCM%\bin;%ROCM%\lib\llvm\bin;%PATH%"

cmake -G Ninja -S "%LAB%\engine\src\nemochonk" -B "%BUILD%" ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DNEMOCHONK_ENABLE_HIP=ON ^
  -DNEMOCHONK_VERSION=0.1.83-hip-gfx1101 ^
  -DCMAKE_HIP_ARCHITECTURES=gfx1101 ^
  "-DCMAKE_C_COMPILER=%ROCM_F%/lib/llvm/bin/clang.exe" ^
  "-DCMAKE_CXX_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" ^
  "-DCMAKE_HIP_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" ^
  "-DCMAKE_HIP_COMPILER_ROCM_ROOT=%ROCM_F%" ^
  "-DCMAKE_PREFIX_PATH=%ROCM_F%" ^
  "-DCMAKE_HIP_FLAGS=--rocm-path=%ROCM_F% --rocm-device-lib-path=%BITCODE%" || exit /b 1

cmake --build "%BUILD%" --target strata-nemochonk nc_unit_test -j 6 || exit /b 1
echo BUILD_SUCCESS
endlocal

