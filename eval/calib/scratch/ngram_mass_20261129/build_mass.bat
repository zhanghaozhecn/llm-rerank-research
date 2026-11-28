@echo off
set "MSVC=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207"
set "SDK=C:\Program Files (x86)\Windows Kits\10"
set "INCLUDE=%MSVC%\include;%SDK%\Include\10.0.26100.0\ucrt;%SDK%\Include\10.0.26100.0\um;%SDK%\Include\10.0.26100.0\shared"
set "LIB=%MSVC%\lib\x64;%SDK%\Lib\10.0.26100.0\ucrt\x64;%SDK%\Lib\10.0.26100.0\um\x64"
cd /d "%~dp0mass"
"%MSVC%\bin\Hostx64\x64\cl.exe" /nologo /EHsc /utf-8 /O2 /DHAVE_MASS /I. main.cpp ngram.cpp /Fe:mass_main.exe
exit /b %errorlevel%
