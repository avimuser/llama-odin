@echo off

runic.exe rune.ggml.yml
if errorlevel 1 exit /b %ERRORLEVEL%

runic.exe rune.gguf.yml
if errorlevel 1 exit /b %ERRORLEVEL%

runic.exe rune.llama.yml
if errorlevel 1 exit /b %ERRORLEVEL%

runic.exe rune.mtmd.yml
if errorlevel 1 exit /b %ERRORLEVEL%
