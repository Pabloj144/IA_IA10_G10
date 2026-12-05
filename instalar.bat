@echo off
setlocal
rem Instala el entorno del proyecto IA10 (Grupo 10) en la carpeta .venv
rem Requisito: Python 3.12 para Windows (https://www.python.org/downloads/)
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
  echo [ERROR] No se encontro Python. Instale Python 3.12 desde https://www.python.org/downloads/
  echo         y marque "Add python.exe to PATH" durante la instalacion.
  goto fin
)
py -3.12 --version >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Se necesita Python 3.12. Instalelo desde https://www.python.org/downloads/
  goto fin
)

if not exist ".venv\Scripts\python.exe" (
  echo Creando entorno virtual .venv ...
  py -3.12 -m venv .venv
  if errorlevel 1 goto error
)

nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo No se detecto GPU NVIDIA: se instalara PyTorch para CPU.
  set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
) else (
  echo GPU NVIDIA detectada: se instalara PyTorch con CUDA 12.8.
  set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"
)

".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto error
".venv\Scripts\python.exe" -m pip install torch==2.11.0 --index-url %TORCH_INDEX%
if errorlevel 1 goto error
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto error

echo.
echo ============================================================
echo  Instalacion completa. Para abrir la interfaz ejecute:
echo     ejecutar_interfaz.bat
echo ============================================================
goto fin

:error
echo.
echo [ERROR] La instalacion fallo. Revise los mensajes de arriba y su conexion a Internet.

:fin
if /i not "%~1"=="/nopause" pause
endlocal
