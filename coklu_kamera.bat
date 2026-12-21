@echo off
setlocal
cd /d "%~dp0backend"
set PYTHONUTF8=1
title Coklu Kamera - R3D-18
echo Coklu Kamera - http://127.0.0.1:8020/multiview
echo Tarayici acilana kadar bekleyin. Kapatmak icin Ctrl+C kullanin.
python -B run_live_test.py --multiview
if errorlevel 1 pause
