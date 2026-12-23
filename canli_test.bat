@echo off
setlocal
cd /d "%~dp0backend"
set PYTHONUTF8=1
title Canli Test - R3D-18
echo Model yukleniyor. Test ekrani hazir olunca tarayicida acilacak.
echo Yerel adres: http://127.0.0.1:8019/live-test
echo Kapatmak icin Ctrl+C kullanin.
python -B run_live_test.py
if errorlevel 1 pause
