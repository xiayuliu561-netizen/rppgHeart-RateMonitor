@echo off
cd /d "%~dp0"

start cmd /K python app.py
start cmd /K python cam.py
start http://127.0.0.1:5000
