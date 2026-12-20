@echo off
cd /d C:\Users\Habib\Downloads\projects\vite-project
"c:\Users\Habib\AppData\Local\Programs\Python\Python313\python.exe" -m uvicorn src.app:app --host 127.0.0.1 --port 8001
pause
