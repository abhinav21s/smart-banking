@echo off
echo Starting Docker Desktop...
start "" "C:\Program Files\Docker\Docker\Docker Desktop.exe"

echo Waiting for Docker engine to be ready...
:wait
timeout /t 5 /nobreak >nul
docker info >nul 2>&1
if errorlevel 1 (
    echo Still waiting...
    goto wait
)

echo Docker is ready.
echo Starting all services...
docker-compose up --build
