@echo off
REM Python 3.11 ya 3.12 behtar hain (3.14 par torch ka masla aa sakta hai)
py -3.12 -m venv venv || py -3.11 -m venv venv || python -m venv venv
call venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup mukammal. Ab har nayi terminal mein pehle ye chalayein:  venv\Scripts\activate
pause
