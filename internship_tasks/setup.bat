@echo off
echo Setting up Task 3: Emotion Detection through Voice...
python -m venv venv
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup complete! Run run_app.bat to launch the GUI.
pause
