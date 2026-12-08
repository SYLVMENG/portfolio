#!/bin/bash
# Green P demo. Double-click to start on a Mac. First run installs packages (needs internet, 1-2 min).
cd "$(dirname "$0")" || exit 1

if [ ! -x ".venv/bin/streamlit" ]; then
    echo "First run: installing packages. This takes 1-2 minutes..."
    python3 -m venv .venv && .venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt || {
        echo "Setup failed. Check that Python 3.14 is installed and 'python3' works in Terminal."; exit 1; }
fi

echo "Starting the demo. The browser opens at http://localhost:8501"
echo "Keep this window open during the demo. Close it to stop."
(sleep 5 && open http://localhost:8501) &
.venv/bin/streamlit run app.py
