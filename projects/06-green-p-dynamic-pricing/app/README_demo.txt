Green P "Predict the Peak" demo

Needs: Python 3.14 installed. The first start needs internet to install packages.

Windows: double-click start_demo.bat
Mac:     double-click start_demo_mac.command
         (first time only: in Terminal run  chmod +x start_demo_mac.command)

The first start installs packages (1-2 minutes). Later starts take a few seconds.
The browser opens at http://localhost:8501. Keep the black window open; close it to stop the demo.

No Wi-Fi in the room? Everything works except the street map background.
Tick "Offline map" in the Presenter controls panel on the left.

If the app says the model cannot be loaded, run this once in the folder, then start again:
  Windows: .venv\Scripts\python.exe train_model.py
  Mac:     .venv/bin/python train_model.py
It rebuilds model.joblib from the data folder in about 35 seconds.

Files
  app.py, pricing.py, scenario.py   the app
  model.joblib                      trained forecasting model
  data\                             lots, occupancy data, Role 3B prices
  train_model.py                    rebuilds model.joblib if needed
  .streamlit\config.toml            colours and port
  requirements.txt                  package versions
