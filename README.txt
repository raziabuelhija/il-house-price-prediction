									Israel House Price Prediction Project

Project Description:

End-to-end machine learning project that predicts residential property prices in Israel based on property features, and exposes the model as a REST API using FastAPI.

The project includes:

- housing dataset (~10,000 rows) inspired by the Israeli market  
- Data cleaning & preprocessing pipeline (pandas + scikit-learn)
- Baseline model vs. Random Forest regression
- Saved model + preprocessing artifacts
- FastAPI service with a `/predict` endpoint that takes JSON and returns a price in ILS

Tech Stack

- Language: Python 3.10+
- ML/Data:  
  - pandas 
  - numpy  
  - scikit-learn (with `OneHotEncoder`, `ColumnTransformer`, `RandomForestRegressor`)
- API:
  - FastAPI
  - uvicorn
- Serialization:
  - joblib
- Environment:
  - venv (Python virtual environment)

Prerequisites - Before you start, make sure you have:

- Python: 3.10+  
  - Check with: `python --version` or `python3 --version`
- pip (Python package manager)  
  - Usually comes with Python. Check with: `pip --version`


Setup & Installation:

1.download the project as a ZIP from GitHub and extract it, then cd into the folder.

2.Create and activate a virtual environment:
	Windows (PowerShell):
		python -m venv .venv
		.\.venv\Scripts\Activate.ps1
	macOS / Linux (bash/zsh)
		python -m venv .venv
		source .venv/bin/activate

3.Install dependencies:
	pip install -r requirements.txt

4.Train the model

	python train_model.py

5.Run the API server:
	uvicorn app:app --reload


To check if the server works well try: http://localhost:8000/health

To Test /predict with Swagger UI: 

	Open: http://localhost:8000/docs

	You’ll see an auto-generated UI.

	Click on POST /predict

	Click Try it out

	Put something like this in the JSON: