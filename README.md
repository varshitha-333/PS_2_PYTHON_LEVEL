# CSV ML Platform - Level 2

This project has:
- `backend` (Flask API, runs on port `5001`)
- `frontend` (React app, runs on port `3001`)


```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Backend should start at: `http://127.0.0.1:5001`

Quick health check:

```powershell
Invoke-RestMethod http://127.0.0.1:5001/health
```

## 2) Run Frontend

Open a new PowerShell terminal from project root:

```powershell
cd frontend
npm install
npm start
```

Frontend should start at: `http://127.0.0.1:3001`

## 3) Typical Usage Flow

1. Open frontend in browser.
2. Upload CSV from the UI.
3. Run training.
4. Open metrics/version info.
5. Run prediction with input values.

## Troubleshooting

- `npm : The term 'npm' is not recognized...`
  - Install Node.js LTS, then reopen PowerShell.
- Port already in use
  - Change app port or stop existing process using that port.
- Python packages fail to install
  - Upgrade pip:
    ```powershell
    python -m pip install --upgrade pip
    ```

