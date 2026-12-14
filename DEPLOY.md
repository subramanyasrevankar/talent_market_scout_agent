# Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (ensure `.env` is NOT committed).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch (`main`), and main file path: `app.py`.
4. Open **Advanced settings -> Secrets** and add:
   ```toml
   GROQ_API_KEY = "your-groq-key"
   ADZUNA_APP_ID = "your-adzuna-app-id"
   ADZUNA_APP_KEY = "your-adzuna-app-key"
   MODEL_NAME = "qwen/qwen3.8-27b"
   SKILLS_MODEL_NAME = "qwen/qwen3.8-27b"
   ```
5. Click **Deploy**. `app.py` includes a `MAX_RUNS_PER_SESSION = 10` guard to protect your API quota.
