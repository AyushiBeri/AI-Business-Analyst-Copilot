from pathlib import Path

from dotenv import load_dotenv
import os

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

print("Current Directory:", os.getcwd())
print("Env file:", env_path)
print("Env file exists:", env_path.exists())
print("GEMINI API KEY set:", bool(os.getenv("GEMINI_API_KEY", "").strip()))