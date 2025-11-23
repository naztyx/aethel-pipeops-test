from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

# --- CONFIGURATION ---
API_KEY = os.getenv("GEMINI_API_KEY")

try:
    client = genai.Client(api_key=API_KEY)
except Exception as e:
    print(f"Error initializing client: {e}")
    client = None

filesup =[]

for f in client.files.list():
    print(f.name, f.display_name, f.state)
    filesup.append(f.name)

# for f in filesup:
#     client.files.delete(name=f)
#     print(f"Deleted File Search Store: {f}")
