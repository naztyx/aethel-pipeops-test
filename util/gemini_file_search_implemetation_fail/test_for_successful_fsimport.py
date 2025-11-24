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

STORE_NAME = 'fileSearchStores/cit_703_store'

store_list = []
for f in client.file_search_stores.list():
    print(f.name, f.display_name)
    store_list.append(f.name)

# for f in store_list:
#     client.file_search_stores.delete(name=f,config={'force': True})
#     print(f"Deleted File Search Store: {f}")
