from google import genai
import time
from dotenv import load_dotenv
import os   

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
PDF_FILE_PATH = "data\\CIT 703.pdf"
STORE_NAME = 'cit_703_store'

try:
    client = genai.Client(api_key=API_KEY)
except Exception as e:
    print(f"Error initializing client: {e}")
    client = None

if __name__ == "__main__":
    existing_files = client.files.list()
    already_exists = any(f.display_name == 'CIT_703_material.txt' for f in existing_files)
    print(already_exists)

    if not already_exists:
        course_material = client.files.upload(file=PDF_FILE_PATH,config={'display_name': 'CIT_703_material.txt'})
    else:
        print(f'COurse material already uploaded')

    stores = []
    for f in client.file_search_stores.list():
        stores.append(f.display_name)

    storeId = ''

    if STORE_NAME in stores:
        print(f"File Search Store '{STORE_NAME}' already exists.")
    else:
        file_Search_store = client.file_search_stores.create(config={'display_name': STORE_NAME})
        operation = client.file_search_stores.import_file(
            file_search_store_name=file_Search_store.name,
            file_name=course_material.name
        )

        while not operation.done:
            time.sleep(2)
            operation = client.operations.get(operation.name)

        print(f"\n{file_Search_store.name} uploaded successfully.")
