from google.cloud import bigquery
from google.oauth2 import service_account
from dotenv import load_dotenv
import json
import os

# load_dotenv()

# --- CONFIGURATION ---   
PROJECT_ID = os.getenv("PROJECT_ID") 
DATASET_ID = os.getenv("DATASET_ID")  
TABLE_ID = "cit_703"
GCP_KEY = json.loads(os.getenv("GCP_KEY"))

def retrieve_course_material_text(project_id, dataset_id, table_id, credentials_path):
    
    # credentials = service_account.Credentials.from_service_account_file(credentials_path)
    credentials = service_account.Credentials.from_service_account_info(GCP_KEY)
    client = bigquery.Client(project=project_id, credentials=credentials)
    
    table_full_id = f"{project_id}.{dataset_id}.{table_id}"

    QUERY = f"""
        SELECT 
            course_material_text
        FROM 
            `{table_full_id}`
    """
    
    query_job = client.query(QUERY)  # API request

    all_texts = []
    for row in query_job:
        text = row['course_material_text']
        all_texts.append(text)
        
    return all_texts

retrieved_texts = retrieve_course_material_text(
    PROJECT_ID,
    DATASET_ID,
    TABLE_ID,
    GCP_KEY
)
