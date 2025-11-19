import os
import pandas as pd
from datetime import datetime
from pypdf import PdfReader
from google.cloud import bigquery
from google.oauth2 import service_account
from dotenv import load_dotenv
import json

# load_dotenv()

# --- CONFIGURATION ---
PROJECT_ID = os.getenv("PROJECT_ID") 
DATASET_ID = os.getenv("DATASET_ID")
TABLE_ID = "cit_703"
GCP_KEY = json.loads(os.getenv("GCP_KEY"))
PDF_FILE_PATH = "data\\CIT 703.pdf"

# --- 1. PDF EXTRACTION FUNCTION ---
def extract_text_from_pdf(pdf_path: str) -> str:
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            extracted_page_text = page.extract_text()
            if extracted_page_text:
                text += extracted_page_text + "\n"
        return text.strip()
    except Exception as e:
        print(f"Error reading PDF file {pdf_path}: {e}")
        return ""

# --- 2. BIGQUERY UPLOAD FUNCTION ---
def upload_data_to_bigquery(data: list, project_id: str, dataset_id: str, table_id: str, credentials_path: str):
    try:
        # credentials = service_account.Credentials.from_service_account_file(credentials_path)
        credentials = service_account.Credentials.from_service_account_info(GCP_KEY)
        client = bigquery.Client(project=project_id, credentials=credentials)
        
        table_ref = client.dataset(dataset_id).table(table_id)
      
        
        df = pd.DataFrame(data)
        
        job_config = bigquery.LoadJobConfig(
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        )
        
        print(f"Starting job to load {len(data)} rows into {dataset_id}.{table_id}...")
        
        job = client.load_table_from_dataframe(
            df, 
            table_ref, 
            job_config=job_config
        ) 
        
        job.result()
        print("--- Upload Complete ---")
        print(f"Loaded {job.output_rows} rows into {dataset_id}.{table_id}.")
        
    except Exception as e:
        print(f"Error uploading data to BigQuery: {e}")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    
    course_material_text = extract_text_from_pdf(PDF_FILE_PATH)
    
    if not course_material_text:
        print("Text extraction failed. Aborting upload.")
    else:
        pdf_file_name = os.path.basename(PDF_FILE_PATH)
        timestamp = datetime.now().isoformat()
        
        document_record = {
            "file_name": pdf_file_name,
            "upload_timestamp": timestamp,
            "course_material_text": course_material_text 
        }
        
        upload_data_to_bigquery(
            data=[document_record], 
            project_id=PROJECT_ID,
            dataset_id=DATASET_ID,
            table_id=TABLE_ID,
            credentials_path=GCP_KEY
        )