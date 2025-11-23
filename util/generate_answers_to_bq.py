import os
from google.cloud import bigquery
from google.oauth2 import service_account
from dotenv import load_dotenv
from google import genai
import json
from google.genai import types

load_dotenv() #comment out before deploying to Cloud Run

# --- Configuration ---
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")
PROJECT_ID = os.getenv("PROJECT_ID") 
DATASET_ID = os.getenv("DATASET_ID")
TABLE_ID = "questions_and_answers"
# STORE = "fileSearchStores/cit703store-6c5mi0asuqdt"
# MAX_CONCURRENCY = 20 ## the number of simultaneous RAG calls can made at a time
GCP_KEY = json.loads(os.getenv("GCP_KEY"))

if not API_KEY:
    print("FATAL: GEMINI_API_KEY not found. Please set it in .env or environment.")
    
print(f"INFO: Application configured to use model: {MODEL_NAME}")

# Initialize Gemini & BQ Client
try:
    client = genai.Client(api_key=API_KEY)
    credentials = service_account.Credentials.from_service_account_info(GCP_KEY)
    bq = bigquery.Client(project=PROJECT_ID, credentials=credentials)
except Exception as e:
    print(f"Error initializing client: {e}")
    client = None

def fecth_answered_questions():
    query = f"""
        SELECT question, answer FROM `{PROJECT_ID}.{DATASET_ID}.{TABLE_ID}`
    """
    result = bq.query(query).result()
    return [row.question for row in result]

def fetch_material():
    query = f"""
        SELECT course_material_text FROM `{PROJECT_ID}.{DATASET_ID}.cit_703`
    """
    result = bq.query(query).result()
    materials = [row.course_material_text for row in result]
    return "\n".join(materials)

def upload_qna_to_bigquery(question, answer):
    try:
        
        table_ref = bq.dataset(DATASET_ID).table(TABLE_ID)
        row = [{'question': question, 'answer': answer}]
        bq.insert_rows_json(table_ref, row)
        print(f"Uploaded Q&A to BigQuery for question: {question}")         
    except Exception as e:
        print(f"Error uploading data to BigQuery: {e}")

def generate_ground_truth_answer(question: str, material: str) -> str:
    prompt = f"""
    You are an expert academic retriever and summarizer. Your task is to generate a comprehensive, 
    authoritative answer to the user's question by strictly following the required output mode.

    --- INSTRUCTIONS AND OUTPUT MODE DIRECTIVE (CRITICAL) ---

    1.  STRICT ADHERENCE: You MUST NOT use any external knowledge. Base your answer EXCLUSIVELY on the 
    provided COURSE MATERIAL (B).
    2.  Completeness Check: If the COURSE MATERIAL does not contain the information to fully answer
    the question, state clearly that "The requested information is not present in the provided context material."
    3.  Consistency Protocol: To ensure consistent and repeatable results, you must first parse the intent of
    the QUESTION (A) and apply one of the following three modes:

        MODE 1: EXPLAIN/DESCRIBE/SUMMARIZE (Coherence Focus):
            Trigger Words: Explain, Describe, How, Why, Discuss, Summarize, What is.
            Output Rule: Synthesize all relevant points into cohesive paragraphs. The description must be 
            detailed and comprehensive, capturing the full meaning, relationships, and nuances presented in
            the material. Do not use bullet points unless they appear in the original material.
        MODE 2: LIST/ITEMIZE/IDENTIFY (Structure Focus):
            Trigger Words: List, Itemize, Identify, Name, State, Key components of.
            Output Rule: Extract and present the content as a pure, clean numbered or bulleted list
            (use the structure most appropriate to the content). Include every discrete item or 
            component related to the question. Do not use long, explanatory paragraphs.
        MODE 3: DEFINITION/INSTRUCTIONAL VERB LOOKUP (Precision Focus):
            Trigger Words: Define, What is the meaning of, What is the expected response for, Instructional verb,
            Adverb. (e.g., "Define Analyse", "What does Briefly mean?")
            Output Rule: Retrieve the exact, corresponding definition or instruction associated with the 
            specified verb or adverb (e.g., "Analyse: Break the subject into its main parts...").
            Present this definition clearly, often as a single sentence or short, direct paragraph.

    4.  Grading Key Standard: The generated answer will be used as a grading key. Be precise, detailed, and 
    comprehensive in your synthesis, matching the level of detail required by the detected mode.

    --- INPUT ---
    A. QUESTION:
    {question}

    B. COURSE MATERIAL (CONTEXT):
    {material}

    --- OUTPUT REQUIREMENT ---
    Provide the synthesized, authoritative answer in plain text format, strictly adhering to the formatting 
    rules defined by the detected output mode (Mode 1, Mode 2, or Mode 3).
    """
    
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[prompt]
    )
    return response.text.strip()

questions = ["Differentiate between software validation and software verification.", "Explain what is meant by software process.","What does stress analysis in a system involve?",
             "List any three examples of errors targeted by stress tests.", "Explain what is meant by Joint Application Development (JAD).",
             "Outline the five processes a software user, would of a necessity diligently follow, to procure standard software."]

answered_qs = fecth_answered_questions()
print(answered_qs)
material = fetch_material()

for q in questions:
    if q in answered_qs:
        print(f"Skipping already answered question: {q}")
        continue
    else:
        answer = generate_ground_truth_answer(q,material)
        upload_qna_to_bigquery(q, answer)
        