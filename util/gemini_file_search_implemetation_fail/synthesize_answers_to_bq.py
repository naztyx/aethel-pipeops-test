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
STORE = "fileSearchStores/cit703store-6c5mi0asuqdt"
MAX_CONCURRENCY = 20 ## the number of simultaneous RAG calls can made at a time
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

def fetch_answer_from_bq(questions):
    q_str = ', '.join(f"'{q.replace('\'', '\'\'')}'" for q in questions)
    query = f"""
    SELECT question, answer FROM `{PROJECT_ID}.{DATASET_ID}.{TABLE_ID}`
    WHERE question IN ({q_str})
    """
    cached = {row.question: row.answer for row in bq.query(query)}
    return cached

def upload_qna_to_bigquery(question, answer):
    try:
        
        table_ref = bq.dataset(DATASET_ID).table(TABLE_ID)
        row = [{'question': question, 'answer': answer}]
        bq.insert_rows_json(table_ref, row)
        print(f"Uploaded Q&A to BigQuery for question: {question}")         
    except Exception as e:
        print(f"Error uploading data to BigQuery: {e}")


def generate_ground_truth_answer(question: str) -> str:
    prompt = f"""
    You are an expert academic retriever and summarizer. Your task is to generate a 
    comprehensive, authoritative answer STRICTLY based on the retrieved context 
    provided automatically through the File Search tool.

    --- CRITICAL INSTRUCTIONS ---

    1. You MUST NOT use external knowledge. Use ONLY the context returned by File Search.

    2. If the context does not contain enough information to fully answer the question,
    say clearly: "The requested information is not present in the provided context material."

    3. Apply exactly one MODE based on the question:

    MODE 1 — EXPLAIN/DESCRIBE/SUMMARIZE
    Trigger Keywords: explain, describe, how, why, discuss, summarize, what is.
    Rule: Write cohesive paragraphs. No bullet points unless found in the source context.

    MODE 2 — LIST/ITEMIZE/IDENTIFY
    Trigger Keywords: list, itemize, identify, name, state, key components.
    Rule: Output a clean numbered or bulleted list. No long paragraphs.

    MODE 3 — DEFINE / INSTRUCTIONAL VERB LOOKUP
    Trigger Keywords: define, meaning of, expected response, instructional verbs/adverbs.
    Rule: Provide a clear, direct definition or explanation.

    4. The answer will serve as a grading key. Be precise, complete, and faithful to the context.

    --- INPUT ---
    User Question: {question}

    --- OUTPUT ---
    Produce a strictly grounded, authoritative answer following the correct mode.
    """
    return prompt

store_chunks = []
for f in client.file_search_stores.list():
    store_chunks.append(f.name)

def get_answer(question):
    already_answered = fetch_answer_from_bq([question])

    if question in already_answered:
        print(f"Cache hit for question: {question}")
        return already_answered[question]

    print(f"No RAG answer for: {question}, calling Gemini File Search...")
    resp = client.models.generate_content(
        model="gemini-2.0-flash-thinking-exp",
        contents=generate_ground_truth_answer(question),
        config=types.GenerateContentConfig(
            tools=[
                types.Tool(
                    file_search=types.FileSearch(
                        file_search_store_names=[STORE]
                    )
                )
            ]
        )
    )
    answer = resp.text.strip()
    upload_qna_to_bigquery(question, answer)
    return answer 

questions = ["Differentiate between software validation and software verification.", "Explain what is meant by software process.","What does stress analysis in a system involve?",
             "List any three examples of errors targeted by stress tests.", "Explain what is meant by Joint Application Development (JAD).",
             "Outline the five processes a software user, would of a necessity diligently follow, to procure standard software."]

for q in questions:
    ans = get_answer(q)
    print(f"Q: {q}\nA: {ans}\n{'-'*50}\n")
