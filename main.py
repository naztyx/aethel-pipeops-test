import os
import json
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from dotenv import load_dotenv
from google.cloud import bigquery
from google.oauth2 import service_account
import logging

load_dotenv() 
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# --- Configuration ---
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-2.5-flash")
PROJECT_ID = os.getenv("PROJECT_ID") 
DATASET_ID = os.getenv("DATASET_ID")
TABLE_ID = "questions_and_answers"

# Validate required environment variables
if not API_KEY:
    logging.critical("FATAL: GEMINI_API_KEY not found. Please set it in .env or environment.")
    raise ValueError("GEMINI_API_KEY is required")

if not PROJECT_ID:
    logging.critical("FATAL: PROJECT_ID not found. Please set it in .env or environment.")
    raise ValueError("PROJECT_ID is required")

if not DATASET_ID:
    logging.critical("FATAL: DATASET_ID not found. Please set it in .env or environment.")
    raise ValueError("DATASET_ID is required")

gcp_key_str = os.getenv("GCP_KEY")
if not gcp_key_str:
    logging.critical("FATAL: GCP_KEY not found. Please set it in .env or environment.")
    raise ValueError("GCP_KEY is required")

GCP_KEY = json.loads(gcp_key_str)
    
logging.info(f"INFO: Application configured to use model: {MODEL_NAME}") 

# Initialize Gemini Client
try:
    client = genai.Client(api_key=API_KEY)
    credentials = service_account.Credentials.from_service_account_info(GCP_KEY)
    bq = bigquery.Client(project=PROJECT_ID, credentials=credentials)
except Exception as e:
    logging.error(f"Error initializing Gemini client: {e}") 
    client = None

# --- Application Models ---

class GradingRequest(BaseModel):
    question: str = Field(..., description="The specific question the student was asked.")
    ## course_material_text: str = Field(..., description="The full raw text of the course material (e.g., PDF content) used as the grounding context.")
    assignment_text: str = Field(..., description="The student's submitted text (e.g., essay answer).")
    rubric: str = Field(..., description="The grading criteria, which should include point values (e.g., 'Grade on Accuracy (40 pts), Clarity (30 pts), and Evidence (30 pts)').")
    expected_answer: str | None = Field(None, description="OPTIONAL: The instructor's reference or key points. If provided, it is combined with the RAG-generated key.")

# schema for each item in the criteria breakdown
class CriteriaBreakdownItem(BaseModel):
    criteria_name: str = Field(..., description="The specific criterion being evaluated (e.g., 'Clarity' or 'Use of Evidence').")
    max_score: int = Field(..., description="The maximum possible score for this specific criterion.") 
    score: int = Field(..., description="The numerical score or sub-score assigned to this criterion.")
    feedback: str = Field(..., description="Specific, actionable feedback detailing why the score was assigned.")

# exact JSON structure to return.
class LLMStructuredOutput(BaseModel):
    feedback_summary: str = Field(..., description="A concise, encouraging summary of the student's performance.")
    criteria_breakdown: list[CriteriaBreakdownItem] = Field(..., description="Detailed feedback, maximum points, and score for each point in the rubric.")
    anomaly_flag: bool = Field(False, description="True if the response appears generic, non-specific, or potentially AI-generated/plagiarized.")

# final grading schema including the calculated score.
class GradingResult(BaseModel):
    """Schema for the final, calculated response returned to the user."""
    overall_score: int = Field(..., description="The final calculated score out of the total max points.")
    feedback_summary: str = Field(..., description="A concise, encouraging summary of the student's performance.")
    criteria_breakdown: list[CriteriaBreakdownItem] = Field(..., description="Detailed feedback, maximum points, and score for each point in the rubric.")
    anomaly_flag: bool = Field(False, description="True if the response appears generic, non-specific, or potentially AI-generated/plagiarized.")

# --- Core Logic Helper Functions ---

# enforce returned json adheres strictly to defined structure
def remove_additional_properties(schema: dict) -> dict:
    if isinstance(schema, dict):
        if 'additionalProperties' in schema:
            del schema['additionalProperties']

        for key, value in schema.items():
            schema[key] = remove_additional_properties(value)
            
    elif isinstance(schema, list):
        return [remove_additional_properties(item) for item in schema]
        
    return schema

def fetch_existing_qna():
    query = f"""
        SELECT question, answer FROM `{PROJECT_ID}.{DATASET_ID}.{TABLE_ID}`
    """
    result = bq.query(query).result()

    return {row.question: row.answer for row in result}

def create_grading_prompt(req: GradingRequest, final_key: str) -> str:
    
    prompt = f"""
    You are an expert, unbiased academic grader and teaching assistant.
    Your task is to analyze and score a student's submission against an authoritative key and a specific rubric,
    then format the output strictly according to the required schema.

    STUDENT CONTEXT & GRADING PHILOSOPHY (CRITICAL):
    Grade the student fairly, maintaining genuity to academic excellence while showing consideration for the
    student's complex academic and non-academic life balance. The core focus is on what the student knows and 
    how well they convey the required information.

    --- ABSOLUTE CONTEXT AND NO-HALLUCINATION DIRECTIVE ---
    You MUST NOT use any external or intrinsic knowledge. Your analysis, scoring, and feedback MUST be based 
    EXCLUSIVELY on the contents of the STUDENT SUBMISSION (A), the GRADING RUBRIC (B), and the 
    FINAL AUTHORITATIVE KEY (C). If the submission contains information not covered in the 
    FINAL AUTHORITATIVE KEY, you must treat that information as irrelevant or incorrect for grading purposes.

    --- SCORING & SEMANTIC FOCUS (CRITICAL) ---
    1.  Consistency: Your primary goal is consistency. For identical inputs, the output scores MUST be identical.
    You must apply purely objective, logic-driven scoring.
    2.  Semantic Grading: For all criteria related to accuracy and knowledge (e.g., Accuracy, Content, Evidence), 
    the score must be based on proportional factual alignment and semantic match.
    Do not penalize the submission significantly for differences in grammar, sentence structure,
    or minor differences in phrasing; focus on whether the essence and information are conveyed correctly.
    3.  Score Calculation: The 'overall_score' must be the sum of all 'score' fields in the 'criteria_breakdown'.

    --- GRADING PROTOCOL (Step-by-Step Execution) ---
    For each criterion in the GRADING RUBRIC (B), perform the following steps to populate the CriteriaBreakdownItem:

    1.  IDENTIFY KEY POINTS: Identify the specific factual and semantic points required by the criterion, derived only from the FINAL AUTHORITATIVE KEY (C).
    2.  COMPARE & CALCULATE SCORE (CRITICAL):
        Core Semantic Alignment (60%): Score is based on the proportion of functional definitions and structural elements captured. 
        The Target text's definition of the lifecycle ("all through the development life-cycle") 
        MUST be treated as semantically equivalent to the Key's definition ("commence with identification... and culminate in retirement"). 
        Score must be based on the following three essential facts: (1) Structural Definition/Activities, (2) Lifecycle Scope Equivalence, and 
        (3) Initiation via Requirements. Assign 20 points for each match, for a total of 60 points if all three are present.
        Clarity & Precision of Language (30%): Score is based on the quality, unambiguous phrasing, and directness of the language used by the student.
        Comprehensive Scope & Purpose (10%): Score is based strictly on the presence of the Key's specific enumerations: the explicit Primary Purpose 
        (quality, productivity, etc.), the list of Associated Products (plans, documents), and the Problem-Solving Steps.
    3.  GENERATE FEEDBACK: Write specific, actionable feedback that directly justifies the assigned 'score' by referencing the key points that were present or missing in the Submission.

    4.  ANOMALY CHECK: If the submission is overly generic, lacks specific detail, or appears to be a verbatim copy of general knowledge 
        (suggesting potential AI generation or plagiarism), set 'anomaly_flag' to True. Otherwise, set it to False.

    --- INPUT DATA ---
    A. STUDENT SUBMISSION (assignment_text):
    {req.assignment_text}

    B. GRADING RUBRIC (rubric):
    {req.rubric}

    C. FINAL AUTHORITATIVE KEY (expected_answer):
    {final_key}

    --- OUTPUT REQUIREMENT ---
    You MUST return the output ONLY as a valid JSON object that strictly adheres to the Pydantic schema 
    GradingResult. You must populate the 'overall_score' by summing all the individual 'score' fields in the 
    'criteria_breakdown'.
    """
    return prompt

# --- FastAPI Setup ---
app = FastAPI(
    title="Aethel: AI Grading Co-Pilot API with RAG",
    version="1.0.1",
    description="AETHEL: Advanced Educational Text and High-Integrity Evaluation Layer\nA high-performance API using FastAPI and Google's Generative AI models for instant, consistent, grounded assignment grading."
)

# --- API Endpoints ---

@app.get("/health")
async def health_check():
    """Health check endpoint for container orchestration"""
    try:
        # Check if AI client is available
        if not client:
            return {"status": "unhealthy", "reason": "AI client not initialized"}
        
        # Check BigQuery connection
        bq.query("SELECT 1").result()
        
        return {
            "status": "healthy",
            "timestamp": "2024-01-01T00:00:00Z",
            "services": {
                "gemini_ai": "connected" if client else "disconnected",
                "bigquery": "connected"
            }
        }
    except Exception as e:
        return {"status": "unhealthy", "reason": str(e)}

@app.post("/grade", response_model=GradingResult)
async def grade_assignment(req: GradingRequest):
    # print(course_material_text)
    
    if not client:
        raise HTTPException(
            status_code=503,
            detail="AI Service Not Available. Please ensure GEMINI_API_KEY is set correctly."
        )

    try:
        # PHASE 1: Generate Ground Truth from Course Material (RAG)
        rag_key_dict = fetch_existing_qna()
        rag_key = rag_key_dict[req.question] if req.question in rag_key_dict else f"No Answer generated for this QUestion: {req.question}."

        # 2. Combine RAG key with optional Lecturer's Key if provided
        if req.expected_answer:
            final_key = f"""
            LECTURER'S KEY: {req.expected_answer.strip()}
            ---
            COURSE MATERIAL RAG KEY: {rag_key}
            """
        else:
            final_key = rag_key
            logging.info(f"Final Authoritative Key generated and used for grading (Length: {len(final_key)} chars)")
            
        
        # PHASE 2: Grading
        full_prompt = create_grading_prompt(req, final_key)

        # structure into expected JSON schema
        response_schema = LLMStructuredOutput.model_json_schema()
        cleaned_schema = remove_additional_properties(response_schema)

        # Call API for grading
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[full_prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=cleaned_schema,
                temperature=0.0 
            )
        )

        try:
            json_text = response.text.strip()
            parsed_result = json.loads(json_text)
            llm_output = LLMStructuredOutput(**parsed_result)

        except (json.JSONDecodeError, ValueError) as e:
            logging.error(f"AI returned invalid JSON structure: {e}. Raw response: {response.text}")
            raise HTTPException(
                status_code=500,
                detail=f"AI returned invalid JSON structure: {e}"
            )
        
        # Calculate overall score
        total_earned_score = sum(item.score for item in llm_output.criteria_breakdown)
        total_max_score = sum(item.max_score for item in llm_output.criteria_breakdown)
        
        if total_max_score == 0:
             overall_score = 0
        elif total_max_score != 100:
             # Scale the score to 100 if the total max score is not 100
             overall_score = round((total_earned_score / total_max_score) * 100)
        else:
             overall_score = total_earned_score


        # Construct the final, consistent response object
        final_result = GradingResult(
            overall_score=overall_score,
            feedback_summary=llm_output.feedback_summary,
            criteria_breakdown=llm_output.criteria_breakdown,
            anomaly_flag=llm_output.anomaly_flag
        )
        
        return final_result

    except Exception as e:
        logging.error(f"An unexpected error occurred during AI grading: {e}")
        raise HTTPException(status_code=500, detail=f"Internal Server Error during AI call: {e}")

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    logging.info(f"Starting Uvicorn server on port {port}...")
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
