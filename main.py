import os
import json
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from dotenv import load_dotenv
from util.retrieve_ref_from_bq import retrieved_texts

# load_dotenv() #comment out before deploying to Cloud Run

# --- Configuration ---
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")

if not API_KEY:
    print("FATAL: GEMINI_API_KEY not found. Please set it in .env or environment.")
    
print(f"INFO: Application configured to use model: {MODEL_NAME}")

# Initialize Gemini Client
try:
    client = genai.Client(api_key=API_KEY)
except Exception as e:
    print(f"Error initializing Gemini client: {e}")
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

# get content of pdf for contextual reference
course_material_text = retrieved_texts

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

# --- API Endpoint ---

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
        rag_key = generate_ground_truth_answer(req.question, course_material_text)

        # 2. Combine RAG key with optional Lecturer's Key if provided
        if req.expected_answer:
            final_key = f"""
            LECTURER'S KEY: {req.expected_answer.strip()}
            ---
            COURSE MATERIAL RAG KEY: {rag_key}
            """
        else:
            final_key = rag_key
            print(f"Final Key: \n{final_key}")
            
        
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
            print(f"Failed to parse AI response: {e}. Raw response: {response.text}")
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
        print(f"An error occurred during AI grading: {e}")
        raise HTTPException(status_code=500, detail=f"Internal Server Error during AI call: {e}")

if __name__ == "__main__":
    print("Starting Uvicorn server...")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)