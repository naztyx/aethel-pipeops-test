import os
import json
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from dotenv import load_dotenv
from util.retrieve_ref_from_bq import retrieved_texts

load_dotenv()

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
    grounding_prompt = f"""
    You are an expert academic retriever and summarizer. Your task is to generate a comprehensive,
    authoritative answer to the user's question.

    --- INSTRUCTIONS ---
    1. STRICTLY adhere to the CONTEXT. You MUST NOT use any external knowledge. Base your answer ONLY 
    on the provided COURSE MATERIAL.
    2. If the COURSE MATERIAL does not contain the information to fully answer the question, 
    state clearly that the answer is not present in the provided context.
    3. The generated answer will be used as the grading key. Be precise, detailed, and comprehensive in 
    your synthesis of the context.

    --- INPUT ---
    A. QUESTION:
    {question}

    B. COURSE MATERIAL (CONTEXT):
    {material}

    --- OUTPUT REQUIREMENT ---
    Provide the synthesized, authoritative answer in plain text format.
    """
    
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[grounding_prompt]
    )
    return response.text.strip()


def create_grading_prompt(req: GradingRequest, final_key: str) -> str:
    
    prompt = f"""
        You are an expert, unbiased academic grader and teaching assistant.
        Your task is to analyze and score the student's submission against the grading materials.

        --- ABSOLUTE CONTEXT AND NO-HALLUCINATION DIRECTIVE (CRITICAL) ---
        You MUST NOT use any external or intrinsic knowledge. Your analysis, scoring, and feedback 
        MUST be based EXCLUSIVELY on the contents of the STUDENT SUBMISSION (A), the GRADING RUBRIC (B), 
        and the FINAL AUTHORITATIVE KEY (C). 
        If the submission contains information not covered in the FINAL AUTHORITATIVE KEY, 
        you must treat that information as irrelevant or incorrect for grading purposes.

        --- INSTRUCTIONS & CHAIN-OF-THOUGHT PROTOCOL ---

        1. SCORING & CONSISTENCY (CRITICAL): Your primary goal is consistency. For identical inputs, 
        the output scores MUST be identical. You must apply purely objective, logic-driven scoring.
        The 'score' must be an integer and cannot exceed 'max_score'. Scores should only be generated 
        if there's a valid FINAL AUTHORITATIVE KEY.

        2. ANOMALY CHECK: If the submission is overly generic, lacks specific detail, 
        or appears to be a verbatim copy of general knowledge (suggesting potential AI generation or plagiarism),
        set 'anomaly_flag' to 'True'. Otherwise, it must be 'False'.

        3. GRADING PROTOCOL (Step-by-Step Execution): For each criterion in the RUBRIC (B), perform the following CoT steps:
            a. IDENTIFY KEY POINTS (Key): Identify the specific factual and semantic points 
            required by the criterion, derived only from the FINAL AUTHORITATIVE KEY (C).
            b. IDENTIFY KEY POINTS (Submission): Identify the corresponding factual and semantic points 
            present in the STUDENT SUBMISSION (A).
            c. COMPARE & CALCULATE: Compare the points from (b) against the required points from (a). 
            The score must be based solely on the proportional factual alignment and semantic match 
            between the Submission and the Key. Ignore minor differences in phrasing, focusing only on content.
            d. ASSIGN SCORE: Assign the final integer 'score' based on the calculation in step (c).
            e. GENERATE FEEDBACK: Write detailed feedback that directly justifies the assigned 'score' 
            by referencing the specific key points that were present or missing in the Submission relative to the Key.

        --- INPUT DATA ---
        A. STUDENT SUBMISSION:
        {req.assignment_text}

        B. GRADING RUBRIC (Point values must be followed):
        {req.rubric}

        C. FINAL AUTHORITATIVE KEY (Grounded in Course Material):
        {final_key}

        --- OUTPUT REQUIREMENT ---
        You MUST return the output ONLY as a valid JSON object that strictly adheres to the provided JSON 
        Schema (LLMStructuredOutput). Do NOT include an 'overall_score' field in your response.
        """
    return prompt

# --- FastAPI Setup ---
app = FastAPI(
    title="Aethel: AI Grading Co-Pilot API with RAG",
    version="1.0.1",
    description="A high-performance API using FastAPI and Google's Generative AI models for instant, consistent, grounded assignment grading."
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
        # print("Final Key Snippet: \n".join(final_key.splitlines()[:100]))
            
        # print(f"INFO: Final Authoritative Key generated and used for grading (Length: {len(final_key)} chars)")
        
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