## Project Title: Aethel: Advanced Educational Text and High-Integrity Evaluation Layer

import os
import json
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load environment variables from .env file for local testing
load_dotenv()

# --- Configuration ---
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-2.5-flash") # Default to flash if not set

if not API_KEY:
    print("FATAL: GEMINI_API_KEY not found. Please set it in .env or environment.")
    
print(f"INFO: Application configured to use model: {MODEL_NAME}")

# Initialize the Gemini Client
try:
    # Pass the retry configuration to the client initialization
    client = genai.Client(api_key=API_KEY)
except Exception as e:
    print(f"Error initializing Gemini client: {e}")
    client = None

# --- Application Models ---

class GradingRequest(BaseModel):
    """Schema for the incoming grading request payload."""
    assignment_text: str = Field(..., description="The student's submitted text (e.g., essay).")
    rubric: str = Field(..., description="The grading criteria, which should include point values (e.g., 'Grade on Accuracy (40 pts), Clarity (30 pts), and Evidence (30 pts)').")
    expected_answer: str = Field(..., description="The instructor's reference or key points.")

# UPDATED MODEL: Defines the structured items within the criteria_breakdown list.
class CriteriaBreakdownItem(BaseModel):
    """Schema for a single item in the criteria_breakdown list."""
    criteria_name: str = Field(..., description="The specific criterion being evaluated (e.g., 'Clarity' or 'Use of Evidence').")

    max_score: int = Field(..., description="The maximum possible score for this specific criterion.") 
    score: int = Field(..., description="The numerical score or sub-score assigned to this criterion.")
    feedback: str = Field(..., description="Specific, actionable feedback detailing why the score was assigned.")

# Schema for the structured JSON response from the AI
class LLMStructuredOutput(BaseModel):
    """Schema for the structured JSON response from the AI (excluding calculated score)."""
    feedback_summary: str = Field(..., description="A concise, encouraging summary of the student's performance.")
    criteria_breakdown: list[CriteriaBreakdownItem] = Field(..., description="Detailed feedback, maximum points, and score for each point in the rubric.")
    anomaly_flag: bool = Field(False, description="True if the response appears generic, non-specific, or potentially AI-generated/plagiarized.")

# Schema for the final, calculated response returned to the user.
class GradingResult(BaseModel):
    overall_score: int = Field(..., description="The final calculated score out of the total max points.")
    feedback_summary: str = Field(..., description="A concise, encouraging summary of the student's performance.")
    criteria_breakdown: list[CriteriaBreakdownItem] = Field(..., description="Detailed feedback, maximum points, and score for each point in the rubric.")
    anomaly_flag: bool = Field(False, description="True if the response appears generic, non-specific, or potentially AI-generated/plagiarized.")


# FastAPI Setup
app = FastAPI(
    title="Aethel: AI Grading Co-Pilot API",
    version="1.0.0",
    description="A high-performance API using FastAPI and Google's Generative AI models for instant, consistent, subjective assignment grading."
)

### --- Core Logic & Helper Functions ---

# removes the returned 'additionalProperties' key in the returned json
# to enforce the structured JSON output
def remove_additional_properties(schema: dict) -> dict:
    if isinstance(schema, dict):
        # Remove at the current level
        if 'additionalProperties' in schema:
            del schema['additionalProperties']

        # Recursively process nested structures (keys and lists)
        for key, value in schema.items():
            schema[key] = remove_additional_properties(value)
            
    elif isinstance(schema, list):
        # Recursively process items in a list
        return [remove_additional_properties(item) for item in schema]
        
    return schema

### --- Prompt Construction with accurate role-playing, clear instructions,
###  and structured output---
def create_grading_prompt(req: GradingRequest) -> str:

    prompt = f"""
    You are an expert, unbiased academic grader and teaching assistant.
    Your task is to analyze the student's submission against the provided grading rubric and the expected answer.

    --- INSTRUCTIONS ---
    1. **ROLE:** You must act as a Co-Pilot to a human instructor, providing fair, consistent, and actionable feedback.
    2. **SCORING & CONSISTENCY (CRITICAL):** Your primary goal is consistency. For identical inputs (submission, rubric, key), the output scores MUST be identical. You must apply purely objective, logic-driven scoring. Base your score for each criterion ('score') strictly on the quality of alignment between the **STUDENT SUBMISSION** and the **INSTRUCTOR KEY** relative to the **GRADING RUBRIC**. The 'score' must be an integer and cannot exceed 'max_score'.
    3. **ANOMALY CHECK:** If the submission is overly generic, lacks specific detail, or appears to be a verbatim copy of general knowledge (suggesting potential AI generation or plagiarism), set 'anomaly_flag' to 'True'. Otherwise, it must be 'False'.
    4. **BREAKDOWN:** Provide specific feedback for each criterion mentioned in the rubric. Ensure the feedback is detailed and helpful and directly justifies the assigned 'score'.

    --- INPUT DATA ---
    **A. STUDENT SUBMISSION:**
    {req.assignment_text}

    **B. GRADING RUBRIC (Point values must be followed):**
    {req.rubric}

    **C. INSTRUCTOR KEY/EXPECTED ANSWER:**
    {req.expected_answer}

    --- OUTPUT REQUIREMENT ---
    You MUST return the output ONLY as a valid JSON object that strictly adheres to the provided JSON Schema (LLMStructuredOutput). Do NOT include an 'overall_score' field in your response.
    """
    return prompt


### --- API Endpoint ---

# Accepts an assignment or answer, question, reference document, rubric, 
# and expected answer. The AI provides sub-scores,
# and the FastAPI service calculates the final score
@app.post("/grade", response_model=GradingResult)
async def grade_assignment(req: GradingRequest):
    if not client:
        raise HTTPException(
            status_code=503,
            detail="Google AI Studio Service Not Available. Please ensure GEMINI_API_KEY is set correctly."
        )

    try:
        # Prepare the request content and instructions
        full_prompt = create_grading_prompt(req)

        # Define expected JSON schema for structured output
        response_schema = LLMStructuredOutput.model_json_schema()
        
        # validate returned schema
        cleaned_schema = remove_additional_properties(response_schema)

        # make the Gemini API call 
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[full_prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=cleaned_schema
            )
        )

        # process json response into Pydantic model
        try:
            json_text = response.text.strip()
            parsed_result = json.loads(json_text)
            
            # Validate the AI's response against the LLM-specific schema
            llm_output = LLMStructuredOutput(**parsed_result)

        except (json.JSONDecodeError, ValueError) as e:
            print(f"Failed to parse AI response: {e}. Raw response: {response.text}")
            raise HTTPException(
                status_code=500,
                detail=f"AI returned invalid JSON structure: {e}"
            )
        
        # Calculate theoverall score
        total_earned_score = sum(item.score for item in llm_output.criteria_breakdown)
        total_max_score = sum(item.max_score for item in llm_output.criteria_breakdown)
        
        # The overall score is simply the sum of the earned points if max total is 100
        
        if total_max_score == 0:
             # Handle edge case where no max scores were assigned
             overall_score = 0
        elif total_max_score != 100:
             # Scale the score to 100 if the total max score is not 100
             overall_score = round((total_earned_score / total_max_score) * 100)
        else:
             # Most common case: total max score is 100
             overall_score = total_earned_score


        # final response object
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

# Run on Local Machine
if __name__ == "__main__":
    print("Starting Uvicorn server...")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)