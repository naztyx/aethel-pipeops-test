import pytest
import json
from unittest.mock import Mock, patch, MagicMock
from fastapi.testclient import TestClient
import sys
import os

# Add the parent directory to the path so we can import main
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Mock environment variables before importing main
with patch.dict(os.environ, {
    'GEMINI_API_KEY': 'test-api-key',
    'MODEL_NAME': 'gemini-2.5-flash',
    'PROJECT_ID': 'test-project',
    'DATASET_ID': 'test-dataset',
    'GCP_KEY': '{"type": "service_account", "project_id": "test", "private_key": "test", "client_email": "test@test.com"}'
}):
    from main import app, client

# Create test client
test_client = TestClient(app)

class TestHealthEndpoint:
    def test_health_check_success(self):
        """Test health check endpoint when services are healthy"""
        with patch('main.client', MagicMock()):
            with patch('main.bigquery.Client') as mock_bq_client:
                mock_bq_instance = MagicMock()
                mock_bq_client.return_value = mock_bq_instance
                mock_bq_instance.query.return_value.result.return_value = []
                
                with patch('main.bq', mock_bq_instance):
                    response = test_client.get("/health")
                    assert response.status_code == 200
                    data = response.json()
                    assert data["status"] == "healthy"
                    assert "services" in data
                    assert "gemini_ai" in data["services"]
                    assert "bigquery" in data["services"]
    
    def test_health_check_no_client(self):
        """Test health check when AI client is not available"""
        with patch('main.client', None):
            response = test_client.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "unhealthy"
            assert "AI client not initialized" in data["reason"]
    
    def test_health_check_bigquery_error(self):
        """Test health check when BigQuery connection fails"""
        with patch('main.client', MagicMock()):
            with patch('main.bq') as mock_bq:
                mock_bq.query.side_effect = Exception("BigQuery connection failed")
                
                response = test_client.get("/health")
                assert response.status_code == 200
                data = response.json()
                assert data["status"] == "unhealthy"
                assert "BigQuery connection failed" in data["reason"]

class TestGradeEndpoint:
    def test_grade_assignment_no_client(self):
        """Test grading when AI client is not available"""
        with patch('main.client', None):
            payload = {
                "question": "Test question",
                "assignment_text": "Test answer",
                "rubric": "Test rubric (100 pts)"
            }
            
            response = test_client.post("/grade", json=payload)
            assert response.status_code == 503
            assert "AI Service Not Available" in response.json()["detail"]
    
    @patch('main.client')
    @patch('main.fetch_existing_qna')
    def test_grade_assignment_success(self, mock_fetch_qna, mock_client):
        """Test successful grading flow"""
        # Mock RAG data
        mock_fetch_qna.return_value = {
            "Test question": "Expected answer from RAG"
        }
        
        # Mock AI response
        mock_response = Mock()
        mock_response.text = json.dumps({
            "feedback_summary": "Good work overall",
            "criteria_breakdown": [
                {
                    "criteria_name": "Accuracy",
                    "max_score": 50,
                    "score": 40,
                    "feedback": "Good understanding"
                },
                {
                    "criteria_name": "Clarity", 
                    "max_score": 50,
                    "score": 35,
                    "feedback": "Could be clearer"
                }
            ],
            "anomaly_flag": False
        })
        
        mock_client.models.generate_content.return_value = mock_response
        
        payload = {
            "question": "Test question",
            "assignment_text": "Test answer",
            "rubric": "Grade on Accuracy (50 pts), Clarity (50 pts)"
        }
        
        response = test_client.post("/grade", json=payload)
        assert response.status_code == 200
        
        data = response.json()
        assert data["overall_score"] == 75  # 40 + 35
        assert data["feedback_summary"] == "Good work overall"
        assert len(data["criteria_breakdown"]) == 2
        assert data["anomaly_flag"] == False
    
    @patch('main.client')
    @patch('main.fetch_existing_qna')
    def test_grade_assignment_with_expected_answer(self, mock_fetch_qna, mock_client):
        """Test grading with instructor's expected answer"""
        mock_fetch_qna.return_value = {
            "Test question": "RAG answer"
        }
        
        mock_response = Mock()
        mock_response.text = json.dumps({
            "feedback_summary": "Excellent work",
            "criteria_breakdown": [
                {
                    "criteria_name": "Content",
                    "max_score": 100,
                    "score": 90,
                    "feedback": "Comprehensive answer"
                }
            ],
            "anomaly_flag": False
        })
        
        mock_client.models.generate_content.return_value = mock_response
        
        payload = {
            "question": "Test question",
            "assignment_text": "Detailed answer",
            "rubric": "Content (100 pts)",
            "expected_answer": "Instructor's expected answer"
        }
        
        response = test_client.post("/grade", json=payload)
        assert response.status_code == 200
        
        data = response.json()
        assert data["overall_score"] == 90
    
    @patch('main.client')
    @patch('main.fetch_existing_qna')
    def test_grade_assignment_invalid_json_response(self, mock_fetch_qna, mock_client):
        """Test handling of invalid JSON response from AI"""
        mock_fetch_qna.return_value = {"Test": "Answer"}
        
        mock_response = Mock()
        mock_response.text = "Invalid JSON response"
        
        mock_client.models.generate_content.return_value = mock_response
        
        payload = {
            "question": "Test question",
            "assignment_text": "Test answer", 
            "rubric": "Test (100 pts)"
        }
        
        response = test_client.post("/grade", json=payload)
        assert response.status_code == 500
        assert "AI returned invalid JSON structure" in response.json()["detail"]
    
    @patch('main.client')
    @patch('main.fetch_existing_qna')
    def test_grade_assignment_ai_error(self, mock_fetch_qna, mock_client):
        """Test handling of AI service errors"""
        mock_fetch_qna.return_value = {"Test": "Answer"}
        mock_client.models.generate_content.side_effect = Exception("AI service error")
        
        payload = {
            "question": "Test question",
            "assignment_text": "Test answer",
            "rubric": "Test (100 pts)"
        }
        
        response = test_client.post("/grade", json=payload)
        assert response.status_code == 500
        assert "Internal Server Error during AI call" in response.json()["detail"]

class TestUtilityFunctions:
    def test_remove_additional_properties_dict(self):
        """Test removal of additionalProperties from dict"""
        from main import remove_additional_properties
        
        schema = {
            "type": "object",
            "additionalProperties": True,
            "properties": {
                "name": {"type": "string", "additionalProperties": False}
            }
        }
        
        result = remove_additional_properties(schema)
        assert "additionalProperties" not in result
        assert "additionalProperties" not in result["properties"]["name"]
    
    def test_remove_additional_properties_list(self):
        """Test removal of additionalProperties from list"""
        from main import remove_additional_properties
        
        schema = [
            {"additionalProperties": True, "type": "string"},
            {"additionalProperties": False, "type": "number"}
        ]
        
        result = remove_additional_properties(schema)
        assert all("additionalProperties" not in item for item in result)
    
    @patch('main.bq')
    def test_fetch_existing_qna(self, mock_bq):
        """Test fetching existing Q&A from BigQuery"""
        from main import fetch_existing_qna
        
        # Mock BigQuery response
        mock_row1 = Mock()
        mock_row1.question = "Question 1"
        mock_row1.answer = "Answer 1"
        
        mock_row2 = Mock()
        mock_row2.question = "Question 2" 
        mock_row2.answer = "Answer 2"
        
        mock_bq.query.return_value.result.return_value = [mock_row1, mock_row2]
        
        result = fetch_existing_qna()
        assert result == {
            "Question 1": "Answer 1",
            "Question 2": "Answer 2"
        }

class TestModels:
    def test_grading_request_model(self):
        """Test GradingRequest model validation"""
        from main import GradingRequest
        
        # Valid request
        request = GradingRequest(
            question="Test question",
            assignment_text="Test answer",
            rubric="Test rubric (100 pts)"
        )
        assert request.question == "Test question"
        assert request.expected_answer is None
        
        # With expected answer
        request_with_answer = GradingRequest(
            question="Test question",
            assignment_text="Test answer", 
            rubric="Test rubric (100 pts)",
            expected_answer="Expected answer"
        )
        assert request_with_answer.expected_answer == "Expected answer"
    
    def test_criteria_breakdown_item_model(self):
        """Test CriteriaBreakdownItem model"""
        from main import CriteriaBreakdownItem
        
        item = CriteriaBreakdownItem(
            criteria_name="Accuracy",
            max_score=50,
            score=40,
            feedback="Good work"
        )
        assert item.criteria_name == "Accuracy"
        assert item.max_score == 50
        assert item.score == 40
    
    def test_grading_result_model(self):
        """Test GradingResult model"""
        from main import GradingResult, CriteriaBreakdownItem
        
        breakdown = [
            CriteriaBreakdownItem(
                criteria_name="Content",
                max_score=100,
                score=85,
                feedback="Excellent understanding"
            )
        ]
        
        result = GradingResult(
            overall_score=85,
            feedback_summary="Great work!",
            criteria_breakdown=breakdown,
            anomaly_flag=False
        )
        
        assert result.overall_score == 85
        assert result.feedback_summary == "Great work!"
        assert len(result.criteria_breakdown) == 1
        assert result.anomaly_flag == False

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--cov=main", "--cov-report=html", "--cov-report=term"])
