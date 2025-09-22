"""
ExpressMe Backend Server
Handles Gmail authentication, training orchestration, and inference
"""
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any, Optional
import modal
import hashlib
import uuid
from datetime import datetime

app = FastAPI(
    title="ExpressMe API",
    description="Personalized email generation service",
    version="1.0.0"
)

# CORS middleware - update origins for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request models
class GmailAuthRequest(BaseModel):
    access_token: str

class TrainModelRequest(BaseModel):
    max_emails: int = 500

class GenerateEmailRequest(BaseModel):
    prompt: str
    max_tokens: int = 200

# Storage for user sessions (use database in production)
user_sessions = {}
training_jobs = {}

def generate_user_id(access_token: str) -> str:
    """Generate consistent user ID from access token"""
    return hashlib.sha256(access_token.encode()).hexdigest()[:16]

@app.post("/api/auth/gmail")
async def authenticate_gmail(request: GmailAuthRequest):
    """Authenticate with Gmail and create user session"""
    try:
        # Generate user ID
        user_id = generate_user_id(request.access_token)
        session_id = str(uuid.uuid4())
        
        # Store session
        user_sessions[session_id] = {
            "user_id": user_id,
            "gmail_token": {
                "access_token": request.access_token,
                "refresh_token": None
            },
            "created_at": datetime.utcnow(),
            "model_trained": False
        }
        
        return {
            "session_id": session_id,
            "user_id": user_id,
            "status": "authenticated"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/train/{session_id}")
async def start_training(session_id: str, request: TrainModelRequest):
    """Start model training for a user"""
    if session_id not in user_sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    session = user_sessions[session_id]
    user_id = session["user_id"]
    
    # Check if already training
    if user_id in training_jobs and training_jobs[user_id]["status"] == "training":
        return {"status": "already_training", "job_id": training_jobs[user_id]["job_id"]}
    
    try:
        # Import Modal functions
        from modal_training import extract_and_prepare_emails, train_personalized_model
        
        job_id = str(uuid.uuid4())
        training_jobs[user_id] = {
            "job_id": job_id,
            "status": "extracting",
            "started_at": datetime.utcnow()
        }
        
        # Start extraction
        extraction_result = extract_and_prepare_emails.remote(
            user_id=user_id,
            gmail_token=session["gmail_token"],
            max_emails=request.max_emails
        )
        
        if extraction_result["status"] != "success":
            training_jobs[user_id]["status"] = "failed"
            return {"status": "extraction_failed", "error": extraction_result.get("error")}
        
        # Start training
        training_jobs[user_id]["status"] = "training"
        training_result = train_personalized_model.remote(
            user_id=user_id,
            load_from_extraction=True
        )
        
        # Update status
        training_jobs[user_id]["status"] = "completed"
        training_jobs[user_id]["completed_at"] = datetime.utcnow()
        session["model_trained"] = True
        
        return {
            "status": "success",
            "job_id": job_id,
            "extraction": extraction_result,
            "training": training_result
        }
        
    except Exception as e:
        training_jobs[user_id]["status"] = "failed"
        training_jobs[user_id]["error"] = str(e)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/training/status/{session_id}")
async def get_training_status(session_id: str):
    """Get training status for a user"""
    if session_id not in user_sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    user_id = user_sessions[session_id]["user_id"]
    
    if user_id not in training_jobs:
        return {"status": "not_started"}
    
    return training_jobs[user_id]

@app.post("/api/generate/{session_id}")
async def generate_email(session_id: str, request: GenerateEmailRequest):
    """Generate an email using the trained model"""
    if session_id not in user_sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    session = user_sessions[session_id]
    user_id = session["user_id"]
    
    if not session.get("model_trained"):
        raise HTTPException(status_code=400, detail="Model not trained yet")
    
    try:
        # Import Modal inference
        from modal_training import InferenceService
        
        inference = InferenceService()
        result = inference.generate.remote(
            user_id=user_id,
            prompt=request.prompt,
            max_tokens=request.max_tokens
        )
        
        return {
            "generated_text": result["generated_text"],
            "generation_time": result.get("generation_time")
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)