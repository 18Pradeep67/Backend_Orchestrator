# File: main.py
# Environment: backendenv
# Purpose: Main Orchestrator Backend

import os
import shutil
import uuid
from pathlib import Path as PPath  # Renamed to PPath to avoid conflict
import asyncio
import subprocess  # Use standard subprocess for FFmpeg
import uvicorn
import cv2
import numpy as np
import httpx
import json
import io
import fitz  # PyMuPDF
from contextlib import asynccontextmanager
from typing import Optional, Dict, Any, List
import traceback  # For detailed error logging

from fastapi import (
    FastAPI,
    File,
    UploadFile,
    HTTPException,
    BackgroundTasks,
    WebSocket,
    WebSocketDisconnect,
    Request,
    Path  # This is for URL Path parameters
)
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

# --- Try importing Whisper ---
try:
    import whisper
    WHISPER_AVAILABLE = True
    print("Whisper library found.")
except ImportError:
    print("⚠️ Whisper library not found. Transcription will be disabled.")
    print("   Install with: pip install openai-whisper")
    WHISPER_AVAILABLE = False
except Exception as e:
    print(f"❌ Error importing Whisper: {e}")
    WHISPER_AVAILABLE = False

# --- Configuration ---
UPLOAD_DIR = PPath("temp_uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RASA_WEBHOOK_URL = "http://localhost:5005/webhooks/rest/webhook"

# --- Microservice URLs ---
EMOTIEFFLIB_API_URL = "https://126634509787.ngrok-free.app/analyze_video"
WAV2VEC2_API_URL = "http://localhost:8002/analyze_audio"

ACTIVE_CONNECTIONS: Dict[str, WebSocket] = {}
whisper_model: Optional[Any] = None 


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models when the application starts
    global whisper_model
    if WHISPER_AVAILABLE:
        try:
            model_size = "base"
            print(f"⏳ Loading Whisper model '{model_size}'...")
            whisper_model = whisper.load_model(model_size)
            print(f"✅ Whisper model '{model_size}' loaded.")
        except Exception as e:
            print(f"❌ Error loading Whisper model: {e}")
            whisper_model = None

    yield
    print("Shutting down main backend...")


app = FastAPI(lifespan=lifespan)

# --- Helper: PDF Parser ---
def parse_pdf_from_memory(file_bytes: bytes) -> str:
    """Parses a PDF file from in-memory bytes and returns its text."""
    try:
        doc = fitz.open(stream=io.BytesIO(file_bytes), filetype="pdf")
        text = "".join(page.get_text() for page in doc)
        doc.close()
        print("PDF parsing successful.")
        return text
    except Exception as e:
        print(f"❌ Error parsing PDF: {e}")
        return ""

# --- Helper: Audio Extraction (Synchronous Version) ---
def extract_audio_sync(video_path: PPath, audio_path: PPath, file_id: str) -> bool:
    """
    Extracts audio from video using a standard blocking subprocess.
    This function is designed to be run in an executor thread.
    """
    print(f"[{file_id}] Starting audio extraction (in thread)...")
    command = [
        "ffmpeg",
        "-i", str(video_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        str(audio_path),
        '-y'  # Overwrite output file if it exists
    ]
    try:
        # Use subprocess.run, which is blocking
        result = subprocess.run(
            command,
            capture_output=True,  # Capture stdout/stderr
            text=True,            # Decode as text
            check=True            # Raise error if ffmpeg fails
        )
        print(f"[{file_id}] ✅ Audio extracted successfully: {audio_path.name}")
        return True

    except FileNotFoundError:
        print("❌ FFmpeg Error: 'ffmpeg' command not found.")
        return False
    except subprocess.CalledProcessError as e:
        # This triggers if 'check=True' fails
        print(f"[{file_id}] ❌ FFmpeg Error (Code: {e.returncode}):\n{e.stderr}")
        return False
    except Exception as e:
        print(f"[{file_id}] ❌ Unexpected error during audio extraction:")
        traceback.print_exc()  # Print full traceback
        return False

# --- Whisper Transcription Function ---
async def run_whisper(audio_path: PPath, file_id: str) -> Optional[str]:
    global whisper_model
    if not whisper_model:
        print(f"[{file_id}] ⚠️ Whisper model not loaded. Skipping transcription.")
        return None
    print(f"[{file_id}] 🎤 Starting Whisper transcription for {audio_path.name}")
    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None, lambda: whisper_model.transcribe(str(audio_path))
        )
        transcript = result.get("text", "").strip()
        print(f"[{file_id}] ✅ Whisper transcription complete.")
        return transcript
    except Exception as e:
        print(f"[{file_id}] ❌ Error during Whisper transcription: {e}")
        traceback.print_exc()
        return None

# --- Microservice Call: Wav2Vec2 ---
# --- Microservice Call: Wav2Vec2 ---
async def run_wav2vec2(audio_path: PPath, file_id: str) -> dict:
    print(f"[{file_id}] ➡️ Sending audio to Wav2Vec2 service...")
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            with open(audio_path, "rb") as f:
                files = {"audio": (audio_path.name, f, "audio/wav")}
                response = await client.post(WAV2VEC2_API_URL, files=files)
            response.raise_for_status()
            result = response.json()
            print(f"[{file_id}] ✅ Wav2Vec2 analysis complete.")
            return result

    except httpx.ConnectError:
        print(f"[{file_id}] ❌ ERROR: Could not connect to Wav2Vec2 service at {WAV2VEC2_API_URL}")
        print("   - Is 'w2v_server.py' running in 'w2v_env' on port 8002?")
        return {"status": "error_connecting_service"} # <-- RETURN the error
    except httpx.ReadTimeout:
        print(f"[{file_id}] ❌ ERROR: Timed out waiting for Wav2Vec2 service.")
        return {"status": "error_timeout"}
    except httpx.HTTPStatusError as e:
         print(f"[{file_id}] ❌ ERROR: Wav2Vec2 service returned error {e.response.status_code}")
         return {"status": "error_service_failed", "detail": e.response.text}
    except Exception as e:
        print(f"[{file_id}] ❌ ERROR: Unexpected error calling Wav2Vec2 service: {e}")
        return {"status": "error_unknown"}

# --- Microservice Call: EmotiEffLib ---
# --- Microservice Call: EmotiEffLib ---
async def run_emotiefflib_video(video_path: PPath, file_id: str) -> dict:
    print(f"[{file_id}] ➡️ Sending video to EmotiEffLib service...")
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            with open(video_path, "rb") as f:
                files = {"video": (video_path.name, f, "video/webm")}
                response = await client.post(EMOTIEFFLIB_API_URL, files=files)
            response.raise_for_status()
            result = response.json()
            print(f"[{file_id}] ✅ EmotiEffLib analysis complete.")
            return result
            
    except httpx.ConnectError:
        print(f"[{file_id}] ❌ ERROR: Could not connect to EmotiEffLib service at {EMOTIEFFLIB_API_URL}")
        print("   - Is 'emotieff_server.py' running in 'emotienv' on port 8001?")
        return {"status": "error_connecting_service"} # <-- RETURN the error
    except httpx.ReadTimeout:
        print(f"[{file_id}] ❌ ERROR: Timed out waiting for EmotiEffLib service.")
        return {"status": "error_timeout"}
    except httpx.HTTPStatusError as e:
         print(f"[{file_id}] ❌ ERROR: EmotiEffLib service returned error {e.response.status_code}")
         return {"status": "error_service_failed", "detail": e.response.text}
    except Exception as e:
        print(f"[{file_id}] ❌ ERROR: Unexpected error calling EmotiEffLib service: {e}")
        return {"status": "error_unknown"}

# --- RASA Helper: Send Message to RASA ---
# --- RASA Helper: Send Message to RASA (async using httpx) ---
async def send_to_rasa(payload: dict, file_id: str):
    """
    Sends data to RASA and handles the response.
    
    If RASA's callback_url is set, RASA's response here will be empty.
    If callback_url is NOT set, RASA's response here will contain the bot's reply.
    This function handles BOTH cases.
    """
    print(f"[{file_id}] 📨 Sending data to RASA: {RASA_WEBHOOK_URL}")
    print(f"[{file_id}]   - Payload: {json.dumps(payload, indent=2)}")
    
    user_id = payload.get("sender") # Get the user_id for the WebSocket

    async with httpx.AsyncClient(timeout=180.0) as client:
        try:
            response = await client.post(RASA_WEBHOOK_URL, json=payload)
            response.raise_for_status() # Raise error for 4xx/5xx
            print(f"[{file_id}]   - RASA responded with status: {response.status_code}")

            # --- ⭐️ NEW LOGIC ⭐️ ---
            # Check if RASA sent the reply back directly
            rasa_responses = response.json()
            
            if rasa_responses:
                print(f"[{file_id}] 📞 Received DIRECT response from RASA (callback likely not set).")
                for message in rasa_responses:
                    if not message or not user_id:
                        continue
                    sender = message.get("sender_id", "AI_Interviewer")
                    # Manually push this reply to the frontend
                    await notify_frontend(user_id, {"type": "bot_message", "sender": sender, "data": message})
            else:
                # Response was empty (e.g., []), which means the callback IS working
                # and will send the reply to /rasa_callback separately.
                print(f"[{file_id}]   - RASA returned empty response (waiting for callback).")
            # --- ⭐️ END NEW LOGIC ⭐️ ---

        except httpx.ReadTimeout:
            print(f"[{file_id}] ❌ Error: Timeout sending data to RASA.")
            await notify_frontend(user_id, {"type": "error", "message": "Error: The AI (RASA) timed out."})
        except httpx.RequestError as e:
            print(f"[{file_id}] ❌ Error sending data to RASA: {e}")
            await notify_frontend(user_id, {"type": "error", "message": "Error: Could not connect to the AI (RASA)."})
        except Exception as e:
            print(f"[{file_id}] ❌ Unexpected error calling RASA: {e}")
            await notify_frontend(user_id, {"type": "error", "message": "An unexpected error occurred."})

# --- WebSocket Helper ---
async def notify_frontend(user_id: str, message: dict):
    websocket = ACTIVE_CONNECTIONS.get(user_id)
    if websocket:
        try:
            await websocket.send_json(message)
        except WebSocketDisconnect:
            ACTIVE_CONNECTIONS.pop(user_id, None); print(f"🔌 User disconnected: {user_id}")
        except Exception as e:
            print(f"Error sending WebSocket msg to {user_id}: {e}")

# --- Background Task Orchestrator (Video) ---
async def process_video_data_orchestrator(
    video_path: PPath, audio_path: PPath, file_id: str, user_id: str
):
    print(f"[{file_id}] Background task orchestrator started.")
    results = {"file_id": file_id, "status": "processing"}; await notify_frontend(user_id, {"type": "status_update", "data": results})

    # 1. Extract Audio
    loop = asyncio.get_running_loop()
    audio_extracted = await loop.run_in_executor(
        None, extract_audio_sync, video_path, audio_path, file_id
    )
    if not audio_extracted:
        results["status"] = "error_audio_extraction"; await notify_frontend(user_id, {"type": "status_update", "data": results})
        try: video_path.unlink(missing_ok=True)
        except OSError: pass
        return

    results["audio_file"] = str(audio_path.name); await notify_frontend(user_id, {"type": "status_update", "data": results})

    # 2. Run Analyses in Parallel
    transcript, voice_emotion, facial_emotion = None, None, None
    try:
        task_whisper = asyncio.create_task(run_whisper(audio_path, file_id))
        task_wav2vec2 = asyncio.create_task(run_wav2vec2(audio_path, file_id))
        task_emotiefflib = asyncio.create_task(run_emotiefflib_video(video_path, file_id))
        transcript, voice_emotion, facial_emotion = await asyncio.gather(
            task_whisper, task_wav2vec2, task_emotiefflib
        )
        results["status"] = "analysis_complete"
        results["transcript_preview"] = f"{transcript[:50]}..." if transcript else "N/A"
        await notify_frontend(user_id, {"type": "status_update", "data": results})
    except Exception as e:
        print(f"[{file_id}] ❌ Error during parallel analysis: {e}"); results["status"] = "error_analysis"; await notify_frontend(user_id, {"type": "status_update", "data": results})
        try: video_path.unlink(missing_ok=True)
        except OSError: pass
        try: audio_path.unlink(missing_ok=True)
        except OSError: pass
        return

    # 3. Package and Send to RASA
    if transcript:
        # ❗️❗️ RASA PAYLOAD FIX
        rasa_payload = {
            "sender": user_id,
            "message": transcript, # 'message' is the string
            "metadata": {          # 'metadata' is top-level
                "voice_emotion": voice_emotion or {},
                "facial_emotion_summary": facial_emotion or {},
                "file_id": file_id,
            }
        }
        await send_to_rasa(rasa_payload, file_id)
        results["status"] = "sent_to_rasa"; await notify_frontend(user_id, {"type": "status_update", "data": results})
    else:
        print(f"[{file_id}] ⚠️ Skipping RASA call: Transcription failed or produced empty text.")
        results["status"] = "error_transcription"; await notify_frontend(user_id, {"type": "status_update", "data": results})

    # 4. Cleanup
    print(f"[{file_id}] 🧹 Cleaning up temporary files...")
    try: video_path.unlink(missing_ok=True); print(f"   - Deleted video: {video_path.name}")
    except OSError as e: print(f"   - Warning: Could not delete video {video_path.name}: {e}")
    try: audio_path.unlink(missing_ok=True); print(f"   - Deleted audio: {audio_path.name}")
    except OSError as e: print(f"   - Warning: Could not delete audio {audio_path.name}: {e}")
    print(f"[{file_id}] ✅ Background processing finished.")
    results["status"] = "complete"; await notify_frontend(user_id, {"type": "status_update", "data": results})

# --- Background Task Orchestrator (Audio) ---
async def process_audio_data_orchestrator(
    audio_upload_path: PPath, audio_save_path: PPath, file_id: str, user_id: str
):
    print(f"[{file_id}] Background *AUDIO-ONLY* task orchestrator started.")
    results = {"file_id": file_id, "status": "processing"}; await notify_frontend(user_id, {"type": "status_update", "data": results})

    # 1. Convert/Standardize Audio
    loop = asyncio.get_running_loop()
    audio_standardized = await loop.run_in_executor(
        None, extract_audio_sync, audio_upload_path, audio_save_path, file_id
    )
    if not audio_standardized:
        results["status"] = "error_audio_conversion"; await notify_frontend(user_id, {"type": "status_update", "data": results})
        try: audio_upload_path.unlink(missing_ok=True)
        except OSError: pass
        return

    results["audio_file"] = str(audio_save_path.name); await notify_frontend(user_id, {"type": "status_update", "data": results})

    # 2. Run Analyses in Parallel (Audio tasks only)
    transcript, voice_emotion = None, None
    try:
        task_whisper = asyncio.create_task(run_whisper(audio_save_path, file_id))
        task_wav2vec2 = asyncio.create_task(run_wav2vec2(audio_save_path, file_id))
        transcript, voice_emotion = await asyncio.gather(task_whisper, task_wav2vec2)
        results["status"] = "analysis_complete"
        results["transcript_preview"] = f"{transcript[:50]}..." if transcript else "N/A"
        await notify_frontend(user_id, {"type": "status_update", "data": results})
    except Exception as e:
        print(f"[{file_id}] ❌ Error during parallel audio analysis: {e}"); results["status"] = "error_analysis"; await notify_frontend(user_id, {"type": "status_update", "data": results})
        try: audio_upload_path.unlink(missing_ok=True)
        except OSError: pass
        try: audio_save_path.unlink(missing_ok=True)
        except OSError: pass
        return

    # 3. Package and Send to RASA
    if transcript:
        # ❗️❗️ RASA PAYLOAD FIX
        rasa_payload = {
            "sender": user_id,
            "message": transcript, # 'message' is the string
            "metadata": {          # 'metadata' is top-level
                "voice_emotion": voice_emotion or {},
                "facial_emotion_summary": {"status": "audio_only_submission"},
                "file_id": file_id
            }
        }
        await send_to_rasa(rasa_payload, file_id)
        results["status"] = "sent_to_rasa"; await notify_frontend(user_id, {"type": "status_update", "data": results})
    else:
        print(f"[{file_id}] ⚠️ Skipping RASA call: Transcription failed or produced empty text.")
        results["status"] = "error_transcription"; await notify_frontend(user_id, {"type": "status_update", "data": results})

    # 4. Cleanup
    print(f"[{file_id}] 🧹 Cleaning up temporary files...")
    try: audio_upload_path.unlink(missing_ok=True); print(f"   - Deleted audio (original): {audio_upload_path.name}")
    except OSError as e: print(f"   - Warning: Could not delete audio {audio_upload_path.name}: {e}")
    try: audio_save_path.unlink(missing_ok=True); print(f"   - Deleted audio (converted): {audio_save_path.name}")
    except OSError as e: print(f"   - Warning: Could not delete audio {audio_save_path.name}: {e}")
    print(f"[{file_id}] ✅ Background *AUDIO-ONLY* processing finished.")
    results["status"] = "complete"; await notify_frontend(user_id, {"type": "status_update", "data": results})


# --- Endpoint: Start Interview (PDFs) ---
@app.post("/api/start_interview_files/{user_id}")
async def start_interview_files(
    user_id: str = Path(..., title="User ID"),
    resume: UploadFile = File(..., description="The candidate's PDF resume"),
    jd: UploadFile = File(..., description="The PDF Job Description")
):
    print(f"[{user_id}] Received START request with file uploads.")
    resume_bytes = await resume.read(); jd_bytes = await jd.read()
    print(f"[{user_id}] Parsing resume..."); resume_text = parse_pdf_from_memory(resume_bytes)
    print(f"[{user_id}] Parsing JD..."); jd_text = parse_pdf_from_memory(jd_bytes)
    if not resume_text or not jd_text: raise HTTPException(status_code=400, detail="Could not parse one or both PDF files.")

    rasa_payload = {
        "sender": user_id,
        "message": "start the interview",
        "metadata": { # 'metadata' is top-level
            "resume_text": resume_text,
            "jd_text": jd_text
        }
    }
    
    print(f"[{user_id}] Sending START payload to RASA...")
    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(RASA_WEBHOOK_URL, json=rasa_payload)
            response.raise_for_status() 
            rasa_responses = response.json()
            print(f"[{user_id}] RASA responded: {rasa_responses}")
            return rasa_responses
    except httpx.ConnectError:
        print(f"[{user_id}] ❌ RASA Error: Connection refused. Is 'rasa run --enable-api' running on port 5005?")
        raise HTTPException(status_code=503, detail=f"Could not connect to RASA server at {RASA_WEBHOOK_URL}")
    except httpx.ReadTimeout:
        print(f"[{user_id}] ❌ RASA Error: Request timed out. Is 'rasa run actions' running and responding?")
        raise HTTPException(status_code=504, detail="Request to RASA timed out (is the action server stuck?)")
    except httpx.HTTPStatusError as e:
        print(f"[{user_id}] ❌ RASA Error: RASA returned status {e.response.status_code}")
        raise HTTPException(status_code=502, detail=f"RASA server returned an error: {e.response.text}")
    except Exception as e:
        print(f"[{user_id}] ❌ An unexpected error occurred: {e}")
        raise HTTPException(status_code=500, detail="An internal server error occurred.")


# --- Endpoint: Submit Answer (Video) ---
@app.post("/api/submit_answer/{user_id}")
async def submit_answer(
    user_id: str, background_tasks: BackgroundTasks, video: UploadFile = File(...)
):
    if not video.content_type.startswith("video/"): raise HTTPException(status_code=400, detail="Invalid file type.")
    file_id = str(uuid.uuid4()); print(f"[{file_id}] Received upload for user '{user_id}': '{video.filename}'")
    video_extension = PPath(video.filename).suffix or ".webm"
    video_save_path = UPLOAD_DIR / f"{file_id}{video_extension}"
    audio_save_path = UPLOAD_DIR / f"{file_id}.wav"
    try:
        with video_save_path.open("wb") as buffer: shutil.copyfileobj(video.file, buffer)
        print(f"[{file_id}] 📹 Video saved: {video_save_path.name}")
    except Exception as e: print(f"[{file_id}] ❌ Error saving video file: {e}"); raise HTTPException(status_code=500, detail="Could not save video file.")
    finally: await video.close()

    background_tasks.add_task(
        process_video_data_orchestrator, video_save_path, audio_save_path, file_id, user_id
    )
    
    print(f"[{file_id}] ✅ Request accepted. Processing scheduled for user '{user_id}'.")
    return {"message": "Video upload accepted. Processing started.", "file_id": file_id}


# --- Endpoint: Submit Answer (Audio) ---
@app.post("/api/submit_answer_audio/{user_id}")
async def submit_answer_audio(
    user_id: str, 
    background_tasks: BackgroundTasks, 
    audio: UploadFile = File(...)
):
    if not (audio.content_type.startswith("audio/") or audio.content_type == "application/octet-stream"):
        raise HTTPException(status_code=400, detail=f"Invalid file type: {audio.content_type}. Please upload an audio file.")

    file_id = str(uuid.uuid4()); print(f"[{file_id}] Received AUDIO upload for user '{user_id}': '{audio.filename}'")
    
    audio_upload_path = UPLOAD_DIR / f"{file_id}_original{PPath(audio.filename).suffix or '.tmp'}"
    audio_save_path = UPLOAD_DIR / f"{file_id}.wav" 

    try:
        with audio_upload_path.open("wb") as buffer: shutil.copyfileobj(audio.file, buffer)
        print(f"[{file_id}] 🎧 Audio saved temporarily: {audio_upload_path.name}")
    except Exception as e: print(f"[{file_id}] ❌ Error saving audio file: {e}"); raise HTTPException(status_code=500, detail="Could not save audio file.")
    finally: await audio.close()

    background_tasks.add_task(
        process_audio_data_orchestrator, audio_upload_path, audio_save_path, file_id, user_id
    )

    print(f"[{file_id}] ✅ Request accepted. Audio processing scheduled for user '{user_id}'.")
    return {"message": "Audio upload accepted. Processing started.", "file_id": file_id}

# --- API Endpoint: RASA Callback ---
# ❗️❗️ CHANGE: REMOVED /${user_id} from the path
@app.post("/rasa_callback")
async def rasa_callback(request: Request):
    """
    Endpoint for RASA to send ALL bot responses.
    It reads the 'recipient_id' from the JSON body
    to find the correct WebSocket.
    """
    try:
        rasa_data_list = await request.json()
        print(f"📞 Received callback from RASA: {json.dumps(rasa_data_list, indent=2)}")

        if not rasa_data_list:
            print("RASA callback was empty.")
            return {"status": "ok"}

        # ❗️❗️ FIX: Get the user_id from the *message body*, not the URL
        user_id = rasa_data_list[0].get("recipient_id")

        if not user_id:
            print("❌ RASA callback error: No 'recipient_id' found in response.")
            return {"status": "error", "message": "no recipient_id"}

        print(f"Relaying messages to user_id: {user_id}")

        for message in rasa_data_list:
            if not message:
                continue
            sender = message.get("sender_id", "AI_Interviewer")
            # Use the user_id from the JSON to find the correct WebSocket
            await notify_frontend(user_id, {"type": "bot_message", "sender": sender, "data": message})
        
        return {"status": "ok"}
    
    except json.JSONDecodeError:
        print(f"Error decoding JSON from RASA callback")
        raise HTTPException(status_code=400, detail="Invalid JSON from RASA")
    except Exception as e:
        print(f"Error processing RASA callback: {e}")
        traceback.print_exc() # Print full error
        raise HTTPException(status_code=500, detail="Error processing RASA callback")

# --- WebSocket Endpoint ---
@app.websocket("/ws/{user_id}")
async def websocket_endpoint(websocket: WebSocket, user_id: str):
    await websocket.accept(); ACTIVE_CONNECTIONS[user_id] = websocket; print(f"🔌 WebSocket established for user: {user_id}"); await notify_frontend(user_id, {"type": "status", "message": f"Connected as {user_id}"})
    try:
        while True:
            await asyncio.sleep(30) # Keep-alive
    except WebSocketDisconnect: print(f"🔌 WebSocket closed for user: {user_id}"); ACTIVE_CONNECTIONS.pop(user_id, None)
    except Exception as e: print(f"WebSocket error for {user_id}: {e}"); ACTIVE_CONNECTIONS.pop(user_id, None)


# --- WebSocket Test Page ---
templates = Jinja2Templates(directory="templates")
@app.get("/test_ws/{user_id}", response_class=HTMLResponse)
async def get_websocket_test_page(request: Request, user_id: str):
    if not PPath("templates/websocket_test.html").is_file():
        return HTMLResponse(
            "<html><body><h1>Error</h1><p>Template file 'templates/websocket_test.html' not found.</p></body></html>",
            status_code=500,
        )
    return templates.TemplateResponse("websocket_test.html", {"request": request, "user_id": user_id})


# --- Root Endpoint ---
@app.get("/")
async def root(): return {"message": "AI Interview Backend is running!"}


# --- Run Server ---
if __name__ == "__main__":
    print("🚀 Starting FastAPI server on http://localhost:8000")
    uvicorn.run("main:app", host="localhost", port=8000, reload=True)