import base64
import binascii
import io
import json
import os
from datetime import datetime
from typing import List

import cv2
import numpy as np
from deepface import DeepFace
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

# --- Pydantic Models for API data structure ---
class UserRegistration(BaseModel):
    name: str
    student_id: str
    photo_base_64: str

class MarkAttendanceRequest(BaseModel):
    photo_base_64: str

class UserResponse(BaseModel):
    name: str
    student_id: str

class AttendanceRecordResponse(BaseModel):
    name: str
    student_id: str
    timestamp: str
    date: str

# --- Initialize FastAPI App ---
app = FastAPI(
    title="Face Recognition Attendance API",
    description="API for handling user registration and attendance marking using face recognition.",
    version="1.1.0-stable",
)

# --- CORS Middleware ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Static Files (serve frontend at /ui) ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app.mount(
    "/ui",
    StaticFiles(directory=BASE_DIR, html=True),
    name="ui",
)

# --- Persistent JSON Database ---
DB_USERS_FILE = "users.json"
DB_ATTENDANCE_FILE = "attendance.json"

def load_database(file_path):
    if not os.path.exists(file_path):
        return []
    try:
        with open(file_path, 'r') as f:
            content = f.read()
            if not content:
                return []
            return json.loads(content)
    except (json.JSONDecodeError, FileNotFoundError):
        return []

def save_database(file_path, data):
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=4)

db_users = load_database(DB_USERS_FILE)
db_attendance = load_database(DB_ATTENDANCE_FILE)

# --- Helper Functions ---
def base64_to_image(base64_string):
    # Basic validation
    if not base64_string or not isinstance(base64_string, str):
        raise HTTPException(status_code=400, detail="Invalid image payload.")

    try:
        # Support data URL prefix
        if "," in base64_string:
            base64_string = base64_string.split(',')[1]

        # Strict base64 validation
        img_data = base64.b64decode(base64_string, validate=True)
        if not img_data:
            raise HTTPException(status_code=400, detail="Empty image data.")

        pil_image = Image.open(io.BytesIO(img_data))
        pil_image.load()  # ensure image is fully decoded
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    except (binascii.Error, ValueError):  # invalid base64
        raise HTTPException(status_code=400, detail="Image is not valid base64.")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Could not decode image. Please recapture and try again.")
    except HTTPException:
        raise
    except Exception:
        # Fallback for any other decoding errors
        raise HTTPException(status_code=400, detail="Invalid image data.")

def get_face_embedding(image):
    try:
        embedding_objs = DeepFace.represent(
            img_path=image,
            model_name='Facenet512',
            enforce_detection=True,
            detector_backend='opencv'
        )
        if len(embedding_objs) == 1:
            return embedding_objs[0]['embedding']
        return None
    except Exception as e:
        print(f"Error in face embedding: {e}")
        return None

# --- API Endpoints ---
@app.get("/")
def read_root():
    return {"status": "API is running"}

@app.post("/register", status_code=201)
def register_user(user_data: UserRegistration):
    # This logic re-loads from file every time to ensure it has the latest data
    current_users = load_database(DB_USERS_FILE)
    if any(u['student_id'] == user_data.student_id for u in current_users):
        raise HTTPException(status_code=400, detail="Student ID already registered.")
    image = base64_to_image(user_data.photo_base_64)
    embedding = get_face_embedding(image)
    if embedding is None:
        raise HTTPException(status_code=400, detail="Could not detect a single face in the photo. Please try again.")
    new_user = {
        "name": user_data.name,
        "student_id": user_data.student_id,
        "embedding": embedding
    }
    current_users.append(new_user)
    save_database(DB_USERS_FILE, current_users)
    return {"message": f"User '{user_data.name}' registered successfully."}

@app.post("/mark-attendance")
def mark_attendance(request: MarkAttendanceRequest):
    current_users = load_database(DB_USERS_FILE)
    db_attendance = load_database(DB_ATTENDANCE_FILE)
    if not current_users:
        raise HTTPException(status_code=404, detail="No users registered in the system.")
    
    image = base64_to_image(request.photo_base_64)
    live_embedding = get_face_embedding(image)
    if live_embedding is None:
        raise HTTPException(status_code=400, detail="Could not detect a single face.")

    best_match_user = None
    min_distance = float('inf')

    for user in current_users:
        stored_embedding = np.array(user['embedding'])
        live_embedding_np = np.array(live_embedding)
        
        dot_product = np.dot(stored_embedding, live_embedding_np)
        norm_stored = np.linalg.norm(stored_embedding)
        norm_live = np.linalg.norm(live_embedding_np)
        similarity = dot_product / (norm_stored * norm_live)
        distance = 1 - similarity

        if distance < min_distance:
            min_distance = distance
            best_match_user = user

    MATCH_THRESHOLD = 0.5 

    if min_distance > MATCH_THRESHOLD:
        print(f"Match failed. Minimum distance was {min_distance}, which is greater than the threshold {MATCH_THRESHOLD}.")
        raise HTTPException(status_code=404, detail="Face not recognized. User not found.")

    today_str = datetime.now().strftime("%Y-%m-%d")
    if any(rec['student_id'] == best_match_user['student_id'] and rec['date'] == today_str for rec in db_attendance):
        raise HTTPException(status_code=400, detail=f"Attendance already marked today for {best_match_user['name']}.")
    
    new_record = {
        "name": best_match_user['name'],
        "student_id": best_match_user['student_id'],
        "timestamp": datetime.now().isoformat(),
        "date": today_str
    }
    db_attendance.append(new_record)
    save_database(DB_ATTENDANCE_FILE, db_attendance)
    return {"message": f"Attendance marked for {best_match_user['name']}."}

@app.get("/users", response_model=List[UserResponse])
def get_all_users():
    return load_database(DB_USERS_FILE)

@app.get("/attendance", response_model=List[AttendanceRecordResponse])
def get_attendance_records():
    return load_database(DB_ATTENDANCE_FILE)

# New: Delete a user by student_id
@app.delete("/users/{student_id}")
def delete_user(student_id: str):
    current_users = load_database(DB_USERS_FILE)
    original_len = len(current_users)
    current_users = [u for u in current_users if u.get('student_id') != student_id]
    if len(current_users) == original_len:
        raise HTTPException(status_code=404, detail="User not found.")
    save_database(DB_USERS_FILE, current_users)
    return {"message": "User deleted successfully."}

# New: Export attendance as Excel
@app.get("/attendance/export")
def export_attendance_excel():
    records = load_database(DB_ATTENDANCE_FILE)

    # Try to export as Excel first
    try:
        import openpyxl
        from openpyxl.utils import get_column_letter
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Attendance"

        headers = ["Name", "Student ID", "Date", "Timestamp"]
        ws.append(headers)

        # Header styling
        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="374151", end_color="374151", fill_type="solid")  # gray-700
        thin = Side(border_style="thin", color="4B5563")  # gray-600
        header_border = Border(left=thin, right=thin, top=thin, bottom=thin)
        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=1, column=col_idx)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = header_border

        for rec in records:
            name = rec.get('name', '')
            sid = rec.get('student_id', '')
            date_str = rec.get('date', '')
            ts_str = rec.get('timestamp', '')

            # Try to parse date and timestamp
            date_cell_value = date_str
            ts_cell_value = ts_str
            try:
                from datetime import datetime as _dt
                if date_str:
                    date_cell_value = _dt.fromisoformat(date_str)
                if ts_str:
                    ts_cell_value = _dt.fromisoformat(ts_str)
            except Exception:
                pass

            ws.append([name, sid, date_cell_value, ts_cell_value])

        # Freeze header and enable filter
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions

        # Autosize columns and apply formats
        for col_idx, header in enumerate(headers, start=1):
            column_letter = get_column_letter(col_idx)
            max_len = len(header)
            for row in ws.iter_rows(min_col=col_idx, max_col=col_idx, min_row=2):
                cell_value = row[0].value
                if cell_value is None:
                    continue
                max_len = max(max_len, len(str(cell_value)))
            ws.column_dimensions[column_letter].width = max_len + 2

            # Number formats
            if header == "Date":
                for cell in ws[column_letter][1:]:  # skip header
                    if hasattr(cell.value, 'year'):
                        cell.number_format = "yyyy-mm-dd"
            if header == "Timestamp":
                for cell in ws[column_letter][1:]:
                    if hasattr(cell.value, 'year'):
                        cell.number_format = "yyyy-mm-dd hh:mm:ss"

        bio = io.BytesIO()
        wb.save(bio)
        bio.seek(0)

        filename = f"attendance_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        return StreamingResponse(
            bio,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": f"attachment; filename={filename}"
            },
        )
    except Exception:
        # Fallback: generate CSV if openpyxl is not available
        import csv
        import io as _io
        csv_buffer = _io.StringIO()
        writer = csv.writer(csv_buffer)
        writer.writerow(["Name", "Student ID", "Date", "Timestamp"])
        for rec in records:
            writer.writerow([
                rec.get('name', ''),
                rec.get('student_id', ''),
                rec.get('date', ''),
                rec.get('timestamp', ''),
            ])
        csv_bytes = _io.BytesIO(csv_buffer.getvalue().encode('utf-8'))
        filename = f"attendance_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        return StreamingResponse(
            csv_bytes,
            media_type="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename={filename}"
            },
        )
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
