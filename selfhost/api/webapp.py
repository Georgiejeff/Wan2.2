from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Cookie, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

router = APIRouter()
DB_PATH = Path(os.getenv("AITRILL_DB_PATH", "/workspace/aitrill.sqlite3"))
WEB_ROOT = Path(__file__).resolve().parents[1] / "web"
SESSION_SECRET = os.getenv("AITRILL_SESSION_SECRET", "")
SESSION_TTL = 60 * 60 * 24 * 7


def db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL, salt TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'user',
        created_at INTEGER NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS user_jobs (
        job_id TEXT PRIMARY KEY, user_id INTEGER NOT NULL, created_at INTEGER NOT NULL,
        FOREIGN KEY(user_id) REFERENCES users(id))""")
    conn.commit()
    return conn


def password_hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 310000).hex()


def session_token(user_id: int, expires: int) -> str:
    payload = f"{user_id}.{expires}"
    sig = hmac.new(SESSION_SECRET.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def current_user(token: str | None):
    if not SESSION_SECRET or not token:
        raise HTTPException(status_code=401, detail="Please sign in.")
    try:
        uid_s, exp_s, sig = token.split(".")
        payload = f"{uid_s}.{exp_s}"
        expected = hmac.new(SESSION_SECRET.encode(), payload.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected) or int(exp_s) < int(time.time()):
            raise ValueError()
        uid = int(uid_s)
    except Exception:
        raise HTTPException(status_code=401, detail="Your session has expired. Please sign in.")
    with db() as conn:
        user = conn.execute("SELECT id,email,role,created_at FROM users WHERE id=?", (uid,)).fetchone()
    if not user:
        raise HTTPException(status_code=401, detail="Account not found.")
    return dict(user)


def require_job_owner(user_id: int, job_id: str):
    with db() as conn:
        row = conn.execute("SELECT 1 FROM user_jobs WHERE job_id=? AND user_id=?", (job_id, user_id)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Generation not found.")


class Credentials(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=10, max_length=128)


class TextGeneration(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    size: str = Field(default="1280*704", pattern=r"^(1280\*704|704\*1280)$")
    frame_num: int = Field(default=121, ge=5, le=241)


@router.get("/", response_class=HTMLResponse)
def home():
    page = WEB_ROOT / "index.html"
    if not page.is_file():
        raise HTTPException(503, "AITRILL web interface is not installed.")
    return HTMLResponse(page.read_text(encoding="utf-8"))


@router.post("/app/register")
def register(data: Credentials):
    email = data.email.strip().lower()
    if "@" not in email or "." not in email.rsplit("@", 1)[-1]:
        raise HTTPException(422, "Enter a valid email address.")
    if not SESSION_SECRET:
        raise HTTPException(503, "AITRILL_SESSION_SECRET is not configured.")
    salt = secrets.token_hex(16)
    digest = password_hash(data.password, salt)
    admin_email = os.getenv("AITRILL_ADMIN_EMAIL", "").strip().lower()
    role = "user"
    if admin_email and email == admin_email:
        admin_password = os.getenv("AITRILL_ADMIN_PASSWORD", "")
        if not admin_password or not hmac.compare_digest(data.password, admin_password):
            raise HTTPException(403, "Administrator account must use the configured bootstrap password.")
        role = "admin"
    try:
        with db() as conn:
            cur = conn.execute("INSERT INTO users(email,password_hash,salt,role,created_at) VALUES(?,?,?,?,?)",
                               (email, digest, salt, role, int(time.time())))
            uid = cur.lastrowid
    except sqlite3.IntegrityError:
        raise HTTPException(409, "An account with this email already exists.")
    response = JSONResponse({"user": {"id": uid, "email": email, "role": role}})
    response.set_cookie("aitrill_session", session_token(uid, int(time.time()) + SESSION_TTL),
                        httponly=True, secure=True, samesite="lax", max_age=SESSION_TTL)
    return response


@router.post("/app/login")
def login(data: Credentials):
    email = data.email.strip().lower()
    with db() as conn:
        row = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
    if not row or not hmac.compare_digest(password_hash(data.password, row["salt"]), row["password_hash"]):
        raise HTTPException(401, "Email or password is incorrect.")
    response = JSONResponse({"user": {"id": row["id"], "email": row["email"], "role": row["role"]}})
    response.set_cookie("aitrill_session", session_token(row["id"], int(time.time()) + SESSION_TTL),
                        httponly=True, secure=True, samesite="lax", max_age=SESSION_TTL)
    return response


@router.post("/app/logout")
def logout():
    response = JSONResponse({"ok": True})
    response.delete_cookie("aitrill_session")
    return response


@router.get("/app/me")
def me(aitrill_session: str | None = Cookie(default=None)):
    return {"user": current_user(aitrill_session)}


@router.post("/app/generations/text")
def create_text(data: TextGeneration, background_tasks: BackgroundTasks,
                aitrill_session: str | None = Cookie(default=None)):
    user = current_user(aitrill_session)
    if data.frame_num % 4 != 1:
        raise HTTPException(422, "Frame count must be 4n+1.")
    from . import main as engine
    if not engine.API_KEY:
        raise HTTPException(503, "Video engine is not configured yet.")
    if not engine.torch.cuda.is_available():
        raise HTTPException(503, "The video worker is offline or has no CUDA GPU.")
    job_id = engine.new_job(data.prompt, "text-to-video")
    with db() as conn:
        conn.execute("INSERT INTO user_jobs(job_id,user_id,created_at) VALUES(?,?,?)",
                     (job_id, user["id"], int(time.time())))
    background_tasks.add_task(engine.run_generation, job_id, data.prompt, data.size, data.frame_num)
    return {"job_id": job_id, "status": "queued"}


@router.post("/app/generations/image")
async def create_image(background_tasks: BackgroundTasks, prompt: str = Form(...),
                       image: UploadFile = File(...), size: str = Form("1280*704"),
                       frame_num: int = Form(121), aitrill_session: str | None = Cookie(default=None)):
    user = current_user(aitrill_session)
    if len(prompt) < 3 or len(prompt) > 4000 or size not in {"1280*704", "704*1280"} or not 5 <= frame_num <= 241 or frame_num % 4 != 1:
        raise HTTPException(422, "Invalid prompt, resolution or frame count.")
    from io import BytesIO
    from PIL import Image
    from . import main as engine
    if not engine.API_KEY or not engine.torch.cuda.is_available():
        raise HTTPException(503, "The video worker is offline or not configured.")
    chunks, total = [], 0
    while chunk := await image.read(min(1024 * 1024, engine.MAX_UPLOAD_BYTES - total + 1)):
        total += len(chunk)
        if total > engine.MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Image is too large.")
        chunks.append(chunk)
    payload = b"".join(chunks)
    try:
        with Image.open(BytesIO(payload)) as im:
            fmt = (im.format or "").upper()
            im.verify()
    except Exception:
        raise HTTPException(415, "Upload a valid image.")
    suffix = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp", "BMP": ".bmp"}.get(fmt)
    if not suffix:
        raise HTTPException(415, "Supported formats: PNG, JPEG, WEBP and BMP.")
    job_id = engine.new_job(prompt, "image-to-video")
    path = engine.UPLOADS / f"{job_id}{suffix}"
    path.write_bytes(payload)
    with db() as conn:
        conn.execute("INSERT INTO user_jobs(job_id,user_id,created_at) VALUES(?,?,?)",
                     (job_id, user["id"], int(time.time())))
    background_tasks.add_task(engine.run_generation, job_id, prompt, size, frame_num, path)
    return {"job_id": job_id, "status": "queued"}


@router.get("/app/generations")
def generations(aitrill_session: str | None = Cookie(default=None)):
    user = current_user(aitrill_session)
    from . import main as engine
    with db() as conn:
        rows = conn.execute("SELECT job_id FROM user_jobs WHERE user_id=? ORDER BY created_at DESC LIMIT 50",
                            (user["id"],)).fetchall()
    items = []
    with engine.jobs_lock:
        for row in rows:
            job = engine.jobs.get(row["job_id"])
            if job:
                items.append(dict(job))
    return {"items": items}


@router.get("/app/generations/{job_id}")
def generation(job_id: str, aitrill_session: str | None = Cookie(default=None)):
    user = current_user(aitrill_session)
    require_job_owner(user["id"], job_id)
    from . import main as engine
    with engine.jobs_lock:
        job = engine.jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Generation is no longer in memory. It may have been lost after a worker restart.")
        return dict(job)


@router.get("/app/generations/{job_id}/video")
def video(job_id: str, aitrill_session: str | None = Cookie(default=None)):
    user = current_user(aitrill_session)
    require_job_owner(user["id"], job_id)
    from . import main as engine
    with engine.jobs_lock:
        job = engine.jobs.get(job_id)
        if not job or job.get("status") != "completed":
            raise HTTPException(409, "Video is not ready.")
    path = engine.OUTPUTS / f"{job_id}.mp4"
    if not path.is_file():
        raise HTTPException(404, "Video file not found.")
    return FileResponse(path, media_type="video/mp4", filename=f"aitrill-{job_id}.mp4")


@router.get("/app/admin/users")
def admin_users(aitrill_session: str | None = Cookie(default=None)):
    user = current_user(aitrill_session)
    if user["role"] != "admin":
        raise HTTPException(403, "Administrator access required.")
    with db() as conn:
        rows = conn.execute("SELECT id,email,role,created_at FROM users ORDER BY created_at DESC LIMIT 200").fetchall()
    return {"users": [dict(row) for row in rows]}
