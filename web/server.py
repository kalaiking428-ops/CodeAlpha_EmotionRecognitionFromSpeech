"""FastAPI server providing Auth, User SER Portal, and Admin Management Portal."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.config import EMOTION_COLORS, MODELS_DIR, REPORTS_DIR, SAMPLES_DIR
from src.predict import EmotionPredictor
from web.auth import (
    SESSION_COOKIE_NAME,
    SESSION_MAX_AGE_SECONDS,
    create_session_token,
    get_optional_user,
    require_admin,
    require_user,
)
from web.db import (
    authenticate_user,
    create_user,
    get_admin_snapshot,
    get_connection,
    get_user_predictions,
    init_db,
    log_audit,
    save_prediction,
)

WEB_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(WEB_DIR / "templates"))


@lru_cache(maxsize=1)
def get_predictor() -> EmotionPredictor:
    return EmotionPredictor(MODELS_DIR)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    if (MODELS_DIR / "best_model.pt").exists():
        get_predictor()
    yield


app = FastAPI(
    title="VoxSense AI — Speech Emotion Recognition Platform",
    version="2.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")


class LoginPayload(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class RegisterPayload(BaseModel):
    username: str = Field(..., min_length=3, max_length=32, pattern=r"^[A-Za-z0-9_.-]+$")
    full_name: str = Field(..., min_length=2, max_length=80)
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)


class AdminCreateUserPayload(RegisterPayload):
    role: str = Field(default="user", pattern=r"^(user|admin)$")


class AdminUpdateUserPayload(BaseModel):
    role: str | None = Field(default=None, pattern=r"^(user|admin)$")
    is_active: bool | None = None


def _set_auth_cookie(response: Response, user: dict) -> None:
    token = create_session_token(user)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=SESSION_MAX_AGE_SECONDS,
        path="/",
    )


def _downsample_waveform(audio: np.ndarray, points: int = 220) -> list[float]:
    if audio.size == 0:
        return []
    indices = np.linspace(0, audio.size - 1, num=min(points, audio.size), dtype=int)
    return [round(float(v), 4) for v in audio[indices]]


def _downsample_spectrogram(spec: np.ndarray, target_h: int = 36, target_w: int = 64) -> list[list[float]]:
    if spec.size == 0:
        return []
    row_idx = np.linspace(0, spec.shape[0] - 1, num=min(target_h, spec.shape[0]), dtype=int)
    col_idx = np.linspace(0, spec.shape[1] - 1, num=min(target_w, spec.shape[1]), dtype=int)
    sub = spec[np.ix_(row_idx, col_idx)]
    # Normalize dB range [-80, 0] -> [0, 1] for crisp canvas heatmaps
    norm = np.clip((sub + 80.0) / 80.0, 0.0, 1.0)
    return [[round(float(val), 3) for val in row] for row in norm]


def _load_metrics() -> dict:
    path = REPORTS_DIR / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# -------------------------- HTML Page Routes --------------------------


@app.get("/", response_class=HTMLResponse)
def index_page(request: Request):
    user = get_optional_user(request)
    if user:
        dest = "/admin" if user["role"] == "admin" else "/dashboard"
        return RedirectResponse(url=dest, status_code=status.HTTP_302_FOUND)
    return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    user = get_optional_user(request)
    if user:
        dest = "/admin" if user["role"] == "admin" else "/dashboard"
        return RedirectResponse(url=dest, status_code=status.HTTP_302_FOUND)
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={"metrics": _load_metrics()},
    )


@app.get("/dashboard", response_class=HTMLResponse)
def user_dashboard_page(request: Request):
    user = get_optional_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "user": user,
            "metrics": _load_metrics(),
            "emotion_colors": EMOTION_COLORS,
        },
    )


@app.get("/admin", response_class=HTMLResponse)
def admin_dashboard_page(request: Request):
    user = get_optional_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)
    if user["role"] != "admin":
        return RedirectResponse(url="/dashboard", status_code=status.HTTP_302_FOUND)
    return templates.TemplateResponse(
        request=request,
        name="admin.html",
        context={
            "user": user,
            "metrics": _load_metrics(),
            "emotion_colors": EMOTION_COLORS,
        },
    )


# -------------------------- Auth API Routes --------------------------


@app.post("/api/auth/login")
def api_login(payload: LoginPayload):
    user = authenticate_user(payload.username, payload.password)
    if not user:
        log_audit(payload.username, "LOGIN_FAILED", "Invalid credentials or deactivated account.")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password.")

    log_audit(user["username"], "LOGIN_SUCCESS", f"Signed in with role '{user['role']}'.")
    redirect_to = "/admin" if user["role"] == "admin" else "/dashboard"
    resp = JSONResponse({"user": user, "redirect_to": redirect_to})
    _set_auth_cookie(resp, user)
    return resp


@app.post("/api/auth/register", status_code=status.HTTP_201_CREATED)
def api_register(payload: RegisterPayload):
    try:
        user = create_user(
            username=payload.username,
            full_name=payload.full_name,
            email=payload.email,
            password=payload.password,
            role="user",
        )
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Username is already taken.")

    log_audit(user["username"], "USER_REGISTERED", "Created new standard user account.")
    resp = JSONResponse({"user": user, "redirect_to": "/dashboard"}, status_code=status.HTTP_201_CREATED)
    _set_auth_cookie(resp, user)
    return resp


@app.post("/api/auth/logout")
def api_logout(request: Request):
    user = get_optional_user(request)
    if user:
        log_audit(user["username"], "LOGOUT", "User signed out.")
    resp = JSONResponse({"ok": True, "redirect_to": "/login"})
    resp.delete_cookie(SESSION_COOKIE_NAME, path="/")
    return resp


@app.get("/api/auth/me")
def api_me(user: dict = Depends(require_user)):
    return {"user": user}


# -------------------------- Audio & Prediction API --------------------------


@app.get("/api/health")
def api_health():
    return {
        "status": "ok",
        "model_loaded": (MODELS_DIR / "best_model.pt").exists(),
        "metrics": _load_metrics(),
    }


@app.get("/api/samples")
def api_list_samples(_user: dict = Depends(require_user)):
    files = sorted(SAMPLES_DIR.glob("*.wav")) if SAMPLES_DIR.exists() else []
    return {
        "samples": [
            {
                "name": f.name,
                "label": f.stem.replace("sample_", "").capitalize(),
                "url": f"/api/samples/{f.name}",
            }
            for f in files
        ]
    }


@app.get("/api/samples/{filename}")
def api_get_sample(filename: str, _user: dict = Depends(require_user)):
    safe_name = Path(filename).name
    target = SAMPLES_DIR / safe_name
    if not target.is_file() or target.suffix.lower() != ".wav":
        raise HTTPException(status_code=404, detail="Sample audio not found.")
    return FileResponse(target, media_type="audio/wav", filename=safe_name)


@app.get("/api/reports/image/{filename}")
def api_get_report_image(filename: str, _user: dict = Depends(require_user)):
    allowed = {"confusion_matrix.png", "training_curves.png"}
    safe_name = Path(filename).name
    if safe_name not in allowed:
        raise HTTPException(status_code=404, detail="Report image not found.")
    target = REPORTS_DIR / safe_name
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Report image missing.")
    return FileResponse(target, media_type="image/png")


@app.post("/api/predict")
async def api_predict(
    file: UploadFile | None = File(default=None),
    sample_name: str | None = Form(default=None),
    source_type: str = Form(default="upload"),
    user: dict = Depends(require_user),
):
    if file is None and not sample_name:
        raise HTTPException(status_code=400, detail="Provide an audio file upload or a sample_name.")

    predictor = get_predictor()
    t0 = time.perf_counter()

    if sample_name:
        safe_name = Path(sample_name).name
        sample_path = SAMPLES_DIR / safe_name
        if not sample_path.is_file():
            raise HTTPException(status_code=404, detail="Sample clip not found.")
        display_name = safe_name
        src_kind = "sample"
        result = predictor.predict(sample_path)
    else:
        assert file is not None
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
        if len(raw_bytes) > 20 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Audio file exceeds 20 MB limit.")
        display_name = file.filename or "recording.wav"
        src_kind = source_type if source_type in {"upload", "mic"} else "upload"
        try:
            result = predictor.predict(raw_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode audio: {exc}") from exc

    latency_ms = (time.perf_counter() - t0) * 1000.0
    emotion = str(result["emotion"])
    confidence = float(result["confidence"])
    probabilities: dict[str, float] = result["probabilities"]  # type: ignore[assignment]
    telemetry: dict[str, float] = result.get("telemetry", {})  # type: ignore[assignment]
    model_arch = str(result.get("model_arch", predictor.arch))

    pred_id = save_prediction(
        user_id=int(user["id"]),
        username=user["username"],
        filename=display_name,
        source_type=src_kind,
        predicted_emotion=emotion,
        confidence=confidence,
        probabilities=probabilities,
        telemetry=telemetry,
        model_arch=model_arch,
        latency_ms=latency_ms,
    )

    return {
        "id": pred_id,
        "filename": display_name,
        "source_type": src_kind,
        "emotion": emotion,
        "confidence": confidence,
        "probabilities": probabilities,
        "telemetry": telemetry,
        "model_arch": model_arch,
        "latency_ms": round(latency_ms, 2),
        "waveform": _downsample_waveform(result["audio"]),  # type: ignore[arg-type]
        "mel_spectrogram": _downsample_spectrogram(result["mel_spec"]),  # type: ignore[arg-type]
        "emotion_colors": EMOTION_COLORS,
    }


@app.get("/api/history")
def api_user_history(user: dict = Depends(require_user)):
    items = get_user_predictions(int(user["id"]), limit=100)
    return {"predictions": items}


@app.delete("/api/history/{pred_id}")
def api_delete_my_prediction(pred_id: int, user: dict = Depends(require_user)):
    conn = get_connection()
    try:
        cur = conn.execute(
            "DELETE FROM predictions WHERE id = ? AND user_id = ?",
            (pred_id, int(user["id"])),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Prediction record not found.")
        return {"deleted": pred_id}
    finally:
        conn.close()


# -------------------------- Admin API Routes --------------------------


@app.get("/api/admin/overview")
def api_admin_overview(_admin: dict = Depends(require_admin)):
    snapshot = get_admin_snapshot()
    report_path = REPORTS_DIR / "classification_report.txt"
    report_text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    return {
        **snapshot,
        "model_metrics": _load_metrics(),
        "classification_report": report_text,
    }


@app.post("/api/admin/users", status_code=status.HTTP_201_CREATED)
def api_admin_create_user(payload: AdminCreateUserPayload, admin: dict = Depends(require_admin)):
    try:
        created = create_user(
            username=payload.username,
            full_name=payload.full_name,
            email=payload.email,
            password=payload.password,
            role=payload.role,
        )
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Username already exists.")

    log_audit(admin["username"], "ADMIN_CREATE_USER", f"Created {payload.role} account '{payload.username}'.")
    return {"user": created}


@app.patch("/api/admin/users/{user_id}")
def api_admin_update_user(
    user_id: int,
    payload: AdminUpdateUserPayload,
    admin: dict = Depends(require_admin),
):
    if user_id == int(admin["id"]) and (payload.is_active is False or payload.role == "user"):
        raise HTTPException(status_code=400, detail="Cannot deactivate or demote your own active admin session.")

    conn = get_connection()
    try:
        row = conn.execute("SELECT id, username, role, is_active FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="User not found.")

        new_role = payload.role if payload.role is not None else row["role"]
        new_active = int(payload.is_active) if payload.is_active is not None else int(row["is_active"])
        conn.execute("UPDATE users SET role = ?, is_active = ? WHERE id = ?", (new_role, new_active, user_id))
        conn.commit()
        log_audit(
            admin["username"],
            "ADMIN_UPDATE_USER",
            f"Updated '{row['username']}': role={new_role}, active={bool(new_active)}.",
        )
        return {"ok": True, "id": user_id, "role": new_role, "is_active": bool(new_active)}
    finally:
        conn.close()


@app.delete("/api/admin/users/{user_id}")
def api_admin_delete_user(user_id: int, admin: dict = Depends(require_admin)):
    if user_id == int(admin["id"]):
        raise HTTPException(status_code=400, detail="Cannot delete your own admin account.")
    conn = get_connection()
    try:
        row = conn.execute("SELECT username FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="User not found.")
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        conn.commit()
        log_audit(admin["username"], "ADMIN_DELETE_USER", f"Deleted user '{row['username']}'.")
        return {"deleted": user_id}
    finally:
        conn.close()


@app.delete("/api/admin/predictions/{pred_id}")
def api_admin_delete_prediction(pred_id: int, admin: dict = Depends(require_admin)):
    conn = get_connection()
    try:
        cur = conn.execute("DELETE FROM predictions WHERE id = ?", (pred_id,))
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Prediction not found.")
        log_audit(admin["username"], "ADMIN_DELETE_PREDICTION", f"Removed prediction #{pred_id}.")
        return {"deleted": pred_id}
    finally:
        conn.close()


@app.get("/api/admin/export-csv")
def api_admin_export_csv(admin: dict = Depends(require_admin)):
    snapshot = get_admin_snapshot()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["ID", "Username", "Filename", "Source", "Emotion", "Confidence", "Model", "Latency(ms)", "Timestamp"])
    for p in snapshot["predictions"]:
        writer.writerow(
            [
                p["id"],
                p["username"],
                p["filename"],
                p["source_type"],
                p["predicted_emotion"],
                f"{p['confidence']:.4f}",
                p["model_arch"],
                p["latency_ms"],
                p["created_at"],
            ]
        )
    log_audit(admin["username"], "ADMIN_EXPORT_CSV", "Exported global prediction CSV report.")
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=ser_predictions_report.csv"},
    )
