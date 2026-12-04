"""Review page for the door counter: upload a floor plan (PDF or image), get the doors boxed and counted, then fix
the result with clicks (count a box or stop counting it, add a missed door, switch a whole group at once).

  cd review_app
  DEMO_PASSWORD=pick-one DEMO_LOCAL=1 uvicorn app:app --host 127.0.0.1 --port 8843

Runs the v3.2 preset on the CPU (count_doors.py, pipeline.py). The boxes are drawn in the browser, and what a person
switches on or off stays in their browser.
Privacy: an upload and its result are held in memory only, for at most KEEP_S seconds from the upload, then dropped
(a timer does this, not the next request). Nothing is written to disk and file names are not logged.
Access needs the passcode in the DEMO_PASSWORD variable; with no passcode set the app refuses every request.
DEMO_LOCAL=1 lets the sign-in cookie travel over plain http, for a run on your own machine.
"""

import hashlib
import hmac
import io
import os
import secrets
import sys
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import count_doors  # noqa: E402

Image.MAX_IMAGE_PIXELS = 400_000_000
PASSWORD = os.environ.get("DEMO_PASSWORD", "")
SECRET = os.environ.get("DEMO_SECRET") or secrets.token_hex(16)  # signs the sign-in cookie; new at every start
VIEW_MAX = 6000  # long side of the page image sent to the browser
MAX_BYTES, KEEP_S, MAX_QUEUE = 60 * 1024 * 1024, 20 * 60, 6
STAGE = {"plain": "reading the sheet", "dark": "reading it again with the ink darkened"}

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
jobs, lock, queue = {}, threading.Lock(), []
_model = None


def model():
    global _model
    if _model is None:
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(max(1, (os.cpu_count() or 2)))
        _model = YOLO(str(count_doors.WEIGHTS))
    return _model


def token():
    return hmac.new(SECRET.encode(), PASSWORD.encode(), hashlib.sha256).hexdigest()


def authed(request: Request):
    return bool(PASSWORD) and hmac.compare_digest(request.cookies.get("dc", ""), token())


def need(request: Request):
    if not authed(request):
        raise HTTPException(401, "passcode needed")


def process(job, data, kind, page):
    """The v3.2 preset (pipeline.settings): a vector PDF is read once and its linework is used; an image is read
    twice (plain and darkened). Rules either switch a box off or only flag it as doubtful.

    Returns (result dict, JPEG bytes of the plain page). No box is drawn on the image: the browser draws them, so
    a person can switch a box on or off. Candidates go out in the pixels of that JPEG.
    """
    if kind == "pdf":
        job["stage"] = "reading the linework"
        rgb, geom, _, notes = count_doors.load_pdf_page(data, page + 1)
        zoom = 1.0
    else:
        rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        geom, zoom = None, max(1.0, count_doors.MIN_LONG / max(rgb.shape[:2]))
        notes = ["Image: read by the model alone (no linework to check against)."]

    def tick(name, share):
        job["stage"], job["progress"] = STAGE[name], round(share, 3)

    cands, other, more = count_doors.count(rgb, geom, model(), "v3.2", "cpu", zoom, progress=tick)
    notes += more
    on = [c for c in cands if c["state"] == "on"]
    job["stage"] = "preparing the result"
    out = Image.fromarray(rgb)
    k = min(1.0, VIEW_MAX / max(out.size))
    if k < 1:
        out = out.resize((round(out.width * k), round(out.height * k)), Image.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=86)
    nm = sum(c["from"] == "model" for c in on)
    return {"count": len(on), "from_model": nm, "from_geometry": len(on) - nm, "no_swing": len(other),
            "notes": notes, "width": rgb.shape[1], "height": rgb.shape[0], "view_w": out.width, "view_h": out.height,
            "cands": [{"b": [round(v * k, 1) for v in c["box"]], "on": c["state"] == "on", "why": c["why"],
                       "flag": c.get("flag", ""), "from": c["from"], "s": round(c["score"], 2)} for c in cands],
            "other": [[round(v * k, 1) for v in o["box"]] for o in other]}, buf.getvalue()


def expire(now=None):
    """Drop what is past its time. An upload and its result live KEEP_S seconds from the upload, never longer:
    a finished result is dropped, a file still waiting in the queue is dropped unread."""
    now = now or time.time()
    with lock:
        for jid in [j for j, v in jobs.items() if now - v["created"] > KEEP_S and v["status"] != "running"]:
            del jobs[jid]
        queue[:] = [q for q in queue if q[0] in jobs]


def janitor():
    while True:
        time.sleep(30)
        expire()


def worker():
    while True:
        with lock:
            item = queue.pop(0) if queue else None
        if item is None:
            time.sleep(0.5)
            continue
        jid, data, kind, page = item
        job = jobs.get(jid)
        if job is None:
            continue
        job.update(status="running", started=time.time())
        try:
            res, jpg = process(job, data, kind, page)
            job.update(status="done", result=res, image=jpg, seconds=round(time.time() - job["started"]))
            print(f"job done: {kind}, {res['width']}x{res['height']} px, {res['count']} doors, {job['seconds']} s",
                  flush=True)
        except Exception as e:  # noqa: BLE001
            job.update(status="error", error=str(e)[:300])
            print("job failed:", type(e).__name__, flush=True)
        job["ended"] = time.time()
        del data
        expire()


threading.Thread(target=worker, daemon=True).start()
threading.Thread(target=janitor, daemon=True).start()


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    if not PASSWORD:
        return HTMLResponse("<p style='font:16px system-ui;margin:40px'>Not open: no passcode is set. "
                            "Start the server with DEMO_PASSWORD set.</p>", 503)
    page = (HERE / "static" / ("index.html" if authed(request) else "login.html")).read_text()
    return HTMLResponse(page)


@app.post("/login")
def login(passcode: str = Form(...)):
    if not PASSWORD or not hmac.compare_digest(passcode.strip(), PASSWORD):
        time.sleep(1.0)
        return HTMLResponse("<p style='font:16px system-ui;margin:40px'>Wrong passcode. <a href='/'>Back</a></p>", 401)
    r = HTMLResponse("<meta http-equiv='refresh' content='0;url=/'>")
    r.set_cookie("dc", token(), max_age=30 * 86400, httponly=True, samesite="lax",
                 secure=os.environ.get("DEMO_LOCAL") != "1")
    return r


@app.post("/api/jobs")
async def new_job(request: Request, file: UploadFile = File(...), page: int = Form(1)):
    need(request)
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "file over 60 MB")
    kind = "pdf" if data[:5] == b"%PDF-" else "image"
    if kind == "image":
        try:
            Image.open(io.BytesIO(data)).verify()
        except Exception:  # noqa: BLE001
            raise HTTPException(415, "not a PDF, PNG or JPEG") from None
    with lock:
        if len(queue) >= MAX_QUEUE:
            raise HTTPException(429, "busy: try again in a few minutes")
        jid = uuid.uuid4().hex
        jobs[jid] = {"status": "queued", "progress": 0.0, "stage": "waiting", "created": time.time()}
        queue.append((jid, data, kind, max(0, page - 1)))
        ahead = len(queue) - 1
    return {"id": jid, "ahead": ahead}


@app.get("/api/jobs/{jid}")
def job_status(jid: str, request: Request):
    need(request)
    expire()
    j = jobs.get(jid)
    if not j:
        raise HTTPException(404, "no such job (files and results are dropped 20 minutes after the upload)")
    out = {k: j[k] for k in ("status", "progress", "stage", "result", "error", "seconds") if k in j}
    if j["status"] == "queued":
        with lock:
            out["ahead"] = next((i for i, q in enumerate(queue) if q[0] == jid), 0)
    return out


@app.get("/api/jobs/{jid}/image")
def job_image(jid: str, request: Request):
    need(request)
    expire()
    j = jobs.get(jid)
    if not j or "image" not in j:
        raise HTTPException(404, "no image")
    return Response(j["image"], media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/healthz")
def health():
    return {"ok": True}
