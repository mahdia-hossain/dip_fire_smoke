import base64
import json
import shutil
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from firesmoke import FireSmokeDetector

WEIGHTS = ROOT / "release" / "firesmoke_CA.pt"
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Fire / Smoke / Normal Classifier")
det = FireSmokeDetector(str(WEIGHTS))


def find(folder, word, ext):
    hit = sorted(folder.glob(f"*{word}*.{ext}"))
    return hit[0] if hit else None


def b64(p):
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode() if p else None


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "weights": WEIGHTS.name}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(400, "The file is empty.")
    work = Path(tempfile.mkdtemp())
    try:
        img = work / ("upload" + (Path(file.filename or "").suffix.lower() or ".jpg"))
        img.write_bytes(data)
        try:
            r = det.predict(str(img))
        except Exception as e:
            raise HTTPException(422, f"Could not read this image: {e}")
        out = work / "out"
        r.save(str(out))
        info_p = find(out, "result", "json")
        info = json.loads(info_p.read_text(encoding="utf-8")) if info_p else {}
        exp = find(out, "explanation", "md")
        conf = float(r.confidence)
        return {
            "label": str(r.label).lower(),
            "confidence": round(conf * 100 if conf <= 1 else conf, 1),
            "sigma": round(float(r.sigma), 2),
            "decision": str(r.decision),
            "info": info,
            "explanation": exp.read_text(encoding="utf-8") if exp else "",
            "images": {
                "result": b64(find(out, "result", "png")),
                "steps": b64(find(out, "steps", "png")),
                "compare": b64(find(out, "compare", "png")),
            },
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)
