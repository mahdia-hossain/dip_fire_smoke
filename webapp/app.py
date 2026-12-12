import json
import re
import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from firesmoke import FireSmokeDetector

WEIGHTS = ROOT / "release" / "firesmoke_CA.pt"
REPO = "https://github.com/mahdia-hossain/dip_fire_smoke"
COL = {"fire": "#ff5a36", "smoke": "#8fa9cf", "normal": "#4fc088"}

st.set_page_config(page_title="Fire · Smoke · Normal", page_icon="🔥", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;700&display=swap');
:root{--bg:#0f0d0c;--surface:#181412;--surface2:#211b18;--line:#2e2622;--text:#f4ede8;--muted:#a3958c;--e1:#ff5f3a;--e2:#ffb547}
html,body,.stApp,.stMarkdown,p,label{font-family:Inter,system-ui,sans-serif}
.stApp{background:var(--bg);background-image:radial-gradient(900px 500px at 85% -10%,rgba(255,95,58,.16),transparent 60%),radial-gradient(700px 400px at -10% 110%,rgba(255,181,71,.08),transparent 60%)}
header[data-testid="stHeader"],footer,#MainMenu,[data-testid="stDecoration"]{display:none!important}
.block-container{max-width:1180px;padding-top:2rem;padding-bottom:2rem}
[data-testid="stVerticalBlockBorderWrapper"]{background:var(--surface);border:1px solid var(--line)!important;border-radius:18px!important;padding:6px 8px}
[data-testid="stFileUploaderDropzone"]{background:var(--surface2);border:1.5px dashed #4a3d36;border-radius:14px;min-height:150px}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--e1)}
[data-testid="stImage"] img{max-height:400px;object-fit:contain}
[data-testid="stImage"] img{border-radius:12px}
.stTabs [data-baseweb="tab-list"]{gap:6px}
.stTabs [data-baseweb="tab"]{border:1px solid var(--line);border-radius:10px;padding:6px 14px;color:var(--muted);background:transparent}
.stTabs [aria-selected="true"]{color:var(--text);border-color:var(--e1);background:rgba(255,95,58,.1)}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}
.fs-head{display:flex;align-items:center;justify-content:space-between;gap:16px;margin-bottom:6px}
.fs-brand{display:flex;align-items:center;gap:14px}
.fs-logo{width:46px;height:46px;border-radius:14px;display:grid;place-items:center;font-size:24px;background:linear-gradient(135deg,var(--e1),var(--e2));box-shadow:0 8px 30px rgba(255,95,58,.35)}
.fs-title{font-family:'Space Grotesk',sans-serif;font-size:24px;font-weight:700;letter-spacing:-.02em;color:var(--text)}
.fs-sub{color:var(--muted);font-size:13.5px}
.fs-ghost{border:1px solid var(--line);background:var(--surface);color:var(--text)!important;padding:10px 16px;border-radius:12px;font-size:13.5px;text-decoration:none!important}
.fs-ghost:hover{border-color:var(--e1)}
.fs-pipe{display:flex;align-items:center;background:var(--surface);border:1px solid var(--line);border-radius:18px;padding:16px 18px;margin:14px 0 6px;overflow-x:auto}
.fs-node{flex:1;min-width:118px;text-align:center;padding:10px 8px;border-radius:12px;border:1px solid var(--line);background:var(--surface2);font-size:12.5px;color:var(--muted)}
.fs-node b{display:block;color:var(--text);font-size:13px;font-weight:600;margin-bottom:2px}
.fs-arrow{width:26px;flex:0 0 26px;height:2px;background:var(--line);position:relative}
.fs-arrow:after{content:"";position:absolute;right:-1px;top:-4px;border:5px solid transparent;border-left-color:var(--line)}
.fs-node.on{animation:lit .5s ease both;border-color:rgba(255,140,70,.7);color:#ffd9c2;background:linear-gradient(180deg,rgba(255,95,58,.18),rgba(255,181,71,.06))}
.fs-arrow.on{animation:lit .5s ease both;background:var(--e1)}.fs-arrow.on:after{border-left-color:var(--e1)}
.fs-node.skip{border-style:dashed;opacity:.45}
@keyframes lit{from{opacity:.25;filter:grayscale(1)}to{opacity:1;filter:none}}
.fs-h2{font-family:'Space Grotesk',sans-serif;font-size:16px;font-weight:700;display:flex;align-items:center;gap:8px;margin:4px 0 10px;color:var(--text)}
.fs-dot{width:8px;height:8px;border-radius:50%;background:var(--e1)}
.fs-empty{min-height:300px;display:grid;place-items:center;color:var(--muted);text-align:center;font-size:14px}
.fs-verdict{display:flex;align-items:center;gap:22px;margin-bottom:20px}
@property --p{syntax:'<number>';inherits:false;initial-value:0}
.fs-ring{--p:0;width:118px;height:118px;flex:0 0 118px;border-radius:50%;display:grid;place-items:center;
  background:conic-gradient(var(--c) calc(var(--p)*1%),#2e2622 0);animation:ring 1s cubic-bezier(.2,.8,.2,1) both}
@keyframes ring{from{--p:0}}
.fs-pct{width:98px;height:98px;border-radius:50%;background:var(--surface);display:grid;place-items:center;font-family:'Space Grotesk',sans-serif;font-size:24px;font-weight:700;color:var(--text)}
.fs-label{font-family:'Space Grotesk',sans-serif;font-size:42px;font-weight:700;letter-spacing:-.02em;line-height:1}
.fs-tag{display:inline-block;margin-top:10px;padding:5px 11px;border-radius:999px;font-size:12px;font-weight:600;background:var(--surface2);border:1px solid var(--line);color:var(--muted)}
.fs-bars{display:grid;gap:10px;margin-bottom:20px}
.fs-bar{display:grid;grid-template-columns:62px 1fr 56px;align-items:center;gap:10px;font-size:13px;color:var(--text)}
.fs-track{height:9px;border-radius:9px;background:var(--surface2);overflow:hidden}
.fs-fill{height:100%;border-radius:9px;animation:grow .9s cubic-bezier(.2,.8,.2,1) both}
@keyframes grow{from{width:0}}
.fs-bar span:last-child{text-align:right;color:var(--muted)}
.fs-metrics{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
.fs-m{background:var(--surface2);border:1px solid var(--line);border-radius:12px;padding:11px 10px}
.fs-m small{display:block;color:var(--muted);font-size:11.5px;margin-bottom:4px}
.fs-m b{font-family:'Space Grotesk',sans-serif;font-size:17px;color:var(--text)}
.fs-exp{line-height:1.7;font-size:14.5px;color:#e3d7cf}
.fs-foot{margin-top:18px;color:var(--muted);font-size:12.5px;text-align:center}
@media(max-width:900px){.fs-metrics{grid-template-columns:repeat(3,1fr)}.fs-label{font-size:34px}}
</style>
"""

LOGO = "🔥"
NODES = [("resize", "Resize", "256 × 256"), ("noise", "Noise σ", "Immerkær"), ("gate", "Gate", "σ &gt; 2.56 ?"),
         ("filter", "Median + CLAHE", "3×3 · L channel"), ("model", "MobileViT-XS", "noise-trained"), ("mask", "Highlight", "colour mask")]


@st.cache_resource
def detector():
    return FireSmokeDetector(str(WEIGHTS))


def find(folder, word, ext):
    hit = sorted(folder.glob(f"*{word}*.{ext}"))
    return hit[0] if hit else None


def flat(o, p=""):
    return [x for k, v in (o or {}).items() for x in (flat(v, f"{p}{k}.") if isinstance(v, dict) else [(f"{p}{k}", v)])]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def deep(info, pat, skip=None):
    hit = [num(v) for k, v in flat(info) if re.search(pat, k, re.I) and not (skip and re.search(skip, k, re.I)) and num(v) is not None]
    return hit[0] if hit else None


def from_text(t, pat):
    m = re.search(pat, t or "", re.I)
    return float(m.group(1)) if m else None


@st.cache_data(show_spinner=False, max_entries=20)
def analyse(data, name):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        img = work / ("upload" + (Path(name).suffix.lower() or ".jpg"))
        img.write_bytes(data)
        r = detector().predict(str(img))
        out = work / "out"
        r.save(str(out))
        info_p = find(out, "result", "json")
        exp_p = find(out, "explanation", "md")
        read = lambda p: p.read_bytes() if p else None
        conf = float(r.confidence)
        return {"label": str(r.label).lower(), "confidence": conf * 100 if conf <= 1 else conf,
                "sigma": float(r.sigma), "decision": str(r.decision),
                "info": json.loads(info_p.read_text(encoding="utf-8")) if info_p else {},
                "explanation": exp_p.read_text(encoding="utf-8") if exp_p else "",
                "result": read(find(out, "result", "png")), "steps": read(find(out, "steps", "png")),
                "compare": read(find(out, "compare", "png"))}


def scores(info, label, conf):
    cands = [info.get(k) for k in ("scores", "class_scores", "probs", "probabilities", "class_probs")] + [info]
    s = next((c for c in cands if isinstance(c, dict) and all(isinstance(c.get(k), (int, float)) for k in COL)), None)
    if s is None:
        return {label: conf}
    big = 100 if max(s[k] for k in COL) <= 1 else 1
    return {k: s[k] * big for k in COL}


def pipe_html(state=None):
    noisy = state and state["noisy"]
    sub = {"noise": f"σ = {state['sigma']:.2f}" if state else "Immerkær",
           "gate": ("noisy → filter" if noisy else "clean → skip") if state else "σ &gt; 2.56 ?"}
    cls = lambda key: "" if not state else ("skip" if key == "filter" and not noisy else "on")
    parts = [f'<div class="fs-node {cls(k)}" style="animation-delay:{i * .14:.2f}s"><b>{t}</b>{sub.get(k, d)}</div>'
             + (f'<div class="fs-arrow {"on" if state else ""}" style="animation-delay:{i * .14 + .07:.2f}s"></div>' if i < 5 else "")
             for i, (k, t, d) in enumerate(NODES)]
    return '<div class="fs-pipe">' + "".join(parts) + "</div>"


def result_html(d):
    info, t = d["info"], d["explanation"]
    noisy = "noisy" in d["decision"].lower() or d["sigma"] > 2.56
    sc = scores(info, d["label"], d["confidence"])
    col = COL.get(d["label"], "#ff5f3a")
    psnr = deep(info, r"psnr") or from_text(t, r"PSNR\s*([\d.]+)")
    ssim = deep(info, r"ssim") or from_text(t, r"SSIM\s*([\d.]+)")
    chg = deep(info, r"chang.*(pct|percent)|(pct|percent).*chang")
    chg = chg if chg is not None else from_text(t, r"([\d.]+)\s*%\s*of pixels changed")
    chg = chg if chg is not None else deep(info, r"chang", r"mean")
    f = lambda v, n, s="": "–" if v is None else f"{v:.{n}f}{s}"
    bars = "".join(f'<div class="fs-bar"><span>{k}</span><div class="fs-track"><div class="fs-fill" style="width:{sc.get(k, 0):.1f}%;background:{COL[k]}"></div></div>'
                   f'<span>{f(sc.get(k), 1, "%")}</span></div>' for k in COL)
    return f"""
<div class="fs-verdict">
  <div class="fs-ring" style="--p:{d['confidence']:.1f};--c:{col}"><div class="fs-pct">{d['confidence']:.1f}%</div></div>
  <div><div class="fs-label" style="color:{col}">{d['label'].upper()}</div>
  <span class="fs-tag">{'Noisy image · median + CLAHE applied' if noisy else 'Clean image · passed unchanged'}</span></div>
</div>
<div class="fs-bars">{bars}</div>
<div class="fs-metrics">
  <div class="fs-m"><small>Noise σ</small><b>{d['sigma']:.2f}</b></div>
  <div class="fs-m"><small>Decision</small><b>{'Filter' if noisy else 'Skip'}</b></div>
  <div class="fs-m"><small>PSNR (dB)</small><b>{f(psnr, 2)}</b></div>
  <div class="fs-m"><small>SSIM</small><b>{f(ssim, 3)}</b></div>
  <div class="fs-m"><small>Changed px</small><b>{f(chg, 1, '%')}</b></div>
</div>"""


st.markdown(CSS, unsafe_allow_html=True)
st.html(f"""<div class="fs-head"><div class="fs-brand"><div class="fs-logo">{LOGO}</div>
<div><div class="fs-title">Fire · Smoke · Normal</div><div class="fs-sub">Adaptive DIP preprocessing + MobileViT-XS (model CA)</div></div></div>
<a class="fs-ghost" href="{REPO}" target="_blank">Code &amp; paper</a></div>""")
pipe = st.empty()
pipe.html(pipe_html())

left, right = st.columns([1, 1.15], gap="large")
with left:
    with st.container(border=True):
        st.html('<div class="fs-h2"><span class="fs-dot"></span>Input image</div>')
        up = st.file_uploader("Drop an image here or browse", type=["jpg", "jpeg", "png", "bmp", "webp"], label_visibility="collapsed")
        cam = st.camera_input("Take a photo", label_visibility="collapsed") if st.toggle("Use camera") else None
        src = cam or up
        if src is not None:
            st.image(src.getvalue(), width="stretch")

with right:
    with st.container(border=True):
        st.html('<div class="fs-h2"><span class="fs-dot"></span>Result</div>')
        box = st.empty()
        if src is None:
            box.html('<div class="fs-empty">Upload an image to see the answer<br>and every DIP step.</div>')
            d = None
        else:
            with st.spinner("Running the pipeline…"):
                try:
                    d = analyse(src.getvalue(), getattr(src, "name", "camera.jpg"))
                except Exception as e:
                    d = None
                    box.error(f"Could not read this image: {e}")
            if d:
                box.html(result_html(d))
                pipe.html(pipe_html({"sigma": d["sigma"], "noisy": "noisy" in d["decision"].lower() or d["sigma"] > 2.56}))

if d:
    with st.container(border=True):
        t1, t2, t3, t4, t5 = st.tabs(["Pipeline steps", "Highlight", "Input vs output", "Explanation", "All numbers"])
        with t1:
            if d["steps"]:
                st.image(d["steps"], width="stretch")
        with t2:
            if d["result"]:
                st.columns([1, 2, 1])[1].image(d["result"], width="stretch")
        with t3:
            if d["compare"]:
                st.image(d["compare"], width="stretch")
        with t4:
            st.html('<div class="fs-exp">' + "<br>".join(d["explanation"].splitlines()) + "</div>")
        with t5:
            st.json(d["info"])
            st.download_button("Download result.json", json.dumps(d["info"], indent=2), "result.json", "application/json")

st.html('<div class="fs-foot">CSE 4462 Digital Image Processing Lab · University of Liberal Arts Bangladesh · Mahdia Hossain</div>')
