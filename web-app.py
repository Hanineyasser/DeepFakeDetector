import mimetypes
from pathlib import Path

import cv2
import gradio as gr
import torch
from PIL import Image
from torchvision import transforms

from convnext_model import load_convnext_checkpoint
from image_preprocessing import crop_largest_face

CHECKPOINT_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "convnext_best_3datasets.ckpt"
)


# === Load Model ===
def load_model():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {CHECKPOINT_PATH}")
    return load_convnext_checkpoint(str(CHECKPOINT_PATH))


model = load_model()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# === Inference ===
def classify(img):
    cropped = crop_largest_face(img)
    tensor = preprocess(cropped).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
        conf, pred = torch.max(probs, dim=0)
    return pred.item() == 1, conf.item() * 100, cropped


EMPTY_HTML = """
<div class="dg-result dg-empty">
  <div class="dg-radar"><i></i></div>
  <div class="dg-result-body">
    <div class="dg-result-title">Nothing to scan yet</div>
    <div class="dg-result-sub">Drop a face image or video on the left. The verdict lands here.</div>
  </div>
</div>
"""


def verdict_html(is_fake, conf, note=""):
    cls = "fake" if is_fake else "real"
    title = "Fake detected" if is_fake else "Looks real"
    sub = "This face shows signs of manipulation." if is_fake else "No signs of manipulation found."
    icon = "⚠️" if is_fake else "✓"
    note_html = f'<div class="dg-note">{note}</div>' if note else ""
    return f"""
<div class="dg-result {cls} dg-pop">
  <div class="dg-badge">{icon}</div>
  <div class="dg-result-body">
    <div class="dg-result-title">{title}</div>
    <div class="dg-result-sub">{sub} Confidence: <b>{conf:.1f}%</b></div>
    <div class="dg-bar"><span style="--w:{conf:.1f}%"></span></div>
    {note_html}
  </div>
</div>
"""


def error_html(message):
    return f"""
<div class="dg-result fake dg-pop">
  <div class="dg-badge">!</div>
  <div class="dg-result-body">
    <div class="dg-result-title">{message}</div>
    <div class="dg-result-sub">Use a .jpg, .jpeg, .png, .webp, .mp4 or .mov file.</div>
  </div>
</div>
"""


def predict_file(file_obj):
    if file_obj is None:
        return EMPTY_HTML, None

    path = getattr(file_obj, "name", file_obj)
    mime, _ = mimetypes.guess_type(path)

    if mime and mime.startswith("image"):
        img = Image.open(path).convert("RGB")
        is_fake, conf, preview_img = classify(img)
        return verdict_html(is_fake, conf), preview_img

    if mime and mime.startswith("video"):
        cap = cv2.VideoCapture(path)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return error_html("Could not read this video"), None
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        is_fake, conf, preview_img = classify(img)
        return verdict_html(is_fake, conf, "Based on the first frame of the video."), preview_img

    return error_html("Unsupported file type"), None


# === Styling ===
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Unbounded:wght@500;800;900&family=Space+Grotesk:wght@400;500;700&display=swap');

html { scroll-behavior: smooth; }
:root, .gradio-container, .dark .gradio-container {
  --ink: #07030F; --plum: #160B33; --violet: #7C3AED; --cyan: #22E3FF; --pink: #FF3D81; --lime: #B6FF3B; --soft: #E9E3FF;
  --body-text-color: #fff; --body-text-color-subdued: #C4B8F0;
  --body-background-fill: #07030F; --background-fill-primary: #160B33; --background-fill-secondary: #160B33;
  --block-background-fill: transparent; --block-border-color: rgba(255,255,255,.14);
  --border-color-primary: rgba(255,255,255,.2); --block-label-text-color: #E9E3FF; --input-background-fill: #160B33;
}
body, .gradio-container {
  font-family: 'Space Grotesk', system-ui, sans-serif !important; color: #fff;
  background: #07030F !important; overflow-x: hidden;
}
/* living background */
body::before, body::after { content: ""; position: fixed; z-index: -1; border-radius: 50%; filter: blur(90px); pointer-events: none; }
body::before { width: 520px; height: 520px; left: -140px; top: 10%; background: rgba(124,58,237,.45); animation: drift1 14s ease-in-out infinite alternate; }
body::after { width: 460px; height: 460px; right: -120px; top: 50%; background: rgba(255,61,129,.3); animation: drift2 17s ease-in-out infinite alternate; }
@keyframes drift1 { to { transform: translate(180px, 260px) scale(1.2); } }
@keyframes drift2 { to { transform: translate(-200px, -240px) scale(1.25); } }

.gradio-container, .gradio-container .contain { max-width: 100% !important; width: 100% !important; margin: 0 !important; padding-left: 0 !important; padding-right: 0 !important; }
.gradio-container .gap { gap: 22px !important; }
.gradio-container .block:has(.dg-panel), .gradio-container .block:has(.dg-top), .gradio-container .block:has(.dg-ticker) {
  padding: 0 !important; background: none !important; border: none !important; box-shadow: none !important;
}
footer { display: none !important; }

/* Top bar */
.dg-top { display: flex; align-items: center; justify-content: space-between; padding: 14px 28px; }
.dg-brand { display: flex; align-items: center; gap: 12px; font-family: 'Unbounded', sans-serif; font-weight: 800; font-size: 1.1rem; }
.dg-brand svg { width: 36px; height: 40px; animation: bob 3.4s ease-in-out infinite; filter: drop-shadow(0 0 12px rgba(34,227,255,.7)); }
@keyframes bob { 50% { transform: translateY(-5px) rotate(-4deg); } }

/* Buttons */
.dg-btn { position: relative; overflow: hidden; display: inline-block; padding: 15px 32px; border-radius: 999px; font-weight: 700; font-size: .98rem;
  background: linear-gradient(90deg, var(--cyan), var(--lime)); color: #07030F !important; text-decoration: none !important;
  box-shadow: 0 0 0 0 rgba(34,227,255,.6); animation: pulse 2.4s infinite; transition: transform .18s; }
.dg-btn::after { content: ""; position: absolute; top: 0; left: -80%; width: 50%; height: 100%; transform: skewX(-20deg);
  background: linear-gradient(90deg, transparent, rgba(255,255,255,.65), transparent); animation: shine 3s infinite; }
.dg-btn:hover { transform: translateY(-3px) scale(1.04); }
.dg-btn.ghost { background: transparent; color: #fff !important; border: 1.5px solid rgba(255,255,255,.5); padding: 10px 24px; animation: none; }
.dg-btn.ghost::after { display: none; }
.dg-btn.ghost:hover { border-color: var(--cyan); color: var(--cyan) !important; box-shadow: 0 0 22px rgba(34,227,255,.45); }
@keyframes pulse { 70% { box-shadow: 0 0 0 16px rgba(34,227,255,0); } 100% { box-shadow: 0 0 0 0 rgba(34,227,255,0); } }
@keyframes shine { 0%, 55% { left: -80%; } 100% { left: 140%; } }

/* Panels */
.dg-panel { position: relative; overflow: hidden; border-radius: 32px; padding: 56px 50px; }
.dg-h2 { font-family: 'Unbounded', sans-serif; font-size: clamp(1.6rem, 3.6vw, 2.3rem); font-weight: 800; line-height: 1.15; margin: 0 0 16px; }
.dg-p { color: #D4CAF7; line-height: 1.7; font-size: 1rem; max-width: 46ch; margin: 0 0 26px; }
.grad { background: linear-gradient(90deg, var(--cyan), var(--pink), var(--lime), var(--cyan)); background-size: 300% 100%;
  -webkit-background-clip: text; background-clip: text; color: transparent; animation: flow 6s linear infinite; }
@keyframes flow { to { background-position: 300% 0; } }

/* Hero: the one big moment */
.dg-hero { min-height: 520px; border: 1px solid rgba(255,255,255,.1);
  background: radial-gradient(circle at 80% 20%, rgba(124,58,237,.7), transparent 55%), linear-gradient(160deg, #1C0F45, #07030F); }
.dg-grid-bg { position: absolute; inset: 0; opacity: .35;
  background-image: linear-gradient(rgba(255,255,255,.08) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.08) 1px, transparent 1px);
  background-size: 44px 44px; mask-image: radial-gradient(circle at 70% 40%, #000, transparent 70%); animation: gridmove 8s linear infinite; }
@keyframes gridmove { to { background-position: 0 44px, 44px 0; } }
.dg-dots i { position: absolute; width: 6px; height: 6px; border-radius: 50%; background: var(--cyan); box-shadow: 0 0 12px var(--cyan); opacity: 0; animation: rise 7s linear infinite; }
@keyframes rise { 10% { opacity: 1; } 100% { transform: translateY(-420px); opacity: 0; } }
.dg-hero-text { position: relative; z-index: 2; max-width: 540px; }
.dg-h1a { font-family: 'Unbounded', sans-serif; font-weight: 500; font-size: clamp(1rem, 2.4vw, 1.3rem); margin: 0 0 6px; color: var(--soft); }
.dg-h1b { position: relative; font-family: 'Unbounded', sans-serif; font-weight: 900; font-size: clamp(2.6rem, 7.5vw, 4.6rem); line-height: 1; margin: 0 0 18px; }
.glitch { position: relative; display: inline-block; }
.glitch::before, .glitch::after { content: attr(data-text); position: absolute; inset: 0; }
.glitch::before { color: var(--cyan); animation: gl1 3.2s infinite steps(1); }
.glitch::after { color: var(--pink); animation: gl2 3.2s infinite steps(1); }
@keyframes gl1 { 0%, 88%, 100% { transform: none; clip-path: inset(0 0 100% 0); } 90% { transform: translate(-6px, 2px); clip-path: inset(10% 0 55% 0); } 94% { transform: translate(5px, -2px); clip-path: inset(60% 0 8% 0); } }
@keyframes gl2 { 0%, 88%, 100% { transform: none; clip-path: inset(0 0 100% 0); } 91% { transform: translate(6px, -2px); clip-path: inset(45% 0 30% 0); } 96% { transform: translate(-5px, 3px); clip-path: inset(5% 0 75% 0); } }
.dg-rot { height: 1.5em; overflow: hidden; font-size: 1.15rem; font-weight: 700; color: var(--lime); margin-bottom: 14px; }
.dg-rot div { animation: rot 10s ease-in-out infinite; }
.dg-rot span { display: block; height: 1.5em; line-height: 1.5em; }
@keyframes rot { 0%, 20% { transform: translateY(0); } 25%, 45% { transform: translateY(-1.5em); } 50%, 70% { transform: translateY(-3em); } 75%, 95% { transform: translateY(-4.5em); } 100% { transform: translateY(0); } }

.dg-face { position: absolute; right: 36px; top: 28px; width: 350px; max-width: 42%; z-index: 1; animation: floaty 6s ease-in-out infinite; }
@keyframes floaty { 50% { transform: translateY(-16px) rotate(1.5deg); } }
.dg-sweep { animation: sweep 2.6s ease-in-out infinite alternate; }
@keyframes sweep { to { transform: translateY(255px); } }
.dg-orbit { transform-origin: 160px 170px; animation: spin 14s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
.dg-blink { animation: blink 1.6s infinite; } .dg-blink:nth-of-type(2n) { animation-delay: .5s; } .dg-blink:nth-of-type(3n) { animation-delay: 1s; }
@keyframes blink { 50% { opacity: .15; } }

/* Ticker */
.dg-ticker { overflow: hidden; border-block: 1px solid rgba(255,255,255,.14); padding: 14px 0; background: rgba(255,255,255,.03);
  mask-image: linear-gradient(90deg, transparent, #000 8%, #000 92%, transparent); }
.dg-track { display: flex; width: max-content; gap: 44px; animation: marquee 26s linear infinite; font-family: 'Unbounded', sans-serif; font-weight: 500; font-size: .9rem; color: var(--soft); white-space: nowrap; }
.dg-track b { color: var(--pink); font-weight: 800; }
.dg-ticker:hover .dg-track { animation-play-state: paused; }
@keyframes marquee { to { transform: translateX(-50%); } }

/* Report section */
.dg-report { display: grid; grid-template-columns: 1fr 1fr; gap: 48px; align-items: center; border: 1px solid rgba(255,255,255,.1); background: linear-gradient(160deg, #1A0E3F, #0B0620); }
.dg-frame { position: relative; margin: 0 24px 24px 0; perspective: 900px; }
.dg-frame::before { content: ""; position: absolute; inset: 22px -22px -22px 22px; border-radius: 22px; background: linear-gradient(135deg, var(--violet), var(--pink)); opacity: .8; animation: hue 8s linear infinite; }
@keyframes hue { to { filter: hue-rotate(360deg); } }
.dg-mock { position: relative; border-radius: 22px; padding: 26px; min-height: 250px; background: #160B33; border: 1px solid rgba(255,255,255,.2);
  display: flex; flex-direction: column; justify-content: flex-end; gap: 16px; transition: transform .4s; transform: rotateY(-8deg) rotateX(4deg); }
.dg-frame:hover .dg-mock { transform: rotateY(0) rotateX(0) scale(1.02); }
.dg-mock .dg-result { margin: 0; }
.dg-thumb { position: relative; overflow: hidden; height: 96px; border-radius: 14px; background: linear-gradient(120deg, rgba(34,227,255,.5), rgba(255,61,129,.5)); }
.dg-thumb::after { content: ""; position: absolute; left: 0; right: 0; height: 3px; background: #fff; box-shadow: 0 0 14px #fff; animation: scanY 2.2s ease-in-out infinite alternate; }
@keyframes scanY { from { top: 0; } to { top: calc(100% - 3px); } }

/* Steps */
.dg-steps { border: 1px solid rgba(255,255,255,.1); background: linear-gradient(160deg, #1C0F45 0%, #07030F 75%); min-height: 380px; }
.dg-steps::after { content: ""; position: absolute; right: -90px; top: -50px; width: 520px; height: 520px; border-radius: 50%;
  background: radial-gradient(circle, rgba(124,58,237,.6), transparent 62%), radial-gradient(circle at 70% 70%, rgba(34,227,255,.3), transparent 50%); animation: spin 30s linear infinite; }
.dg-steps-in { position: relative; z-index: 1; }
.dg-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 26px 40px; max-width: 580px; margin: 26px 0 32px; }
.dg-step { display: flex; align-items: center; gap: 14px; font-size: 1rem; font-weight: 500; transition: transform .2s; }
.dg-step:hover { transform: translateX(8px); }
.dg-num { flex: none; width: 44px; height: 44px; border-radius: 50%; border: 1.5px solid var(--cyan); display: grid; place-items: center; color: var(--cyan); font-family: 'Unbounded', sans-serif; font-weight: 800; transition: .2s; }
.dg-step:hover .dg-num { background: var(--cyan); color: var(--ink); box-shadow: 0 0 20px var(--cyan); }

/* Detector */
#detector { scroll-margin-top: 16px; }
.dg-detect { position: relative; background: linear-gradient(160deg, #1A0E3F, #07030F); border-radius: 32px; padding: 42px 40px 30px !important; border: 1px solid transparent !important;
  background-clip: padding-box; }
.dg-detect::before { content: ""; position: absolute; inset: -1px; z-index: -1; border-radius: 33px; background: linear-gradient(120deg, var(--cyan), var(--pink), var(--lime), var(--cyan)); background-size: 300% 300%; animation: flow 6s linear infinite; }
.dg-upload { border: 2px dashed rgba(34,227,255,.8) !important; border-radius: 20px !important; background: rgba(34,227,255,.05) !important; animation: breathe 2.8s ease-in-out infinite; transition: background .2s; }
.dg-upload:hover, .dg-upload:focus-within { background: rgba(34,227,255,.14) !important; }
.dg-upload * { color: #fff !important; }
@keyframes breathe { 50% { box-shadow: 0 0 28px rgba(34,227,255,.35), inset 0 0 24px rgba(34,227,255,.12); } }
.dg-preview { border-radius: 20px !important; margin-top: 14px; overflow: hidden; border: 1.5px solid rgba(255,255,255,.2) !important; }

/* Verdict */
.dg-result { display: flex; align-items: center; gap: 18px; padding: 20px 22px; border-radius: 22px; border: 1.5px solid; }
.dg-pop { animation: pop .55s cubic-bezier(.2,1.6,.4,1); }
@keyframes pop { from { transform: scale(.85); opacity: 0; } }
.dg-result.real { background: rgba(182,255,59,.12); border-color: var(--lime); box-shadow: 0 0 30px rgba(182,255,59,.25); }
.dg-result.fake { background: rgba(255,61,129,.14); border-color: var(--pink); box-shadow: 0 0 30px rgba(255,61,129,.3); }
.dg-result.fake.dg-pop { animation: pop .55s cubic-bezier(.2,1.6,.4,1), shake .5s .55s; }
@keyframes shake { 20%, 60% { transform: translateX(-7px); } 40%, 80% { transform: translateX(7px); } }
.dg-result.dg-empty { background: rgba(255,255,255,.04); border: 1.5px dashed rgba(255,255,255,.25); }
.dg-radar { flex: none; position: relative; width: 54px; height: 54px; border-radius: 50%; border: 1.5px solid var(--cyan); overflow: hidden; }
.dg-radar i { position: absolute; inset: 0; background: conic-gradient(from 0deg, rgba(34,227,255,.8), transparent 30%); animation: spin 2s linear infinite; }
.dg-badge { flex: none; width: 56px; height: 56px; border-radius: 50%; display: grid; place-items: center; font-size: 1.6rem; font-weight: 800; }
.real .dg-badge { background: var(--lime); color: var(--ink); } .fake .dg-badge { background: var(--pink); color: #fff; animation: beat 1s infinite; }
@keyframes beat { 50% { transform: scale(1.12); } }
.dg-result-body { flex: 1; min-width: 0; }
.dg-result-title { font-family: 'Unbounded', sans-serif; font-size: 1.2rem; font-weight: 800; }
.dg-result-sub { margin-top: 4px; color: #D4CAF7; font-size: .95rem; }
.dg-bar { margin-top: 12px; height: 10px; border-radius: 999px; background: rgba(255,255,255,.14); overflow: hidden; }
.dg-bar span { display: block; height: 100%; width: var(--w); border-radius: 999px; animation: fill 1.1s .2s cubic-bezier(.2,.8,.2,1) both; }
@keyframes fill { from { width: 0; } }
.real .dg-bar span { background: linear-gradient(90deg, var(--cyan), var(--lime)); } .fake .dg-bar span { background: linear-gradient(90deg, var(--pink), #FFB347); }
.dg-note { margin-top: 10px; font-size: .86rem; color: #C4B8F0; }
.dg-foot { text-align: center; color: #9C8FCC; font-size: .86rem; padding: 4px 12px 24px; }

@media (max-width: 760px) {
  .dg-panel { padding: 34px 24px; } .dg-face { display: none; }
  .dg-report { grid-template-columns: 1fr; gap: 36px; } .dg-grid { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }
"""

SHIELD = """<svg viewBox="0 0 64 72" aria-hidden="true"><defs><linearGradient id="sg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#22E3FF"/><stop offset="1" stop-color="#B6FF3B"/></linearGradient></defs>
<path d="M32 3 L59 13 V36 C59 52 47 64 32 69 C17 64 5 52 5 36 V13 Z" fill="url(#sg)"/>
<path d="M13 36 Q32 20 51 36 Q32 52 13 36 Z" fill="#07030F"/><circle cx="32" cy="36" r="7.5" fill="#22E3FF"/><circle cx="32" cy="36" r="3.2" fill="#07030F"/></svg>"""

TOP_HTML = f"""
<div class="dg-top">
  <div class="dg-brand">{SHIELD}<span>DeepGuard</span></div>
  <a class="dg-btn ghost" href="#detector">Scan now</a>
</div>
"""

DOTS = "".join(
    f'<i style="left:{(i * 53) % 96 + 2}%;bottom:{(i * 17) % 40}px;animation-delay:{(i * 0.9) % 7:.1f}s"></i>'
    for i in range(14)
)

HERO_HTML = f"""
<div class="dg-panel dg-hero">
  <div class="dg-grid-bg"></div>
  <div class="dg-dots">{DOTS}</div>
  <svg class="dg-face" viewBox="0 0 320 360" aria-hidden="true">
    <defs><clipPath id="dg-face-clip"><path d="M160 40 C100 40 80 100 85 160 C88 215 110 270 160 300 C210 270 232 215 235 160 C240 100 220 40 160 40 Z"/></clipPath></defs>
    <g class="dg-orbit"><ellipse cx="160" cy="170" rx="150" ry="55" fill="none" stroke="#FF3D81" stroke-width="1.5" opacity=".7" stroke-dasharray="6 8"/><circle cx="310" cy="170" r="6" fill="#FF3D81"/></g>
    <path d="M160 40 C100 40 80 100 85 160 C88 215 110 270 160 300 C210 270 232 215 235 160 C240 100 220 40 160 40 Z" fill="rgba(255,255,255,.07)" stroke="#E9E3FF" stroke-width="1.5"/>
    <g clip-path="url(#dg-face-clip)" stroke="rgba(233,227,255,.3)" fill="none">
      <path d="M80 100 Q160 80 240 100"/><path d="M78 140 Q160 120 242 140"/><path d="M80 185 Q160 170 240 185"/><path d="M90 230 Q160 215 232 230"/>
      <path d="M160 40 V300"/><path d="M125 40 Q110 170 140 300"/><path d="M195 40 Q210 170 180 300"/>
      <rect class="dg-sweep" x="60" y="40" width="200" height="7" fill="#22E3FF" stroke="none" opacity=".9"/>
    </g>
    <ellipse cx="130" cy="150" rx="15" ry="7" fill="none" stroke="#22E3FF" stroke-width="2"/><ellipse cx="190" cy="150" rx="15" ry="7" fill="none" stroke="#22E3FF" stroke-width="2"/>
    <path d="M160 160 L152 205 L168 205" fill="none" stroke="#E9E3FF" stroke-width="1.5"/><path d="M138 245 Q160 258 182 245" fill="none" stroke="#E9E3FF" stroke-width="1.5"/>
    <g fill="#B6FF3B"><circle class="dg-blink" cx="130" cy="150" r="3"/><circle class="dg-blink" cx="190" cy="150" r="3"/><circle class="dg-blink" cx="160" cy="205" r="3"/><circle class="dg-blink" cx="138" cy="245" r="3"/><circle class="dg-blink" cx="182" cy="245" r="3"/><circle class="dg-blink" cx="110" cy="100" r="3"/><circle class="dg-blink" cx="210" cy="100" r="3"/></g>
    <g stroke="#B6FF3B" stroke-width="4" fill="none" stroke-linecap="round">
      <path d="M62 62 V30 H94"/><path d="M258 62 V30 H226"/><path d="M62 290 V322 H94"/><path d="M258 290 V322 H226"/>
    </g>
  </svg>
  <div class="dg-hero-text">
    <p class="dg-h1a">Seeing is no longer believing.</p>
    <h1 class="dg-h1b"><span class="glitch" data-text="Spot the">Spot the</span><br><span class="grad">fake.</span></h1>
    <div class="dg-rot"><div><span>Face swaps, caught.</span><span>AI-made faces, exposed.</span><span>Edited videos, flagged.</span><span>Doctored photos, busted.</span></div></div>
    <p class="dg-p">Drop in a face image or video and DeepGuard tells you if it has been manipulated, before you trust it or share it.</p>
    <a class="dg-btn" href="#detector">Scan a file</a>
  </div>
</div>
"""

_TICK = "Face swaps <b>✦</b> Synthetic faces <b>✦</b> Edited videos <b>✦</b> Fake profiles <b>✦</b> Doctored photos <b>✦</b> Check it first <b>✦</b> "
TICKER_HTML = f'<div class="dg-ticker"><div class="dg-track"><span>{_TICK}</span><span>{_TICK}</span></div></div>'

REPORT_HTML = """
<div class="dg-panel dg-report">
  <div class="dg-frame">
    <div class="dg-mock">
      <div class="dg-thumb"></div>
      <div class="dg-result real">
        <div class="dg-badge">✓</div>
        <div class="dg-result-body">
          <div class="dg-result-title">Looks real</div>
          <div class="dg-result-sub">Sample result · Confidence: <b>97.0%</b></div>
          <div class="dg-bar"><span style="--w:97%"></span></div>
        </div>
      </div>
    </div>
  </div>
  <div>
    <h2 class="dg-h2">Your verdict in <span class="grad">seconds.</span></h2>
    <p class="dg-p">DeepGuard runs your upload through a ConvNeXt-Tiny model trained on real and fake faces. You get a clear verdict and a confidence score, no setup needed.</p>
    <a class="dg-btn" href="#how">See how it works</a>
  </div>
</div>
"""

STEPS_HTML = """
<div class="dg-panel dg-steps" id="how">
  <div class="dg-steps-in">
    <h2 class="dg-h2">Four steps from <span class="grad">doubt</span> to proof.</h2>
    <div class="dg-grid">
      <div class="dg-step"><span class="dg-num">1</span>Drop in your file</div>
      <div class="dg-step"><span class="dg-num">2</span>We scan the face</div>
      <div class="dg-step"><span class="dg-num">3</span>Read the verdict</div>
      <div class="dg-step"><span class="dg-num">4</span>Share with confidence</div>
    </div>
    <a class="dg-btn" href="#detector">Open the scanner</a>
  </div>
</div>
"""

DETECT_HEAD = """
<h2 class="dg-h2" style="margin-bottom:6px">Ready when you are. <span class="grad">Scan a file.</span></h2>
"""

FOOT_HTML = """
<div class="dg-foot">DeepGuard gives an estimate, not proof. It can be wrong, especially on images from sources it was not trained on.</div>
"""

# === Gradio UI ===
with gr.Blocks(title="DeepGuard | Spot the fake") as demo:
    gr.HTML(f"<style>{CSS}</style>")
    gr.HTML(TOP_HTML)
    gr.HTML(HERO_HTML)
    gr.HTML(TICKER_HTML)
    gr.HTML(REPORT_HTML)
    gr.HTML(STEPS_HTML)

    with gr.Column(elem_id="detector", elem_classes=["dg-detect"]):
        gr.HTML(DETECT_HEAD)
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                file_input = gr.File(
                    label="Drop an image or video here",
                    file_types=[".jpg", ".jpeg", ".png", ".webp", ".mp4", ".mov"],
                    elem_classes=["dg-upload"],
                )
            with gr.Column(scale=1):
                result = gr.HTML(EMPTY_HTML)
                preview = gr.Image(
                    label="Preview",
                    interactive=False,
                    show_label=False,
                    elem_classes=["dg-preview"],
                )

    gr.HTML(FOOT_HTML)

    file_input.change(fn=predict_file, inputs=file_input, outputs=[result, preview])

demo.launch()
