"""The interactive T-rex: it grows with the model's F1 score and reacts to the page.

Growth stages (test micro F1 of the published model):
    egg < 0.40 <= hatchling < 0.55 <= juvenile < 0.70 <= adult < 0.85 <= tyrant
Moods: "idle", "roar" (a prediction just arrived), "sleep" (the API is offline).
"""
from __future__ import annotations

import html
from pathlib import Path

SVG = (Path(__file__).parent / "assets" / "trex.svg").read_text(encoding="utf-8")

STAGES = [  # (minimum F1, name, description)
    (0.00, "Egg", "Not hatched yet"),
    (0.40, "Hatchling", "Just out of its shell"),
    (0.55, "Juvenile", "Growing fast"),
    (0.70, "Adult", "A real predator"),
    (0.85, "Tyrant", "King of the tags"),
]


def stage_of(f1: float | None) -> int:
    """Index (0-4) of the growth stage reached with this F1 score."""
    if f1 is None:
        return 0
    return max(i for i, (low, _, _) in enumerate(STAGES) if f1 >= low)


def progress_to_next(f1: float, stage: int) -> float:
    """Share (0-1) of the way from the current stage to the next one."""
    if stage == len(STAGES) - 1:
        return 1.0
    low, high = STAGES[stage][0], STAGES[stage + 1][0]
    return min(max((f1 - low) / (high - low), 0.0), 1.0)


def trex_html(f1: float | None, version: str, mood: str = "idle", tags: list[str] | None = None) -> str:
    stage = stage_of(f1)
    name, desc = STAGES[stage][1:]
    stage_num = f"Stage {stage + 1}/5"
    if f1 is None:  # offline: the score is unknown, so show a sleeping T-rex rather than an egg
        stage, name, desc, stage_num = 2, "Asleep", "The prediction service is offline", "—"
        meter_text = "Its growth stage will show up once the model is back"
    elif stage == len(STAGES) - 1:
        meter_text = f"F1 {f1:.3f} · final stage reached"
    else:
        meter_text = f"F1 {f1:.3f} · grows into <b>{STAGES[stage + 1][1]}</b> at F1 {STAGES[stage + 1][0]:.2f}"
    def fill(i: int) -> float:
        if f1 is None:
            return 0.0
        return progress_to_next(f1, i) if i == stage else 1.0 if i < stage else 0.0

    segments = "".join(
        f'<span class="seg {"done" if i < stage and f1 is not None else ""}" title="{n}: F1 ≥ {low:.2f}">'
        f'<i style="width:{fill(i) * 100:.0f}%"></i></span>'
        for i, (low, n, _) in enumerate(STAGES))
    bubble = ""
    if mood == "roar" and tags:
        bubble = f'<div class="bubble">{" · ".join(html.escape(t) for t in tags[:3])}</div>'
    elif mood == "sleep":
        bubble = '<div class="bubble zzz">z z z</div>'

    return f"""<!DOCTYPE html><html><head><style>{CSS}</style></head><body>
<div class="card stage-{stage} mood-{mood}" id="card">
  <div class="top"><span class="label">Model mascot</span><span class="ver">{html.escape(version)}</span></div>
  <div class="scene">{bubble}{SVG}</div>
  <div class="evo">
    <div class="evo-head"><span class="stage-name">{name}</span><span class="stage-num">{stage_num}</span></div>
    <div class="segs">{segments}</div>
    <div class="evo-text">{desc}. {meter_text}.</div>
  </div>
</div>
<script>{JS}</script></body></html>"""


CSS = """
@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500&display=swap");
* { box-sizing: border-box; margin: 0; }
body { font-family: Inter, system-ui, sans-serif; background: transparent; padding: 2px; }
.card { background: #FFFFFF; border: 1px solid #E7E5E4; border-radius: 18px; padding: 14px 16px 14px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 12px 32px -18px rgba(6,95,70,.25); }
.top { display: flex; justify-content: space-between; font: 500 11px "JetBrains Mono", monospace; color: #78716C;
  text-transform: uppercase; letter-spacing: .08em; }
.ver { color: #047857; background: #ECFDF5; border-radius: 999px; padding: 2px 8px; text-transform: none; letter-spacing: 0; }
.scene { position: relative; height: 178px; display: flex; align-items: flex-end; justify-content: center;
  background: radial-gradient(60% 55% at 50% 70%, #ECFDF5 0%, rgba(236,253,245,0) 70%); border-radius: 12px; margin: 6px 0 10px; }
.rex { width: 100%; max-width: 330px; height: auto; overflow: visible; }

/* Stage visibility and size */
.egg { display: none; }
.stage-0 .egg { display: inline; } .stage-0 .body-wrap { display: none; }
.shell, .scutes { display: none; }
.stage-1 .shell { display: inline; }
.stage-3 .scutes, .stage-4 .scutes { display: inline; }
.stage-4 .scutes { fill: #F59E0B; }
.body-wrap { transform-box: view-box; transform-origin: 150px 165px; transition: transform .6s ease; }
.stage-1 .body-wrap { transform: scale(.62); }
.stage-2 .body-wrap { transform: scale(.80); }
.stage-3 .body-wrap { transform: scale(.93); }
.stage-4 .body-wrap { transform: scale(1); }
.egg { transform-box: view-box; transform-origin: 160px 168px; animation: wobble 4s ease-in-out infinite; }

/* Idle life: breathing, tail, blinking */
.breath { transform-box: view-box; transform-origin: 150px 160px; animation: breathe 3.6s ease-in-out infinite; }
.tail { transform-box: view-box; transform-origin: 170px 96px; animation: sway 5s ease-in-out infinite; }
.eye { transform-box: fill-box; transform-origin: center; animation: blink 5.5s infinite; }
.head { transform-box: view-box; transform-origin: 206px 66px; transition: transform .25s ease-out; }
.jaw { transform-box: view-box; transform-origin: 224px 64px; transition: transform .2s ease; }
.pupil { transition: transform .08s linear; }

/* Interactions */
.card:hover .jaw, .roaring .jaw { transform: rotate(14deg); }
.roaring .head { animation: roarhead .9s ease-in-out 2; }
.curious .head { transform: rotate(6deg) translateY(2px); }
.chewing .jaw { animation: chew .3s ease-in-out 2; }
.mood-sleep .eye { animation: none; transform: scaleY(.12); }
.mood-sleep .breath { animation-duration: 6s; }
.mood-sleep .head { transform: rotate(10deg); }

@keyframes breathe { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-1.5px); } }
@keyframes sway { 0%,100% { transform: rotate(0); } 50% { transform: rotate(-2.5deg); } }
@keyframes blink { 0%,94%,100% { transform: scaleY(1); } 96% { transform: scaleY(.1); } }
@keyframes wobble { 0%,80%,100% { transform: rotate(0); } 85% { transform: rotate(-4deg); } 90% { transform: rotate(4deg); } 95% { transform: rotate(-2deg); } }
@keyframes roarhead { 0%,100% { transform: rotate(0); } 40% { transform: rotate(-7deg); } }
@keyframes chew { 50% { transform: rotate(6deg); } }

/* Speech bubble */
.bubble { position: absolute; top: 6px; right: 8px; background: #047857; color: #fff; font: 500 12px "JetBrains Mono", monospace;
  padding: 6px 10px; border-radius: 10px 10px 2px 10px; animation: pop .35s ease-out both; max-width: 70%; }
.bubble.zzz { background: #E7E5E4; color: #57534E; }
@keyframes pop { from { opacity: 0; transform: translateY(6px) scale(.9); } to { opacity: 1; transform: none; } }

/* Evolution meter */
.evo-head { display: flex; justify-content: space-between; align-items: baseline; }
.stage-name { font-weight: 600; font-size: 15px; color: #1C1917; }
.stage-num { font: 500 11px "JetBrains Mono", monospace; color: #78716C; }
.segs { display: grid; grid-template-columns: repeat(5, 1fr); gap: 4px; margin: 8px 0 7px; }
.seg { height: 6px; background: #F5F5F4; border-radius: 999px; overflow: hidden; }
.seg i { display: block; height: 100%; background: #10B981; border-radius: 999px; }
.seg.done i { background: #047857; }
.evo-text { font-size: 12px; color: #78716C; line-height: 1.45; }
.evo-text b { color: #047857; font-weight: 600; }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
"""

# Runs inside the component iframe; reaches the page (same origin) to follow the mouse and the text fields.
JS = """
const card = document.getElementById('card');
const pupils = [...document.querySelectorAll('.pupil')];
const head = document.querySelector('.head');
let parentDoc = null, frame = null;
try { parentDoc = window.parent.document; frame = window.frameElement; } catch (e) {}

function look(clientX, clientY) {
  pupils.forEach(p => {
    const r = p.getBoundingClientRect();
    if (!r.width) return;
    const dx = clientX - (r.left + r.width / 2), dy = clientY - (r.top + r.height / 2);
    const d = Math.hypot(dx, dy) || 1, k = Math.min(1.6, d / 60);
    p.style.transform = `translate(${dx / d * k}px, ${dy / d * k}px)`;
  });
}
document.addEventListener('mousemove', e => look(e.clientX, e.clientY));
if (parentDoc && frame) {
  const isField = el => el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA');
  const handlers = {
    mousemove: e => { const f = frame.getBoundingClientRect(); look(e.clientX - f.left, e.clientY - f.top); },
    focusin: e => { if (isField(e.target)) card.classList.add('curious'); },
    focusout: e => { if (isField(e.target)) card.classList.remove('curious'); },
    input: e => {
      if (!isField(e.target)) return;
      card.classList.remove('chewing'); void card.offsetWidth; card.classList.add('chewing');
    },
  };
  Object.entries(handlers).forEach(([type, fn]) => parentDoc.addEventListener(type, fn));
  // The page keeps living when Streamlit redraws this frame: remove the listeners with it
  window.addEventListener('pagehide', () =>
    Object.entries(handlers).forEach(([type, fn]) => parentDoc.removeEventListener(type, fn)));
}
if (card.classList.contains('mood-roar')) {
  card.classList.add('roaring');
  setTimeout(() => card.classList.remove('roaring'), 1900);
}
"""
