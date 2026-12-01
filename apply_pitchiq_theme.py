"""Apply the PitchIQ look to the scouting tool and make the landing page the front door.

Run it from the project folder whenever you're ready (and again any time; it's safe to re-run):

    python apply_pitchiq_theme.py

What it does
  1. Reads the scouting tool (app/index.html, or app/tool.html once you've switched over).
  2. Applies the PitchIQ night-game theme: colors, fonts, nav bar, footer, glowing strike zone.
     Your features and layout stay as they are, and print / PDF still comes out light.
  3. Saves the result as app/tool.html (your unthemed page is backed up as app/tool_before_theme.html)
     and puts the landing page (app/home.html) at app/index.html.
  4. Points serve.py's description and the README at the new pages.

If a style rule it expects isn't there (because the page changed), it skips that one and tells you.
"""
import re, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app"
MARK = "PitchIQ scout. Night-game broadcast theme"
TOKENS = '/* PitchIQ scout. Night-game broadcast theme on screen; print and "light" exports switch to the light tokens.\n   Layout: situation controls in one band, the call (pitch + location) side by side, then report and scorecard. */\n@font-face { font-family: "Big Shoulders Display"; font-weight: 700; font-display: swap; src: url("fonts/big-shoulders-display-latin-700-normal.woff2") format("woff2"); }\n@font-face { font-family: "Big Shoulders Display"; font-weight: 800; font-display: swap; src: url("fonts/big-shoulders-display-latin-800-normal.woff2") format("woff2"); }\n@font-face { font-family: "Archivo"; font-weight: 400; font-display: swap; src: url("fonts/archivo-latin-400-normal.woff2") format("woff2"); }\n@font-face { font-family: "Archivo"; font-weight: 500; font-display: swap; src: url("fonts/archivo-latin-500-normal.woff2") format("woff2"); }\n@font-face { font-family: "Archivo"; font-weight: 600; font-display: swap; src: url("fonts/archivo-latin-600-normal.woff2") format("woff2"); }\n:root {\n  color-scheme: dark;\n  --bg: #0A1628;          /* night sky */\n  --surface: #12213A;     /* broadcast panel */\n  --raised: #1A2D4B;\n  --ink: #F2F5F8;         /* chalk */\n  --ink-2: #AFBDD0;\n  --ink-3: #8193AE;\n  --line: #2A3F60;\n  --accent: #FFB627;      /* scoreboard amber */\n  --accent-ink: #1E1400;\n  --accent-soft: rgba(255, 182, 39, .14);\n  --glow: rgba(255, 182, 39, .45);\n  --zone-glow: rgba(242, 245, 248, .5);\n  --fb: #3987E5;          /* fastball */\n  --brk: #E8513F;         /* breaking ball */\n  --off: #13A39B;         /* offspeed */\n  --heat: 255, 182, 39;\n  --warn: #FFB627;\n  --err: #FF8A7A;\n  --font-display: "Big Shoulders Display", "Arial Narrow", sans-serif;\n  --font-body: "Archivo", "Helvetica Neue", Arial, sans-serif;\n  --font-mono: "Archivo", "Helvetica Neue", Arial, sans-serif;\n}\n:root[data-theme="light"] {\n  color-scheme: light;\n  --bg: #F4F6F9; --surface: #FFFFFF; --raised: #EEF2F7; --ink: #0A1628; --ink-2: #44536B; --ink-3: #6E7C92;\n  --line: #D8DFE8; --accent: #0E3A6B; --accent-ink: #FFFFFF; --accent-soft: #E3ECF6; --glow: transparent;\n  --zone-glow: transparent; --fb: #2A78D6; --brk: #D9452F; --off: #0F8F87; --heat: 42, 120, 214; --warn: #C98500; --err: #C0392B;\n}\n'
REPLACEMENTS = [
    ('body { background: var(--bg); color: var(--ink); font: 15px/1.5 var(--font-body); }',
     'body { background: var(--bg); color: var(--ink); font: 15px/1.5 var(--font-body); -webkit-font-smoothing: antialiased; }\n:root:not([data-theme="light"]) body { background:\n  radial-gradient(60vw 40vh at 8% -10%, rgba(220, 232, 255, .09), transparent 70%),\n  radial-gradient(60vw 40vh at 92% -10%, rgba(220, 232, 255, .07), transparent 70%), var(--bg); background-attachment: fixed; }'),
    ('h1, h2, h3 { font-family: var(--font-display); font-weight: 600; letter-spacing: .01em; margin: 0; text-wrap: balance; }\nh1 { font-size: 40px; line-height: 1.05; }\nh2 { font-size: 26px; }\nh3 { font-size: 19px; color: var(--ink-2); }',
     'h1, h2, h3 { font-family: var(--font-display); font-weight: 800; text-transform: uppercase; letter-spacing: .01em; margin: 0; text-wrap: balance; line-height: .95; }\nh1 { font-size: clamp(44px, 5.4vw, 68px); }\nh2 { font-size: 30px; }\nh3 { font-size: 21px; color: var(--ink-2); }'),
    ('.num { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }',
     '.num { font-variant-numeric: tabular-nums; }'),
    ('.card { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 18px; display: grid; gap: 14px; align-content: start; }',
     '.card { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 20px; display: grid; gap: 14px; align-content: start;\n  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .04); }'),
    ('.ctl > span { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--ink-3); }',
     '.ctl > span { font-size: 13px; font-weight: 500; color: var(--ink-3); }'),
    ('select { font: inherit; color: var(--ink); background: var(--surface);',
     'select { font: inherit; color: var(--ink); background: var(--raised);'),
    ('.seg button[aria-pressed="true"] { background: var(--accent); color: var(--surface); }',
     '.seg button[aria-pressed="true"] { background: var(--accent); color: var(--accent-ink); font-weight: 600; }'),
    ('.bases button[aria-pressed="true"] { background: var(--accent); color: var(--surface); border-color: var(--accent); }',
     '.bases button[aria-pressed="true"] { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); font-weight: 600; }'),
    ('.big { font: 700 46px/1 var(--font-display); }',
     '.big { font: 800 52px/.95 var(--font-display); text-transform: uppercase; }\n.big .num { color: var(--accent); text-shadow: 0 0 18px var(--glow); }'),
    ('th { font-weight: 500; color: var(--ink-3); font-size: 12px; text-transform: uppercase; letter-spacing: .05em; }',
     'th { font-weight: 500; color: var(--ink-3); font-size: 13px; }'),
    ('.stat b { display: block; font: 600 24px var(--font-display); }',
     '.stat b { display: block; font: 800 30px/1.05 var(--font-display); color: var(--accent); text-shadow: 0 0 14px var(--glow); }'),
    ('input[type="text"], input[type="number"] { font: inherit; color: var(--ink); background: var(--surface);',
     'input[type="text"], input[type="number"] { font: inherit; color: var(--ink); background: var(--raised);'),
    ('.btn.primary { background: var(--accent); color: var(--surface); }',
     '.btn.primary { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); font-weight: 600; }'),
    ('.err { color: #d03b3b; }',
     '.err { color: var(--err); }'),
    ('.tau .tl { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--ink-3); }',
     '.tau .tl { font-size: 13px; font-weight: 500; color: var(--ink-3); }'),
    ('.sitcard h4 { margin: 0; font: 600 12px var(--font-body); text-transform: uppercase; letter-spacing: .06em; color: var(--ink-3); }',
     '.sitcard h4 { margin: 0; font: 600 13px var(--font-body); color: var(--ink-3); }'),
    ('.print-only { display: none; }',
     '.print-only { display: none; }\n\n/* PitchIQ nav + footer (screen only) */\n.pq-nav { position: sticky; top: 0; z-index: 10; background: rgba(10, 22, 40, .88); backdrop-filter: blur(8px); border-bottom: 1px solid var(--line); }\n.pq-nav .in { max-width: 1120px; margin: 0 auto; padding: 0 20px; height: 60px; display: flex; align-items: center; gap: 24px; }\n.pq-nav img { height: 28px; display: block; }\n.pq-nav nav { margin-left: auto; display: flex; gap: 20px; align-items: center; }\n.pq-nav nav a { color: var(--ink-2); text-decoration: none; font-weight: 500; font-size: 15px; }\n.pq-nav nav a:hover, .pq-nav nav a[aria-current="page"] { color: var(--ink); }\n.pq-foot { max-width: 1120px; margin: 0 auto; padding: 8px 20px 48px; display: flex; flex-wrap: wrap; gap: 16px 32px; align-items: center; justify-content: space-between; color: var(--ink-3); font-size: 14px; }\n.pq-foot img { height: 24px; display: block; }\n.pq-foot a { color: var(--ink-2); text-decoration: none; margin-right: 18px; }\n.page-head { display: grid; gap: 10px; padding-top: 12px; }'),
    ('    --bg: #fff; --surface: #fff; --ink: #15191c; --ink-2: #4c5459; --ink-3: #7c858a; --line: #dde1de;\n    --accent: #1f4e79; --accent-soft: #e3ecf5; --fb: #2a78d6; --brk: #eb6834; --off: #1baf7a; --heat: 42, 120, 214;',
     '    --bg: #fff; --surface: #fff; --raised: #EEF2F7; --ink: #0A1628; --ink-2: #44536B; --ink-3: #6E7C92; --line: #D8DFE8;\n    --accent: #0E3A6B; --accent-ink: #fff; --accent-soft: #E3ECF6; --glow: transparent; --zone-glow: transparent;\n    --fb: #2A78D6; --brk: #D9452F; --off: #0F8F87; --heat: 42, 120, 214;'),
    ('  .no-print, .tip { display: none !important; }',
     '  .no-print, .tip, .pq-nav, .pq-foot { display: none !important; }\n  body { background: #fff !important; }'),
    ('<body>\n<div class="wrap">\n  <header style="display:grid;gap:6px">\n    <h1>D-III Next-Pitch Scout</h1>\n    <p class="sub">Predicts the next pitch class and location for the 2026 D-III title-game pitchers (Denison vs. Endicott). Three regression models are trained on 51,000 real Statcast pitches from Max Scherzer and Clayton Kershaw, then fitted to each pitcher\'s arsenal and to his command in the real game.</p>',
     '<body>\n<header class="pq-nav no-print">\n  <div class="in">\n    <a href="index.html" aria-label="PitchIQ home"><img src="brand/pitchiq-wordmark-on-dark.svg" alt="PitchIQ"></a>\n    <nav aria-label="Main">\n      <a href="index.html">Home</a>\n      <a href="tool.html" aria-current="page">Scout</a>\n      <a href="#scorecard">Model scorecard</a>\n    </nav>\n  </div>\n</header>\n<div class="wrap">\n  <header class="page-head">\n    <h1>Scout a pitcher</h1>\n    <p class="sub">Pick a pitcher, set the situation, and get PitchIQ\'s call: pitch-type odds from three models, where the pitch is headed, and a scouting report you can print or send. Models are trained on 51,043 real MLB pitches (Max Scherzer and Clayton Kershaw) and fitted to each pitcher\'s arsenal and his command in the 2026 D-III title game.</p>'),
    ('<section class="card no-print" aria-label="Model scorecard">',
     '<section class="card no-print" id="scorecard" aria-label="Model scorecard">'),
    ('</div>\n\n<script>',
     '</div>\n<footer class="pq-foot no-print">\n  <img src="brand/pitchiq-wordmark-on-dark.svg" alt="PitchIQ">\n  <span><a href="index.html">Home</a><a href="brand.html">Brand kit</a></span>\n  <span>MLB data from Baseball Savant (Statcast). Title-game results from the official box score.</span>\n</footer>\n\n<script>'),
    ('const isDark = () => { const t = document.documentElement.getAttribute("data-theme");\n  return t === "dark" || (t !== "light" && matchMedia("(prefers-color-scheme: dark)").matches); };',
     'const isDark = () => document.documentElement.getAttribute("data-theme") !== "light";'),
    ('  ctx.strokeStyle = css("--ink"); ctx.lineWidth = 2;\n  ctx.strokeRect(X(-SZ.half), Z(SZ.top), X(SZ.half) - X(-SZ.half), Z(SZ.bot) - Z(SZ.top));',
     '  ctx.save(); ctx.shadowColor = css("--zone-glow"); ctx.shadowBlur = 12;\n  ctx.strokeStyle = css("--ink"); ctx.lineWidth = 2.5;\n  ctx.strokeRect(X(-SZ.half), Z(SZ.top), X(SZ.half) - X(-SZ.half), Z(SZ.bot) - Z(SZ.top));\n  ctx.restore();'),
    ('<a class="btn no-print" href="chart.html" style="margin-left:auto;text-decoration:none">Chart pitches from video →</a>',
     '<a class="btn no-print" href="chart.html" style="margin-left:auto;text-decoration:none">Chart pitches from video</a>'),
]
FONTS = ('<link rel="icon" href="favicon.svg" type="image/svg+xml">\n<link rel="preconnect" href="https://fonts.googleapis.com">\n'
         '<link href="https://fonts.googleapis.com/css2?family=Big+Shoulders+Display:wght@700;800&family=Archivo:wght@400;500;600'
         '&display=swap" rel="stylesheet">')


def theme(s):
    notes = []
    if MARK in s:
        return s, ["already themed, left as is"]
    s = re.sub(r"<title>.*?</title>", "<title>PitchIQ Scout</title>", s, count=1, flags=re.S)
    m = re.search(r'<link rel="preconnect" href="https://fonts.googleapis.com">\s*<link href="https://fonts.googleapis.com/css2\?[^"]*" rel="stylesheet">', s)
    if m:
        s = s[:m.start()] + FONTS + s[m.end():]
    else:
        notes.append("font link not found (skipped)")
    a = s.find("/* Layout idea: a scout's clipboard.")
    if a < 0:
        a = s.find(":root {")
    b = s.find("* { box-sizing: border-box; }")
    if 0 <= a < b:
        s = s[:a] + TOKENS + s[b:]
    else:
        notes.append("color tokens block not found (skipped)")
    for old, new in REPLACEMENTS:
        if old in s:
            s = s.replace(old, new, 1)
        else:
            notes.append("skipped: " + old.strip().splitlines()[0][:72])
    s = s.replace("from D-III Next-Pitch Scout", "from PitchIQ")
    return s, notes


def main():
    index, tool, landing = APP / "index.html", APP / "tool.html", APP / "home.html"
    is_landing = lambda p: p.exists() and 'class="hero"' in p.read_text(encoding="utf-8")
    src = index if index.exists() and not is_landing(index) else tool
    if not src.exists():
        sys.exit("Can't find the scouting tool (app/index.html or app/tool.html).")
    html, notes = theme(src.read_text(encoding="utf-8"))
    if src == index:
        shutil.copy2(index, APP / "tool_before_theme.html")
    tool.write_text(html, encoding="utf-8")
    print(f"Scouting tool with the PitchIQ theme: {tool.relative_to(ROOT)}")
    if landing.exists():
        shutil.copy2(landing, index)
        print("Landing page is now app/index.html")
    for n in notes:
        print("  note:", n)
    docs = [(ROOT / "serve.py", [("Open the interactive scouting tool (app/index.html) in your browser.",
                                  "Open the PitchIQ site in your browser: landing page (app/index.html), scouting tool (app/tool.html).")]),
            (ROOT / "README.md", [("| `serve.py` | Opens the interactive scouting tool (`app/index.html`) in your browser. |",
                                   "| `serve.py` | Opens the PitchIQ site: landing page `app/index.html`, scouting tool `app/tool.html`, brand kit `app/brand.html`. |"),
                                  ("| `train.py` |", "| `apply_pitchiq_theme.py` | Re-applies the PitchIQ look to the scouting tool after edits (safe to re-run). |\n| `train.py` |")])]
    for f, pairs in docs:
        if f.exists():
            t = t0 = f.read_text(encoding="utf-8")
            for old, new in pairs:
                if old in t and new not in t:
                    t = t.replace(old, new, 1)
            if t != t0:
                f.write_text(t, encoding="utf-8")
                print(f"Updated {f.name}")
    print("Done. Run `python serve.py` to see the site.")


if __name__ == "__main__":
    main()
