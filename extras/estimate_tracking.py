# Fills SIMULATED pitch-tracking columns (pitch type, velo, spin, movement, location, batted balls)
# into the D-III game file. Not measured data: each row lists its estimated columns in `estimated_fields`.
#
#     python extras/estimate_tracking.py data/d3_title_game_pitch_by_pitch.csv \
#            data/scherzer_statcast_2015_2025.csv data/d3_title_game_ESTIMATED_tracking.csv
"""Model-based estimates of pitch-tracking fields for a game with no tracking data.
Inputs: measured pitch-by-pitch CSV (from official play-by-play), Statcast reference CSV.
Everything this script writes is SIMULATED and is listed per row in `estimated_fields`."""
import sys, numpy as np, pandas as pd

GAME, REF, OUT = sys.argv[1:4]
rng = np.random.default_rng(20260604)
G = 32.174
YF = 17 / 12

d = pd.read_csv(GAME, keep_default_na=False, dtype=str)
ref = pd.read_csv(REF, low_memory=False)

# ---------------- pitcher arsenals ----------------
# movement (pfx) in ft, catcher's view, RHP arm side = negative x
SHAPES = {
    "FF": dict(name="4-Seam Fastball", pfx=(-0.65, 1.25), spin=2200, ay=29, cls="FB"),
    "SI": dict(name="Sinker",          pfx=(-1.25, 0.65), spin=2100, ay=28, cls="FB"),
    "SL": dict(name="Slider",          pfx=(0.45, 0.15),  spin=2350, ay=23, cls="BRK"),
    "ST": dict(name="Sweeper",         pfx=(1.35, 0.05),  spin=2500, ay=23, cls="BRK"),
    "CU": dict(name="Curveball",       pfx=(0.75, -0.80), spin=2350, ay=21, cls="BRK"),
    "CH": dict(name="Changeup",        pfx=(-1.10, 0.45), spin=1550, ay=23, cls="OFF"),
}
# (velo mean per type, mix, release x/z, extension, arm angle)
ARSENAL = {
    # Anchored: Endicott release (4-seam tops ~93, two-seam ~90, slider 79-82 thrown 54.8%, ~17in HB)
    "Brady Stuart":    dict(v=dict(FF=91.0, SI=89.8, ST=80.5), mix=dict(FF=.24, SI=.30, ST=.46),
                            rx=-2.3, rz=5.75, ext=6.2, arm=38),
    # Generic D-III RHP profiles (no public pitch data found)
    "Devin Parker":    dict(v=dict(FF=87.5, SL=78.0, CH=80.0), mix=dict(FF=.55, SL=.30, CH=.15),
                            rx=-2.0, rz=5.70, ext=6.0, arm=40),
    "Evan Scully":     dict(v=dict(FF=88.0, SL=78.5, CH=80.5), mix=dict(FF=.55, SL=.30, CH=.15),
                            rx=-1.9, rz=6.05, ext=6.3, arm=45),
    "Mahoney Daunic":  dict(v=dict(FF=86.5, CU=73.0, CH=79.0), mix=dict(FF=.58, CU=.27, CH=.15),
                            rx=-2.1, rz=5.85, ext=5.9, arm=42),
    "Colby Correia":   dict(v=dict(FF=87.0, SL=77.5, CH=79.5), mix=dict(FF=.60, SL=.32, CH=.08),
                            rx=-2.2, rz=5.70, ext=5.9, arm=38),
    "Kyan Bagshaw":    dict(v=dict(FF=87.0, SL=77.5, CH=79.5), mix=dict(FF=.60, SL=.32, CH=.08),
                            rx=-2.2, rz=5.70, ext=5.9, arm=38),
    "Matt Pappalardo": dict(v=dict(FF=87.0, SL=77.5, CH=79.5), mix=dict(FF=.60, SL=.32, CH=.08),
                            rx=-2.2, rz=5.70, ext=5.9, arm=38),
}
ASSUMED_RHP = {"Colby Correia", "Kyan Bagshaw", "Matt Pappalardo"}

# P(outcome | pitch class), relative
LIK = {"ball": dict(FB=1.0, BRK=1.15, OFF=1.15),
       "called_strike": dict(FB=1.3, BRK=0.9, OFF=0.6),
       "swinging_strike": dict(FB=0.6, BRK=1.7, OFF=1.6),
       "foul": dict(FB=1.25, BRK=0.8, OFF=0.9),
       "hit_into_play": dict(FB=1.1, BRK=0.9, OFF=1.0),
       "hit_by_pitch": dict(FB=1.4, BRK=0.6, OFF=0.6)}

def choose_type(ars, balls, strikes, desc):
    w = {}
    for pt, m in ars["mix"].items():
        c = SHAPES[pt]["cls"]
        x = m * LIK[desc][c]
        if strikes == 2 and c != "FB": x *= 1.5
        if (balls - strikes) >= 2 or (balls, strikes) in [(2, 1), (3, 1), (3, 0)]:
            x *= 1.5 if c == "FB" else 0.7
        w[pt] = x
    k = list(w); p = np.array([w[i] for i in k]); p /= p.sum()
    return k[rng.choice(len(k), p=p)]

def in_zone(x, z, top, bot): return abs(x) <= 0.83 and bot <= z <= top

def location(desc, cls, top, bot):
    centers = {"FB": (-0.15, 2.75), "BRK": (0.45, 1.65), "OFF": (-0.35, 1.70)}
    cx, cz = centers[cls]
    for _ in range(500):
        if desc == "hit_by_pitch":
            return rng.normal(-1.55, 0.15), rng.normal(2.6, 0.35)
        if desc == "ball":
            x, z = rng.normal(cx, 0.85), rng.normal(cz, 0.9)
            if not in_zone(x, z, top + 0.1, bot - 0.1) and -3 < x < 3 and 0 < z < 5: return x, z
        elif desc == "called_strike":
            x, z = rng.uniform(-0.9, 0.9), rng.uniform(bot - 0.05, top + 0.05)
            if abs(x) > 0.55 or z < bot + 0.4 or z > top - 0.4 or rng.random() < 0.35: return x, z
        elif desc == "swinging_strike":
            chase = rng.random() < (0.6 if cls != "FB" else 0.35)
            x, z = rng.normal(cx, 0.6), rng.normal(cz, 0.6)
            if chase != in_zone(x, z, top, bot) and 0.3 < z < 4.6: return x, z
        else:  # foul / in play
            x, z = rng.normal(cx * 0.5, 0.45), rng.normal((top + bot) / 2 + (cz - 2.5) * 0.4, 0.5)
            iz = in_zone(x, z, top, bot)
            if iz or rng.random() < (0.25 if desc == "foul" else 0.15): return x, z
    return cx, cz

def zone_num(x, z, top, bot):
    if in_zone(x, z, top, bot):
        col = 0 if x < -0.83 / 3 else (1 if x <= 0.83 / 3 else 2)
        h = (top - bot) / 3
        row = 0 if z > top - h else (1 if z > bot + h else 2)
        return 1 + row * 3 + col
    mz = (top + bot) / 2
    return (11 if x < 0 else 12) if z >= mz else (13 if x < 0 else 14)

def trajectory(v_mph, rx, ry, rz, px, pz, pfx_x, pfx_z, ay):
    v = v_mph * 1.46667
    d_back = (ry - 50) / v
    vy0 = -v * 0.995
    for _ in range(3):
        a = 0.5 * ay
        t = (-vy0 - np.sqrt(vy0 ** 2 - 4 * a * (50 - YF))) / (2 * a)
        ax = 2 * pfx_x / t ** 2
        az = 2 * pfx_z / (1.10 * t ** 2) - G
        vx0 = (px - rx - 0.5 * ax * t ** 2) / (t + d_back)
        vz0 = (pz - rz - 0.5 * az * t ** 2) / (t + d_back)
        vy0 = -np.sqrt(max(v ** 2 * 0.99 - vx0 ** 2 - vz0 ** 2, 1))
    # break_length: max perpendicular gap (in) between path and straight line y=50 -> plate
    x50, z50 = rx + vx0 * d_back, rz + vz0 * d_back
    ts = np.linspace(0, t, 60)
    xs = x50 + vx0 * ts + 0.5 * ax * ts ** 2
    zs = z50 + vz0 * ts + 0.5 * az * ts ** 2
    f = ts / t
    gap = np.hypot(xs - (x50 + (px - x50) * f), zs - (z50 + (pz - z50) * f))
    return dict(vx0=vx0, vy0=vy0, vz0=vz0, ax=ax, ay=ay, az=az, t=t,
                break_length=gap.max() * 12,
                break_angle=np.degrees(np.arctan2(px - x50, z50 - pz)),
                api_z=-0.5 * az * t ** 2)

# ---------------- batted balls ----------------
BB = {"ground_ball": ((82, 9), (-6, 7)), "line_drive": ((92, 6), (15, 4)),
      "fly_ball": ((88, 7), (34, 6)), "popup": ((72, 8), (57, 6))}
SPRAY = {1: 0, 3: 38, 4: 18, 5: -35, 6: -16, 7: -28, 8: 0, 9: 28}

def batted_ball(ev_name, bbt, loc, des):
    low = des.lower()
    if "walk-off" in low:  # recap: hit off the right-field wall
        return "line_drive", rng.normal(101, 1.5), rng.normal(23, 1.5), None, 27
    if ev_name == "sac_bunt":
        return "ground_ball", rng.normal(32, 4), rng.normal(-22, 5), rng.normal(25, 5), 0
    if ev_name == "home_run":
        return "fly_ball", rng.normal(102.5, 2.5), rng.normal(28, 3), None, -24
    if ev_name in ("double", "triple"):
        b = "line_drive" if rng.random() < 0.6 else "fly_ball"
        return b, rng.normal(98, 3), rng.normal(19 if b == "line_drive" else 27, 3), None, \
            (SPRAY[loc] if loc else 18)
    if not bbt:
        if "fouls out" in low: bbt = "popup"
        elif "through the" in low or "up the middle" in low: bbt = "ground_ball"
        elif ev_name == "field_error": bbt = "ground_ball"
        else: bbt = "line_drive" if rng.random() < 0.6 else "ground_ball"
    (em, es), (am, as_) = BB[bbt]
    if ev_name == "single": em += 4
    if bbt == "fly_ball" and loc == 6: am, em = 50, 70   # shallow fly to SS
    if "double play" in low: em = 96
    ls = rng.normal(em, es)
    la = rng.normal(am, as_)
    if bbt == "ground_ball": la = min(la, 8)
    ang = SPRAY.get(loc, 0) if loc else 0
    if "left side" in low: ang = -25
    if "right side" in low: ang = 25
    if "right-center" in low: ang = 18
    return bbt, ls, la, None, ang

def distance(ls, la, bbt):
    if bbt == "ground_ball": return rng.normal(115, 25)
    v = ls * 1.46667
    k = 0.50 if la > 50 else 0.62
    return max(v ** 2 * np.sin(np.radians(2 * max(la, 5))) / G * k, 20)

# KNN lookups for xBA / xwOBA / xSLG / launch_speed_angle from the Statcast reference
bref = ref.dropna(subset=["launch_speed", "launch_angle", "estimated_ba_using_speedangle"])
bref = bref[bref.game_year >= 2023]
LS, LA = bref.launch_speed.to_numpy(float), bref.launch_angle.to_numpy(float)
def knn(ls, la, k=25):
    dist = np.hypot((LS - ls) / 3.0, (LA - la) / 3.0)
    idx = np.argsort(dist)[:k]
    s = bref.iloc[idx]
    return (s.estimated_ba_using_speedangle.astype(float).mean(),
            s.estimated_woba_using_speedangle.astype(float).mean(),
            s.estimated_slg_using_speedangle.astype(float).mean(),
            int(s.launch_speed_angle.mode().iloc[0]))

WOBA = {"single": .90, "double": 1.25, "triple": 1.60, "home_run": 2.00, "walk": .70,
        "hit_by_pitch": .70}

# ---------------- generate ----------------
batter_zone = {}
for b in d.batter_name.unique():
    top = rng.normal(3.42, 0.12); batter_zone[b] = (round(top, 3), round(top - rng.normal(1.83, 0.08), 3))

pitch_seq_n = {}
est_cols = set()
def setv(i, col, val, fmt=None):
    d.at[i, col] = "" if val is None else (fmt.format(val) if fmt else str(val)); est_cols.add(col)

for i, r in d.iterrows():
    pit, desc = r.pitcher_name, r.description
    ars = ARSENAL[pit]
    pitch_seq_n[pit] = pitch_seq_n.get(pit, 0) + 1
    n = pitch_seq_n[pit]
    pt = choose_type(ars, int(r.balls), int(r.strikes), desc)
    sh = SHAPES[pt]
    fatigue = 0.015 * max(0, n - 50)
    v = rng.normal(ars["v"][pt] - fatigue, 0.9 if sh["cls"] == "FB" else 1.1)
    rx, rz = rng.normal(ars["rx"], 0.1), rng.normal(ars["rz"] - (0.1 if sh["cls"] != "FB" else 0), 0.08)
    ext = rng.normal(ars["ext"], 0.12); ry = 60.5 - ext
    pfx_x, pfx_z = rng.normal(sh["pfx"][0], 0.13), rng.normal(sh["pfx"][1], 0.13)
    spin = rng.normal(sh["spin"], 90)
    top, bot = batter_zone[r.batter_name]
    px, pz = location(desc, sh["cls"], top, bot)
    tr = trajectory(v, rx, ry, rz, px, pz, pfx_x, pfx_z, rng.normal(sh["ay"], 1.5))
    axis_mag = (180 - np.degrees(np.arctan2(pfx_x, pfx_z))) % 360

    setv(i, "pitch_type", pt); setv(i, "pitch_name", sh["name"])
    setv(i, "release_speed", v, "{:.1f}"); setv(i, "effective_speed", v + 1.67 * ext - 10.8, "{:.1f}")
    setv(i, "release_pos_x", rx, "{:.2f}"); setv(i, "release_pos_z", rz, "{:.2f}")
    setv(i, "release_pos_y", ry, "{:.2f}"); setv(i, "release_extension", ext, "{:.1f}")
    setv(i, "release_spin_rate", int(round(spin)))
    setv(i, "spin_rate_deprecated", int(round(spin * rng.normal(0.97, 0.03))))
    setv(i, "spin_dir", int(round(axis_mag)))
    setv(i, "spin_axis", int(round((axis_mag + rng.normal(0, 8)) % 360)))
    setv(i, "pfx_x", pfx_x, "{:.2f}"); setv(i, "pfx_z", pfx_z, "{:.2f}")
    setv(i, "plate_x", px, "{:.3f}"); setv(i, "plate_z", pz, "{:.3f}")
    setv(i, "sz_top", top, "{:.3f}"); setv(i, "sz_bot", bot, "{:.3f}")
    setv(i, "zone", zone_num(px, pz, top, bot))
    for k in ("vx0", "vy0", "vz0", "ax", "ay", "az"): setv(i, k, tr[k], "{:.4f}")
    setv(i, "break_angle_deprecated", tr["break_angle"], "{:.1f}")
    setv(i, "break_length_deprecated", tr["break_length"], "{:.1f}")
    setv(i, "api_break_x_arm", -pfx_x, "{:.2f}")
    setv(i, "api_break_z_with_gravity", tr["api_z"], "{:.2f}")
    if r.stand in ("L", "R"):
        setv(i, "api_break_x_batter_in", (-pfx_x) * (1 if r.stand == "R" else -1), "{:.2f}")
    setv(i, "arm_angle", rng.normal(ars["arm"], 2), "{:.1f}")
    if pit in ASSUMED_RHP:
        d.at[i, "p_throws"] = "R"; est_cols.add("p_throws")

    swung = desc in ("swinging_strike", "foul", "hit_into_play")
    if swung and r.events != "sac_bunt":
        setv(i, "bat_speed", rng.normal(68 if desc != "swinging_strike" else 66, 4), "{:.1f}")
        setv(i, "swing_length", rng.normal(7.1, 0.5), "{:.1f}")

    if desc == "hit_into_play":
        loc = int(r.hit_location) if r.hit_location else None
        ev_, low_ = r.events, r.des.lower()
        for _try in range(400):
            bbt, ls, la, dist, ang = batted_ball(ev_, r.bb_type, loc, r.des)
            dist = distance(ls, la, bbt) if dist is None else dist
            ok = True
            if ev_ in ("field_out", "double_play") and bbt == "fly_ball":
                ok = (120 <= dist <= 200) if loc == 6 else (220 <= dist <= 325)
            if ev_ in ("field_out", "double_play") and bbt == "line_drive":
                ok = dist <= (150 if loc in (4, 6) else 300)
            if ev_ in ("double", "triple"): ok = 250 <= dist <= 385
            if ev_ == "home_run": ok = 335 <= dist <= 410
            if ev_ == "single" and bbt == "line_drive": ok = 150 <= dist <= 260
            if bbt == "popup": ok = dist <= 170
            if "walk-off" in low_: ok = 295 <= dist <= 330
            if ok: break
        if not r.bb_type: setv(i, "bb_type", bbt)
        setv(i, "launch_speed", ls, "{:.1f}"); setv(i, "launch_angle", int(round(la)))
        setv(i, "hit_distance_sc", int(round(dist)))
        setv(i, "hc_x", 125.42 + dist / 2.5 * np.sin(np.radians(ang)), "{:.2f}")
        setv(i, "hc_y", 198.27 - dist / 2.5 * np.cos(np.radians(ang)), "{:.2f}")
        xba, xw, xs, lsa = knn(ls, la)
        setv(i, "estimated_ba_using_speedangle", xba, "{:.3f}")
        setv(i, "estimated_woba_using_speedangle", xw, "{:.3f}")
        setv(i, "estimated_slg_using_speedangle", xs, "{:.3f}")
        setv(i, "launch_speed_angle", lsa)
        setv(i, "hyper_speed", max(ls, 88), "{:.1f}")

    # outcome-derived values (deterministic from the real result, not simulated)
    if r.events:
        ev = r.events
        d.at[i, "woba_value"] = f"{WOBA.get(ev, 0.0):.2f}"
        d.at[i, "woba_denom"] = "0" if ev == "sac_bunt" else "1"
        d.at[i, "babip_value"] = "1" if ev in ("single", "double", "triple") else "0"
        d.at[i, "iso_value"] = {"double": "1", "triple": "2", "home_run": "3"}.get(ev, "0")

est = sorted(est_cols)
d["estimated_fields"] = "SIMULATED (not measured): " + ";".join(est)
for i, r in d.iterrows():
    if r.pitcher_name in ASSUMED_RHP:
        d.at[i, "estimated_fields"] += " | p_throws assumed R"
d.to_csv(OUT, index=False)
print("rows", len(d), "| simulated columns:", len(est))
