"""Next-pitch & location prediction pipeline (v2: multiple MLB training pitchers).

Trains on REAL Statcast pitches from several MLB pitchers (here Max Scherzer, RHP, and Clayton
Kershaw, LHP). Left-handers are mirrored into a right-hander frame (plate_x flipped, batter side
flipped) so "same-side" and "opposite-side" matchups line up.

Evaluation:
  1. cross-validation by game, pooled (models see pitcher identity)
  2. pitcher-to-pitcher transfer: train on one pitcher, predict the other knowing only his overall
     mix -- the closest proxy for predicting a D-III pitcher the models have never seen
  3. future seasons: train through 2023, test 2024-25, mix-adjusted

Prediction for a new pitcher: each training pitcher acts as an "expert"; his predicted
probabilities are divided by his own mix (giving mix-neutral situational propensities), averaged
over experts, and the tool multiplies by the target pitcher's mix.

Usage (defaults shown; run from the project folder):
    python train.py
    python train.py --mlb data/scherzer_statcast_2015_2025.csv data/kershaw_statcast_2015_2025.csv \
                    --d3 data/d3_title_game_pitch_by_pitch.csv --out app

Add more MLB pitchers by dropping Baseball Savant pitch-level CSVs into data/ with "statcast" in the
file name, or by listing them after --mlb. Training takes about 5-15 minutes on a laptop.
"""
import sys, json, itertools, argparse, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error
from scouting_stats import game_tendencies

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description="Train the next-pitch models and export app/model_bundle.json")
ap.add_argument("--mlb", nargs="+", default=sorted(str(p) for p in (ROOT / "data").glob("*statcast*.csv")),
                help="Baseball Savant pitch-level CSVs for the MLB training pitchers")
ap.add_argument("--d3", default=str(ROOT / "data" / "d3_title_game_pitch_by_pitch.csv"),
                help="Pitch-by-pitch CSV of the D-III game (real results)")
ap.add_argument("--out", default=str(ROOT / "app"), help="Folder to write model_bundle.json into")
args = ap.parse_args()
OUT, D3, MLB = args.out, args.d3, args.mlb
if not MLB:
    sys.exit("No MLB training files found. Put Statcast CSVs in data/ (name containing 'statcast') or pass --mlb.")
Path(OUT).mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore")
T0 = time.time()
def step(msg): print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)
step("training on: " + ", ".join(Path(m).name for m in MLB))
CLASSES = ["FB", "BRK", "OFF"]
CLASS_OF = {"FF": "FB", "SI": "FB", "FC": "FB", "SL": "BRK", "ST": "BRK", "CU": "BRK", "KC": "BRK",
            "SV": "BRK", "CS": "BRK", "CH": "OFF", "FS": "OFF"}
RESULT_OF = {"ball": "ball", "blocked_ball": "ball", "hit_by_pitch": "ball", "pitchout": "ball",
             "called_strike": "called", "swinging_strike": "whiff", "swinging_strike_blocked": "whiff",
             "missed_bunt": "whiff", "foul": "foul", "foul_tip": "foul", "foul_bunt": "foul",
             "bunt_foul_tip": "foul"}
CAT = ["count", "prev_class", "prev_result", "stand"]
NUM = ["balls", "strikes", "outs_when_up", "r1", "r2", "r3", "tto", "pitch_count", "score_diff", "inning"]
MIN_SHARE = 0.03   # an expert only speaks for classes he throws at least this often


def log_loss(y, p, labels=CLASSES):
    idx = pd.Series(range(len(labels)), index=labels).reindex(np.asarray(y)).values
    p = np.clip(np.asarray(p, float), 1e-6, 1); p = p / p.sum(1, keepdims=True)
    return float(-np.mean(np.log(p[np.arange(len(p)), idx])))


def acc(y, p): return float(accuracy_score(y, np.array(CLASSES)[np.asarray(p).argmax(1)]))


def features(df, pitcher_col):
    df = df.copy()
    df["_g"] = df["game_pk"].astype(str) + "_" + df["game_date"].astype(str)
    df = df.sort_values(["_g", "at_bat_number", "pitch_number"]).reset_index(drop=True)
    df["pclass"] = df["pitch_type"].map(CLASS_OF)
    pa = df.groupby(["_g", "at_bat_number"])
    df["prev_class"] = pa["pclass"].shift(1).fillna("none")
    df["prev_result"] = pa["description"].shift(1).map(RESULT_OF).fillna("none")
    df.loc[df["pitch_number"].astype(int) == 1, ["prev_class", "prev_result"]] = "none"
    for c, r in zip(["on_1b", "on_2b", "on_3b"], ["r1", "r2", "r3"]):
        df[r] = (df[c].notna() & (df[c].astype(str).str.strip() != "")).astype(int)
    df["balls"] = df["balls"].astype(int).clip(0, 3)
    df["strikes"] = df["strikes"].astype(int).clip(0, 2)
    df["count"] = df["balls"].astype(str) + "-" + df["strikes"].astype(str)
    df["outs_when_up"] = df["outs_when_up"].astype(int)
    df["tto"] = pd.to_numeric(df["n_thruorder_pitcher"], errors="coerce").fillna(1).clip(1, 3)
    df["pitch_count"] = df.groupby(["_g", pitcher_col]).cumcount()
    df["score_diff"] = (pd.to_numeric(df["fld_score"]) - pd.to_numeric(df["bat_score"])).clip(-5, 5)
    df["inning"] = df["inning"].astype(int).clip(1, 9)
    return df


# ---------------- 1. data: pooled, mirrored into a right-hander frame ----------------
frames = []
for path in MLB:
    r = pd.read_csv(path, low_memory=False)
    r = r[r.pitch_type.isin(CLASS_OF) & ~r.description.isin(["intent_ball", "automatic_ball",
                                                              "automatic_strike", "pitchout"])]
    r = r[r.stand.isin(["L", "R"])].copy()
    lefty = r.p_throws.eq("L")
    r.loc[lefty, "plate_x"] = -r.loc[lefty, "plate_x"]
    r.loc[lefty, "stand"] = r.loc[lefty, "stand"].map({"L": "R", "R": "L"})
    frames.append(features(r, "player_name"))
mlb = pd.concat(frames, ignore_index=True)
mlb["pitcher"] = mlb["player_name"]
PITCHERS = sorted(mlb.pitcher.unique())
hand = mlb.groupby("pitcher").p_throws.first().to_dict()
step(f"loaded {len(mlb):,} pitches: {mlb.pitcher.value_counts().to_dict()}")

XC = CAT + ["pitcher"] + NUM     # pooled models see pitcher identity
XN = CAT + NUM                   # single-pitcher (transfer) models
pre = lambda cat: ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                                     ("n", StandardScaler(), NUM)])


def clf_makers(cat, final=False):
    return {
        "Multinomial logistic": make_pipeline(pre(cat), LogisticRegression(max_iter=3000, C=0.1)),
        "Random forest": make_pipeline(pre(cat), RandomForestClassifier(
            n_estimators=300 if final else 150, min_samples_leaf=60, n_jobs=-1, random_state=1)),
        "Gradient boosting": make_pipeline(pre(cat), HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=60, random_state=1)),
    }


def reg_makers(cat, final=False):
    pre_l = lambda: ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                                       ("n", StandardScaler(), NUM)])
    return {
        "Linear regression": make_pipeline(pre_l(), LinearRegression()),
        "Random forest": make_pipeline(pre_l(), RandomForestRegressor(
            n_estimators=250 if final else 120, min_samples_leaf=40, n_jobs=-1, random_state=1)),
        "Gradient boosting": make_pipeline(pre_l(), HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.05, max_leaf_nodes=24, random_state=1)),
    }


MODELS = list(clf_makers(XC))
REGS = list(reg_makers(XC))


def proba(m, X):
    return pd.DataFrame(m.predict_proba(X), columns=m.classes_).reindex(columns=CLASSES).fillna(0).values


def mix_of(y, w=None):
    s = pd.Series(np.ones(len(y)) if w is None else np.asarray(w), index=np.asarray(y)).groupby(level=0).sum()
    s = s.reindex(CLASSES).fillna(0)
    return (s / s.sum()).values


def shift(p, pi_from, pi_to):
    q = p * (pi_to / np.clip(pi_from, 1e-6, None))
    return q / q.sum(1, keepdims=True)


metrics = {"pitch_type": [], "location": [], "n_train": int(len(mlb)),
           "pitchers": {p: dict(n=int((mlb.pitcher == p).sum()), throws=hand[p],
                                mix=dict(zip(CLASSES, mix_of(mlb.pclass[mlb.pitcher == p]).round(3).tolist())))
                        for p in PITCHERS}}


def rec(model, ev, y, p):
    metrics["pitch_type"].append(dict(model=model, eval=ev, log_loss=round(log_loss(y, p), 4),
                                      accuracy=round(acc(y, p), 4), n=int(len(y))))


def rec_loc(model, ev, tgt, y, p):
    metrics["location"].append(dict(model=model, eval=ev, target=tgt,
                                    rmse=round(float(mean_squared_error(y, p) ** .5), 4),
                                    mae=round(float(mean_absolute_error(y, p)), 4)))


# ---------------- 2a. cross-validation by game (pooled, pitcher-aware) ----------------
gkf = GroupKFold(n_splits=5)
P = {n: np.zeros((len(mlb), 3)) for n in MODELS + ["base_mix", "base_count"]}
for tr_i, te_i in gkf.split(mlb, groups=mlb._g):
    a, b = mlb.iloc[tr_i], mlb.iloc[te_i]
    for pit in PITCHERS:
        sel = (b.pitcher == pit).values
        ta = a[a.pitcher == pit]
        P["base_mix"][te_i[sel]] = mix_of(ta.pclass)
        tab = pd.crosstab(ta["count"], ta.pclass, normalize="index").reindex(columns=CLASSES).fillna(1e-3)
        P["base_count"][te_i[sel]] = tab.reindex(b["count"][sel]).values
    for n, m in clf_makers(XC).items():
        m.fit(a[XC], a.pclass); P[n][te_i] = proba(m, b[XC])
P["ens"] = np.mean([P[n] for n in MODELS], axis=0)
ev = "cv-by-game"
rec("Baseline: known overall mix", ev, mlb.pclass, P["base_mix"])
rec("Baseline: by-count mix", ev, mlb.pclass, P["base_count"])
for n in MODELS: rec(n, ev, mlb.pclass, P[n])
rec("Ensemble (average)", ev, mlb.pclass, P["ens"])
# reliability (fastball) for the ensemble
pe = P["ens"][:, 0]; dec = pd.qcut(pe, 5, labels=False, duplicates="drop")
metrics["calibration_fb"] = [dict(pred=round(float(pe[dec == k].mean()), 3),
                                  obs=round(float((mlb.pclass.values[dec == k] == "FB").mean()), 3))
                             for k in sorted(set(dec))]

LC = CAT + ["pclass", "pitcher"]
ml = mlb.dropna(subset=["plate_x", "plate_z"]).reset_index(drop=True)
LP = {}
for tgt in ["plate_x", "plate_z"]:
    pr = {n: np.zeros(len(ml)) for n in REGS + ["base"]}
    for tr_i, te_i in gkf.split(ml, groups=ml._g):
        a, b = ml.iloc[tr_i], ml.iloc[te_i]
        means = a.groupby(["pitcher", "pclass"])[tgt].mean()
        pr["base"][te_i] = [means.get((p, c), a[tgt].mean()) for p, c in zip(b.pitcher, b.pclass)]
        for n, m in reg_makers(LC).items():
            m.fit(a[LC + NUM], a[tgt]); pr[n][te_i] = m.predict(b[LC + NUM])
    pr["ens"] = np.mean([pr[n] for n in REGS], axis=0)
    LP[tgt] = pr
    rec_loc("Baseline: mean by pitch class", "cv-by-game", tgt, ml[tgt], pr["base"])
    for n in REGS: rec_loc(n, "cv-by-game", tgt, ml[tgt], pr[n])
    rec_loc("Ensemble (average)", "cv-by-game", tgt, ml[tgt], pr["ens"])
step("cross-validation done")

# ---------------- 2b. pitcher-to-pitcher transfer (the D-III proxy) ----------------
LCN = CAT + ["pclass"]
TAUS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]
tau_rows = []
for src in PITCHERS:
    for dst in PITCHERS:
        if src == dst: continue
        a, b = mlb[mlb.pitcher == src], mlb[mlb.pitcher == dst]
        ev = f"transfer: {src.split(',')[0]} -> {dst.split(',')[0]}"
        pi_a, pi_b = mix_of(a.pclass), mix_of(b.pclass)   # target's overall mix is "known" (scouting)
        rec("Baseline: known overall mix", ev, b.pclass, np.tile(pi_b, (len(b), 1)))
        tab = pd.crosstab(a["count"], a.pclass, normalize="index").reindex(columns=CLASSES).fillna(1e-3)
        rec("Baseline: by-count mix", ev, b.pclass, shift(tab.reindex(b["count"]).values, pi_a, pi_b))
        ps, qs = [], []
        for n, m in clf_makers(XN).items():
            m.fit(a[XN], a.pclass); raw = proba(m, b[XN])
            p = shift(raw, pi_a, pi_b); ps.append(p); qs.append(raw / np.clip(pi_a, 1e-6, None)); rec(n, ev, b.pclass, p)
        rec("Ensemble (average)", ev, b.pclass, np.mean(ps, axis=0))
        # shrinkage curve: p ∝ pi_target * q^tau  (tau=0 -> known mix only, tau=1 -> full model)
        q_ens = np.mean(qs, axis=0)
        for t in TAUS:
            pt = pi_b * q_ens ** t; pt = pt / pt.sum(1, keepdims=True)
            tau_rows.append(dict(direction=ev, tau=t, log_loss=round(log_loss(b.pclass, pt), 4),
                                 accuracy=round(acc(b.pclass, pt), 4)))
        al, bl = a.dropna(subset=["plate_x", "plate_z"]), b.dropna(subset=["plate_x", "plate_z"])
        for tgt in ["plate_x", "plate_z"]:
            means = al.groupby("pclass")[tgt].mean()
            rec_loc("Baseline: mean by pitch class", ev, tgt, bl[tgt], bl.pclass.map(means).fillna(al[tgt].mean()))
            preds = []
            for n, m in reg_makers(LCN).items():
                m.fit(al[LCN + NUM], al[tgt]); p = m.predict(bl[LCN + NUM]); preds.append(p)
                rec_loc(n, ev, tgt, bl[tgt], p)
            rec_loc("Ensemble (average)", ev, tgt, bl[tgt], np.mean(preds, axis=0))
tau_df = pd.DataFrame(tau_rows)
tau_mean = tau_df.groupby("tau").log_loss.mean()
TAU = float(tau_mean.idxmin())
metrics["tau_curve"] = tau_rows
metrics["tau_selected"] = TAU
step(f"transfer tests done; trust level selected = {TAU}")

# ---------------- 2c. future seasons, mix-adjusted ----------------
tr, te = mlb[mlb.game_year <= 2023], mlb[mlb.game_year >= 2024]
ev = "future seasons, mix-adjusted"
base_mix = np.zeros((len(te), 3)); base_cnt = np.zeros((len(te), 3)); ps = {n: np.zeros((len(te), 3)) for n in MODELS}
fitted = {n: m.fit(tr[XC], tr.pclass) for n, m in clf_makers(XC).items()}
for pit in PITCHERS:
    sel = (te.pitcher == pit).values
    pa_, pb_ = mix_of(tr.pclass[tr.pitcher == pit]), mix_of(te.pclass[sel])
    base_mix[sel] = pb_
    ta = tr[tr.pitcher == pit]
    tab = pd.crosstab(ta["count"], ta.pclass, normalize="index").reindex(columns=CLASSES).fillna(1e-3)
    base_cnt[sel] = shift(tab.reindex(te["count"][sel]).values, pa_, pb_)
    for n, m in fitted.items(): ps[n][sel] = shift(proba(m, te[sel][XC]), pa_, pb_)
rec("Baseline: known overall mix", ev, te.pclass, base_mix)
rec("Baseline: by-count mix", ev, te.pclass, base_cnt)
for n in MODELS: rec(n, ev, te.pclass, ps[n])
rec("Ensemble (average)", ev, te.pclass, np.mean([ps[n] for n in MODELS], axis=0))
step("future-season test done")

# ---------------- 3. final models: all data, recency-weighted, pitcher-aware ----------------
w = 2.0 ** ((mlb.game_year - 2025) / 3.0)
final_clf = clf_makers(XC, final=True)
for n, m in final_clf.items():
    m.fit(mlb[XC], mlb.pclass, **{m.steps[-1][0] + "__sample_weight": w.values})
wl = 2.0 ** ((ml.game_year - 2025) / 3.0)
final_loc = {}
for tgt in ["plate_x", "plate_z"]:
    for n, m in reg_makers(LC, final=True).items():
        m.fit(ml[LC + NUM], ml[tgt], **{m.steps[-1][0] + "__sample_weight": wl.values})
        final_loc[(n, tgt)] = m
expert_mix = {p: mix_of(mlb.pclass[mlb.pitcher == p], w[mlb.pitcher == p]) for p in PITCHERS}
step("final models fitted")

rf = final_clf["Random forest"]
imp = pd.Series(rf[-1].feature_importances_, index=rf[0].get_feature_names_out())
def fname(s):
    if s.startswith("c__"):
        base = s[3:]
        for c in CAT + ["pitcher"]:
            if base.startswith(c + "_"): return c
    return s.split("__")[1]
grp = imp.groupby(fname).sum().sort_values(ascending=False)
metrics["importance"] = [{"feature": k, "importance": round(float(v), 4)} for k, v in grp.items()]

# location residual covariance (pooled CV ensemble) + command curve
resid_cov = {}
for c in CLASSES:
    s_ = (ml.pclass == c).values
    r = np.c_[ml.plate_x.values[s_] - LP["plate_x"]["ens"][s_], ml.plate_z.values[s_] - LP["plate_z"]["ens"][s_]]
    resid_cov[c] = np.cov(r.T).round(4).tolist()
zone_in = (ml.plate_x.abs() <= 0.83) & (ml.plate_z >= ml.sz_bot) & (ml.plate_z <= ml.sz_top)
ref_zone = float(zone_in.mean())
ref_ball = float(mlb.description.map(RESULT_OF).eq("ball").mean())
_mx, _mz = LP["plate_x"]["ens"], LP["plate_z"]["ens"]
_rx, _rz = ml.plate_x.values - _mx, ml.plate_z.values - _mz
def command_k(target):
    lo, hi = 0.5, 2.0
    for _ in range(40):
        k = (lo + hi) / 2
        z = np.mean((np.abs(_mx + k * _rx) <= 0.83) & (_mz + k * _rz >= 1.59) & (_mz + k * _rz <= 3.42))
        lo, hi = (k, hi) if z > target else (lo, k)
    return (lo + hi) / 2
command_curve = [[round(t, 3), round(command_k(t), 3)] for t in np.arange(0.28, 0.67, 0.02)]

# ---------------- 4. D-III pitchers (real game data: command and pitch counts) ----------------
d3 = pd.read_csv(D3, keep_default_na=False, dtype=str)
d3["pitch_type"] = "FF"; d3["game_pk"] = "d3g3"
for c in ["balls", "strikes", "outs_when_up", "inning", "at_bat_number", "pitch_number"]:
    d3[c] = d3[c].astype(int)
d3f = features(d3, "pitcher_name")
ARSENAL = {
    "Brady Stuart":    dict(mix={"FF": .20, "SI": .252, "ST": .548}, velo={"FF": 91, "SI": 90, "ST": 80.5},
                            src="Reported by his team's athletics site (FB tops ~93, 2-seam ~90, slider 79-82 thrown 54.8%)"),
    "Devin Parker":    dict(mix={"FF": .55, "SL": .30, "CH": .15}, velo={"FF": 87.5, "SL": 78, "CH": 80},
                            src="Assumed generic D-III RHP arsenal"),
    "Evan Scully":     dict(mix={"FF": .55, "SL": .30, "CH": .15}, velo={"FF": 88, "SL": 78.5, "CH": 80.5},
                            src="Assumed generic D-III RHP arsenal"),
    "Mahoney Daunic":  dict(mix={"FF": .58, "CU": .27, "CH": .15}, velo={"FF": 86.5, "CU": 73, "CH": 79},
                            src="Assumed generic D-III RHP arsenal"),
    "Colby Correia":   dict(mix={"FF": .60, "SL": .32, "CH": .08}, velo={"FF": 87, "SL": 77.5, "CH": 79.5},
                            src="Assumed generic D-III RHP arsenal; handedness assumed R"),
    "Kyan Bagshaw":    dict(mix={"FF": .60, "SL": .32, "CH": .08}, velo={"FF": 87, "SL": 77.5, "CH": 79.5},
                            src="Assumed generic D-III RHP arsenal; handedness assumed R"),
    "Matt Pappalardo": dict(mix={"FF": .60, "SL": .32, "CH": .08}, velo={"FF": 87, "SL": 77.5, "CH": 79.5},
                            src="Assumed generic D-III RHP arsenal; handedness assumed R"),
}
TEAM = "D-III"   # pitchers are listed together, not by school
pitchers = {}
for name, a in ARSENAL.items():
    g = d3f[d3f.pitcher_name == name]
    res = g.description.map(lambda s: RESULT_OF.get(s, "inplay"))
    ball = float((res == "ball").mean())
    fp = g[g.pitch_number == 1]; last = g.groupby("at_bat_number").tail(1); two = g[g.strikes == 2]
    target_zone = float(np.clip(ref_zone - (ball - ref_ball), 0.30, 0.65))
    cls_mix = {c: 0.0 for c in CLASSES}
    for pt, wt in a["mix"].items(): cls_mix[CLASS_OF[pt]] += wt
    pitchers[name] = dict(
        team=TEAM, arsenal=a["mix"], velo=a["velo"], arsenal_source=a["src"], class_mix=cls_mix,
        real=dict(pitches=int(len(g)), batters=int(g.at_bat_number.nunique()),
                  strike_pct=round(1 - ball, 3), ball_pct=round(ball, 3),
                  first_pitch_strike=round(float((fp.description != "ball").mean()), 3) if len(fp) else None,
                  whiffs=int((res == "whiff").sum()), called=int((res == "called").sum()),
                  fouls=int((res == "foul").sum()), in_play=int((res == "inplay").sum()),
                  k=int((last.events == "strikeout").sum()), bb=int((last.events == "walk").sum()),
                  hbp=int((last.events == "hit_by_pitch").sum()),
                  hits=int(last.events.isin(["single", "double", "triple", "home_run"]).sum()),
                  ball_pct_by_count=g.assign(r=res).groupby("count").r.apply(lambda s: (s == "ball").mean())
                  .round(3).to_dict()),
        target_zone=round(target_zone, 3), command_k=round(command_k(target_zone), 3))

# ---------------- 5. prediction grid: mix-neutral propensities averaged over experts ----------------
counts = [(b, s) for b in range(4) for s in range(3)]
prevs = [("none", "none")] + [(c, r) for c in CLASSES for r in ["ball", "called", "whiff", "foul"]]
rows = []
for (b, s), (pc, pr), outs, (r1, r2, r3), stand, tto in itertools.product(
        counts, prevs, range(3), itertools.product([0, 1], repeat=3), ["L", "R"], [1, 2, 3]):
    if ((b, s) == (0, 0)) != (pc == "none"): continue
    if pr == "ball" and b == 0: continue
    if pr in ("called", "whiff") and s == 0: continue
    rows.append(dict(balls=b, strikes=s, count=f"{b}-{s}", prev_class=pc, prev_result=pr, outs_when_up=outs,
                     r1=r1, r2=r2, r3=r3, stand=stand, tto=tto, pitch_count={1: 15, 2: 45, 3: 75}[tto],
                     score_diff=0, inning={1: 2, 2: 5, 3: 7}[tto]))
grid = pd.DataFrame(rows)
Q = {}
for n, m in final_clf.items():
    num = np.zeros((len(grid), 3)); den = np.zeros(3)
    for pit in PITCHERS:
        pi = expert_mix[pit]; ok = pi >= MIN_SHARE
        p = proba(m, grid.assign(pitcher=pit)[XC])
        num[:, ok] += p[:, ok] / pi[ok]; den[ok] += 1
    Q[n] = num / np.maximum(den, 1)
loc = {}
for c in CLASSES:
    speakers = [p for p in PITCHERS if expert_mix[p][CLASSES.index(c)] >= MIN_SHARE]
    loc[c] = [np.mean([np.mean([final_loc[(n, t)].predict(grid.assign(pclass=c, pitcher=p)[LC + NUM])
                                for n in REGS], axis=0) for p in speakers], axis=0) for t in ["plate_x", "plate_z"]]
keys = [f"{r['count']}|{r['prev_class']}|{r['prev_result']}|{r['outs_when_up']}|{r['r1']}{r['r2']}{r['r3']}|"
        f"{r['stand']}|{r['tto']}" for r in rows]
pred = {}
for i, k in enumerate(keys):
    pred[k] = [[int(round(v * 1000)) for v in Q[n][i]] for n in MODELS] + \
              [[round(float(loc[c][0][i]), 2), round(float(loc[c][1][i]), 2)] for c in CLASSES]

# ---------------- 6. the regressions written out as points, for the Regression model page (app/model.html) ----------------
# Both regressions are additive, so each input's effect is the change in score when only that input changes.
# Balls and strikes are folded into "count"; pitch count and inning follow "tto", exactly as in the prediction grid.
def tto_row(t): return dict(tto=t, pitch_count={1: 15, 2: 45, 3: 75}[t], inning={1: 2, 2: 5, 3: 7}[t])
REF = dict(balls=0, strikes=0, count="0-0", prev_class="none", prev_result="none", outs_when_up=0, r1=0, r2=0, r3=0,
           stand="R", score_diff=0, pitcher=PITCHERS[0], pclass="FB", **tto_row(1))
short = lambda p: p.split(", ")[1] + " " + p.split(", ")[0]
LEVELS = {
    "pitcher": {short(p): dict(pitcher=p) for p in PITCHERS},
    "count": {f"{b}-{s}": dict(balls=b, strikes=s, count=f"{b}-{s}") for b, s in counts},
    "prev_class": {c: dict(prev_class=c) for c in ["none"] + CLASSES},
    "prev_result": {r: dict(prev_result=r) for r in ["none", "ball", "called", "whiff", "foul"]},
    "stand": {h: dict(stand=h) for h in ["L", "R"]},
    "outs": {str(o): dict(outs_when_up=o) for o in range(3)},
    **{r: {str(v): {r: v} for v in (0, 1)} for r in ["r1", "r2", "r3"]},
    "tto": {str(t): tto_row(t) for t in (1, 2, 3)},
}
LEVELS_LOC = {"pclass": {c: dict(pclass=c) for c in CLASSES}, **LEVELS}


def points(score, levels):
    """score(frame) -> array (rows, k). Returns a start value and, per input level, points that average 0 within the input."""
    base = score(pd.DataFrame([REF]))[0]
    start, terms = base.copy(), {}
    for name, lv in levels.items():
        e = score(pd.DataFrame([{**REF, **ch} for ch in lv.values()])) - base
        start = start + e.mean(0)
        terms[name] = {k: (e[i] - e.mean(0)).round(5).tolist() for i, k in enumerate(lv)}
    return dict(start=start.round(5).tolist(), terms=terms)


logit = final_clf["Multinomial logistic"]
col = [list(logit.classes_).index(c) for c in CLASSES]
regression = dict(
    pitch=points(lambda f: logit.decision_function(f[XC])[:, col], LEVELS),
    location=points(lambda f: np.c_[[final_loc[("Linear regression", t)].predict(f[LC + NUM]) for t in ["plate_x", "plate_z"]]].T,
                    LEVELS_LOC),
    expert_mix={short(p): dict(zip(CLASSES, expert_mix[p].round(5).tolist())) for p in PITCHERS}, min_share=MIN_SHARE)

bundle = dict(version=2, tau=TAU, models=MODELS, classes=CLASSES, ref_mix={c: 1.0 for c in CLASSES},
              training_pitchers={p.split(", ")[1] + " " + p.split(", ")[0]: dict(
                  n=metrics["pitchers"][p]["n"], throws=hand[p], mix=metrics["pitchers"][p]["mix"])
                  for p in PITCHERS},
              ref_zone=round(ref_zone, 3), ref_ball=round(ref_ball, 3), resid_cov=resid_cov,
              command_curve=command_curve, metrics=metrics, pitchers=pitchers, pred=pred, regression=regression,
              game=game_tendencies(D3))   # real pitcher count tendencies (scouting_stats.py)
with open(Path(OUT) / "model_bundle.json", "w") as f:
    json.dump(bundle, f, separators=(",", ":"))
step(f"wrote {Path(OUT) / 'model_bundle.json'}")
print("\nPitch-type results (log loss, lower is better):")
print(pd.DataFrame(metrics["pitch_type"]).pivot_table(index="model", columns="eval", values="log_loss").round(3).to_string())
print(f"\nTrust level for new pitchers: {TAU}  |  prediction states: {len(pred):,}")
