"""Tree models on their own: random forest and gradient boosting for the next pitch class and its location.

A self-contained, readable version of the tree-based part of train.py. It does not write app/model_bundle.json;
it trains, tests and explains the tree models so you can study or change them.

    python tree_models.py                       # both pitchers, 5-fold test by game
    python tree_models.py --pitcher Scherzer    # one pitcher only
    python tree_models.py --show-tree           # also print a small, readable decision tree
    python tree_models.py --fast                # fewer trees, quicker run

What it prints:
  1. Pitch-class results (log loss, accuracy) for random forest, gradient boosting and the pitcher's-mix baseline
  2. Location results (RMSE in feet) for the two tree regressors and the mean-by-class baseline
  3. Which inputs the random forest relies on
  4. A worked prediction for one situation
  5. (--show-tree) A depth-3 decision tree as if/else rules

Unlike train.py, numeric inputs here are only standardized, never one-hot encoded as well (see docs/How_the_Model_Works.pdf, section 8).
"""
import argparse, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, mean_squared_error

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
CLASSES = ["FB", "BRK", "OFF"]
CLASS_OF = {"FF": "FB", "SI": "FB", "FC": "FB", "SL": "BRK", "ST": "BRK", "CU": "BRK", "KC": "BRK", "SV": "BRK", "CS": "BRK",
            "CH": "OFF", "FS": "OFF"}
RESULT_OF = {"ball": "ball", "blocked_ball": "ball", "hit_by_pitch": "ball", "called_strike": "called",
             "swinging_strike": "whiff", "swinging_strike_blocked": "whiff", "missed_bunt": "whiff",
             "foul": "foul", "foul_tip": "foul", "foul_bunt": "foul", "bunt_foul_tip": "foul"}
CAT = ["count", "prev_class", "prev_result", "stand", "pitcher"]          # one-hot encoded
NUM = ["balls", "strikes", "outs_when_up", "r1", "r2", "r3", "tto", "pitch_count", "score_diff", "inning"]   # standardized


# ---------------------------------------------------------------- data
def load(paths):
    """Statcast CSVs -> one row per pitch with the model inputs. Left-handers are mirrored into a right-hander's frame."""
    frames = []
    for path in paths:
        d = pd.read_csv(path, low_memory=False)
        d = d[d.pitch_type.isin(CLASS_OF) & d.stand.isin(["L", "R"]) &
              ~d.description.isin(["intent_ball", "automatic_ball", "automatic_strike", "pitchout"])].copy()
        lefty = d.p_throws.eq("L")
        d.loc[lefty, "plate_x"] = -d.loc[lefty, "plate_x"]
        d.loc[lefty, "stand"] = d.loc[lefty, "stand"].map({"L": "R", "R": "L"})
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["game"] = d.game_pk.astype(str)
    d = d.sort_values(["game", "at_bat_number", "pitch_number"]).reset_index(drop=True)
    d["pclass"] = d.pitch_type.map(CLASS_OF)
    d["pitcher"] = d.player_name
    ab = d.groupby(["game", "at_bat_number"])
    d["prev_class"] = ab.pclass.shift(1).fillna("none")
    d["prev_result"] = ab.description.shift(1).map(RESULT_OF).fillna("none")
    d.loc[d.pitch_number == 1, ["prev_class", "prev_result"]] = "none"
    for base, col in [("on_1b", "r1"), ("on_2b", "r2"), ("on_3b", "r3")]:
        d[col] = d[base].notna().astype(int)
    d["balls"] = d.balls.clip(0, 3).astype(int)
    d["strikes"] = d.strikes.clip(0, 2).astype(int)
    d["count"] = d.balls.astype(str) + "-" + d.strikes.astype(str)
    d["tto"] = pd.to_numeric(d.n_thruorder_pitcher, errors="coerce").fillna(1).clip(1, 3)
    d["pitch_count"] = d.groupby(["game", "pitcher"]).cumcount()
    d["score_diff"] = (d.fld_score - d.bat_score).clip(-5, 5)
    d["inning"] = d.inning.clip(1, 9)
    return d


def encoder(extra_cat=()):
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT + list(extra_cat)),
                              ("num", StandardScaler(), NUM)])


# ---------------------------------------------------------------- models
def classifiers(n_trees):
    return {
        "Random forest": make_pipeline(encoder(), RandomForestClassifier(
            n_estimators=n_trees, min_samples_leaf=60, n_jobs=-1, random_state=1)),
        "Gradient boosting": make_pipeline(encoder(), HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=60, random_state=1)),
    }


def regressors(n_trees):
    return {
        "Random forest": make_pipeline(encoder(["pclass"]), RandomForestRegressor(
            n_estimators=n_trees, min_samples_leaf=40, n_jobs=-1, random_state=1)),
        "Gradient boosting": make_pipeline(encoder(["pclass"]), HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.05, max_leaf_nodes=24, random_state=1)),
    }


def log_loss(y, p):
    """Average of -ln(probability given to the class actually thrown). Columns of p are in CLASSES order."""
    idx = pd.Series(range(len(CLASSES)), index=CLASSES).reindex(np.asarray(y)).values
    p = np.clip(p, 1e-6, 1); p = p / p.sum(1, keepdims=True)
    return float(-np.mean(np.log(p[np.arange(len(p)), idx])))


def proba(model, X):
    """Class probabilities in FB / BRK / OFF order (a class the model never saw gets 0)."""
    return pd.DataFrame(model.predict_proba(X), columns=model[-1].classes_).reindex(columns=CLASSES).fillna(0).values


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mlb", nargs="+", default=sorted(str(p) for p in (ROOT / "data").glob("*statcast*.csv")))
    ap.add_argument("--pitcher", help="use only this pitcher (part of the name is enough)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fast", action="store_true", help="60 trees instead of 200")
    ap.add_argument("--show-tree", action="store_true", help="print a depth-3 decision tree as rules")
    a = ap.parse_args()
    t0 = time.time()
    n_trees = 60 if a.fast else 200

    d = load(a.mlb)
    if a.pitcher:
        d = d[d.pitcher.str.contains(a.pitcher, case=False)].reset_index(drop=True)
        if d.empty: raise SystemExit(f"No pitcher matching {a.pitcher!r}")
    X, y = d[CAT + NUM], d.pclass
    print(f"{len(d):,} pitches · {d.game.nunique():,} games · " + ", ".join(f"{k} {v:,}" for k, v in d.pitcher.value_counts().items()))

    # 1. pitch class: cross-validation that holds out whole games
    folds = list(GroupKFold(n_splits=a.folds).split(d, groups=d.game))
    P = {n: np.zeros((len(d), 3)) for n in ["Pitcher's mix (baseline)", "Random forest", "Gradient boosting"]}
    for tr, te in folds:
        a_, b_ = d.iloc[tr], d.iloc[te]
        mix = a_.groupby("pitcher").pclass.value_counts(normalize=True).unstack().reindex(columns=CLASSES).fillna(0)
        P["Pitcher's mix (baseline)"][te] = mix.reindex(b_.pitcher).values
        for name, m in classifiers(n_trees).items():
            m.fit(a_[CAT + NUM], a_.pclass)
            P[name][te] = proba(m, b_[CAT + NUM])
    P["Ensemble of the two trees"] = (P["Random forest"] + P["Gradient boosting"]) / 2
    print(f"\n1. NEXT PITCH CLASS ({a.folds}-fold, whole games held out)            log loss   accuracy")
    for name, p in P.items():
        print(f"   {name:<58}{log_loss(y, p):>8.3f}   {accuracy_score(y, np.array(CLASSES)[p.argmax(1)]):>8.1%}")
    print("   (log loss: lower is better; the baseline predicts each pitcher's overall mix every time)")

    # 2. location: where the pitch crosses the plate, given its class
    dl = d.dropna(subset=["plate_x", "plate_z"]).reset_index(drop=True)
    lfolds = list(GroupKFold(n_splits=a.folds).split(dl, groups=dl.game))
    print(f"\n2. LOCATION ({a.folds}-fold), RMSE in feet, catcher's view          side (x)   height (z)")
    rows = {}
    for target in ["plate_x", "plate_z"]:
        pred = {n: np.zeros(len(dl)) for n in ["Mean by pitcher and class (baseline)", "Random forest", "Gradient boosting"]}
        for tr, te in lfolds:
            a_, b_ = dl.iloc[tr], dl.iloc[te]
            means = a_.groupby(["pitcher", "pclass"])[target].mean()
            pred["Mean by pitcher and class (baseline)"][te] = [means.get(k, a_[target].mean()) for k in zip(b_.pitcher, b_.pclass)]
            for name, m in regressors(n_trees).items():
                m.fit(a_[CAT + NUM + ["pclass"]], a_[target])
                pred[name][te] = m.predict(b_[CAT + NUM + ["pclass"]])
        for name, p in pred.items():
            rows.setdefault(name, []).append(mean_squared_error(dl[target], p) ** 0.5)
    for name, (rx, rz) in rows.items():
        print(f"   {name:<58}{rx:>8.3f}   {rz:>9.3f}")

    # 3. what the forest relies on (fit on everything)
    rf = classifiers(n_trees)["Random forest"].fit(X, y)
    names = rf[0].get_feature_names_out()
    imp = pd.Series(rf[-1].feature_importances_, index=names)
    group = lambda f: next((c for c in CAT + NUM if f.split("__", 1)[1] == c or f.split("__", 1)[1].startswith(c + "_")), f)
    imp = imp.groupby([group(f) for f in names]).sum().sort_values(ascending=False)
    print("\n3. WHAT THE RANDOM FOREST RELIES ON (share of importance)")
    for f, v in imp.head(10).items():
        print(f"   {f:<14}{v:>6.1%}  " + "█" * int(round(v * 60)))

    # 4. one worked prediction
    gb = classifiers(n_trees)["Gradient boosting"].fit(X, y)
    ex = pd.DataFrame([dict(count="1-2", balls=1, strikes=2, outs_when_up=1, r1=0, r2=0, r3=0, stand="R", prev_class="BRK",
                            prev_result="whiff", tto=2, pitch_count=45, score_diff=0, inning=5, pitcher=d.pitcher.iloc[0])])
    print(f"\n4. EXAMPLE: {d.pitcher.iloc[0]}, 1-2 count, 1 out, bases empty, same-side batter, after a breaking-ball whiff")
    for name, m in [("Random forest", rf), ("Gradient boosting", gb)]:
        p = proba(m, ex[CAT + NUM])[0]
        print(f"   {name:<20}" + "   ".join(f"{c} {v:5.1%}" for c, v in zip(CLASSES, p)))

    # 5. a single small tree, readable as rules
    if a.show_tree:
        # trees don't need scaling, so this one sees raw numbers and its thresholds read naturally (e.g. strikes <= 1.5)
        raw = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT), ("num", "passthrough", NUM)])
        small = make_pipeline(raw, DecisionTreeClassifier(max_depth=3, min_samples_leaf=500, random_state=1)).fit(X, y)
        feat = [f.split("__", 1)[1] for f in small[0].get_feature_names_out()]
        order = list(small[-1].classes_)
        print("\n5. ONE SMALL DECISION TREE (depth 3), as rules.")
        print("   '<= 0.50' on a one-hot input means 'is not', '> 0.50' means 'is'. stand is in a right-hander's frame")
        print(f"   (stand_L = opposite-side hitter). Each leaf shows its pitch counts in {' / '.join(order)} order and its most likely class.")
        print("   " + export_text(small[-1], feature_names=feat, class_names=order, show_weights=True, decimals=1).replace("\n", "\n   "))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
