"""Real count tendencies for hitters and pitchers, from the D-III pitch-by-pitch file.

train.py calls game_tendencies() and stores the result in app/model_bundle.json under "game".
To refresh just these numbers without retraining (a few seconds):

    python scouting_stats.py
    python scouting_stats.py --d3 data/another_game.csv --bundle app/model_bundle.json

Everything here is counted straight from the play-by-play: no model, no estimates. The file has no
pitch types or locations, so tendencies are about swings, takes, strikes and results by count.
"""
import argparse, json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent

# count groups, read from the hitter's side (same labels the page and predict.py use)
GROUPS = [
    ("first", "First pitch (0-0)", lambda b, s: b == 0 and s == 0),
    ("hitter", "Hitter ahead (1-0, 2-0, 3-0, 2-1, 3-1)", lambda b, s: b > s and not (b == 3 and s == 2)),
    ("even", "Even (1-1, 2-2)", lambda b, s: b == s and b > 0),
    ("pitcher", "Pitcher ahead (0-1, 0-2, 1-2)", lambda b, s: s > b),
    ("full", "Full count (3-2)", lambda b, s: b == 3 and s == 2),
]
SWING = {"swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "foul_bunt", "hit_into_play", "missed_bunt"}
WHIFF = {"swinging_strike", "swinging_strike_blocked", "missed_bunt"}
BALL = {"ball", "blocked_ball", "hit_by_pitch", "pitchout", "intent_ball"}
HITS = {"single", "double", "triple", "home_run"}


def group_of(b, s):
    for k, _, f in GROUPS:
        if f(b, s):
            return k
    return "pitcher"


def _rate(num, den):
    return None if den == 0 else round(num / den, 3)


def _pitch_flags(d):
    d = d.copy()
    d["balls"] = d["balls"].astype(int)
    d["strikes"] = d["strikes"].astype(int)
    d["swing"] = d.description.isin(SWING)
    d["whiff"] = d.description.isin(WHIFF)
    d["ball"] = d.description.isin(BALL)
    d["called"] = d.description.eq("called_strike")
    d["inplay"] = d.description.eq("hit_into_play")
    d["foul"] = d.description.str.startswith("foul")
    d["grp"] = [group_of(b, s) for b, s in zip(d.balls, d.strikes)]
    d["two"] = d.strikes.eq(2)
    return d


def _by_group(g):
    out = {}
    for k, _, _ in GROUPS:
        x = g[g.grp == k]
        sw = int(x.swing.sum())
        out[k] = dict(n=int(len(x)), swing=_rate(sw, len(x)), whiff=_rate(int(x.whiff.sum()), sw),
                      strike=_rate(int((~x.ball).sum()), len(x)), inplay=_rate(int(x.inplay.sum()), len(x)),
                      called=_rate(int(x.called.sum()), len(x)))
    x = g[g.two]
    sw = int(x.swing.sum())
    out["two"] = dict(n=int(len(x)), swing=_rate(sw, len(x)), whiff=_rate(int(x.whiff.sum()), sw),
                      strike=_rate(int((~x.ball).sum()), len(x)), inplay=_rate(int(x.inplay.sum()), len(x)),
                      called=_rate(int(x.called.sum()), len(x)))
    return out


def _pa_results(g):
    last = g.sort_values(["at_bat_number", "pitch_number"]).groupby("at_bat_number").tail(1)
    ev = last.events
    return dict(pa=int(len(last)), k=int(ev.eq("strikeout").sum()), bb=int(ev.eq("walk").sum()),
                hbp=int(ev.eq("hit_by_pitch").sum()), hits=int(ev.isin(HITS).sum()),
                xbh=int(ev.isin({"double", "triple", "home_run"}).sum()), hr=int(ev.eq("home_run").sum()),
                lines=[s for s in last.des.tolist() if s])


def game_tendencies(path):
    d = pd.read_csv(path, keep_default_na=False, dtype=str)
    d["pitch_number"] = d.pitch_number.astype(int)
    d["at_bat_number"] = d.at_bat_number.astype(int)
    home, away = d.home_team.iloc[0], d.away_team.iloc[0]
    d["bat_team"] = d.inning_topbot.map({"Top": away, "Bot": home})
    d = _pitch_flags(d)

    hitters = {}
    for (team, name), g in d.groupby(["bat_team", "batter_name"]):
        sides = sorted(set(g.stand) - {""})
        sw = int(g.swing.sum())
        fp = g[g.pitch_number == 1]
        hitters[name] = dict(
            team=team, first_ab=int(g.at_bat_number.min()), bats=sides[0] if len(sides) == 1 else ("S" if len(sides) > 1 else None),
            pitches=int(len(g)), swing=_rate(sw, len(g)), whiff=_rate(int(g.whiff.sum()), sw),
            first_swing=_rate(int(fp.swing.sum()), len(fp)), first_n=int(len(fp)),
            called_k_share=_rate(int(g.called.sum()), len(g)),
            pitches_per_pa=round(len(g) / max(g.at_bat_number.nunique(), 1), 2),
            groups=_by_group(g), **_pa_results(g))

    pitchers = {}
    for name, g in d.groupby("pitcher_name"):
        pas = g.groupby("at_bat_number")
        reached_two = int(pas.strikes.max().eq(2).sum())
        reached_three = int(pas.balls.max().eq(3).sum())
        res = _pa_results(g)
        n = len(g)
        pitchers[name] = dict(
            pitches=int(n), groups=_by_group(g),
            ahead_share=_rate(int((g.strikes > g.balls).sum()), n),
            behind_share=_rate(int((g.balls > g.strikes).sum()), n),
            putaway=_rate(res["k"], reached_two), reached_two=reached_two,
            three_ball_pa=_rate(reached_three, res["pa"]), reached_three=reached_three,
            pitches_per_pa=round(n / max(res["pa"], 1), 2),
            swing_against=_rate(int(g.swing.sum()), n), whiff_against=_rate(int(g.whiff.sum()), int(g.swing.sum())))

    # every pitch, in order, per pitcher: lets the video charting page line clips up with the play-by-play
    pitch_log = {}
    for name, g in d.sort_values(["at_bat_number", "pitch_number"]).groupby("pitcher_name", sort=False):
        pitch_log[name] = [dict(ab=int(r.at_bat_number), pn=int(r.pitch_number), balls=int(r.balls), strikes=int(r.strikes),
                                desc=r.description, batter=r.batter_name, inning=int(r.inning), event=r.events or None)
                           for r in g.itertuples()]

    teams = {}
    for team, g in d.groupby("bat_team"):
        teams[team] = dict(pitches=int(len(g)), groups=_by_group(g), swing=_rate(int(g.swing.sum()), len(g)),
                           whiff=_rate(int(g.whiff.sum()), int(g.swing.sum())),
                           first_swing=_rate(int(g[g.pitch_number == 1].swing.sum()), int((g.pitch_number == 1).sum())))
    return dict(source=Path(path).name, date=d.game_date.iloc[0], home=home, away=away,
                group_labels={k: lab for k, lab, _ in GROUPS} | {"two": "Two strikes (any)"},
                hitters=hitters, pitchers=pitchers, teams=teams, pitch_log=pitch_log)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Add real hitter/pitcher count tendencies to the model bundle.")
    ap.add_argument("--d3", default=str(ROOT / "data" / "d3_title_game_pitch_by_pitch.csv"))
    ap.add_argument("--bundle", default=str(ROOT / "app" / "model_bundle.json"))
    a = ap.parse_args()
    with open(a.bundle) as f:
        bundle = json.load(f)
    bundle["game"] = game_tendencies(a.d3)
    with open(a.bundle, "w") as f:
        json.dump(bundle, f, separators=(",", ":"))
    G = bundle["game"]
    print(f"Added count tendencies for {len(G['hitters'])} hitters and {len(G['pitchers'])} pitchers to {a.bundle}")
