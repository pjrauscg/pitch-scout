"""Next-pitch predictor and scouting report, from the command line.

Uses the trained models in app/model_bundle.json (run train.py to rebuild it).

Interactive (asks you for everything):
    python predict.py

One situation, straight from the command line:
    python predict.py --pitcher "Brady Stuart" --count 1-2 --batter R --outs 1 --prev BRK:whiff

Full scouting report and a heatmap image:
    python predict.py --pitcher "Devin Parker" --report --plot

Your own pitcher without saving him (pitch:usage%:mph, comma separated):
    python predict.py --name "Jake Miller" --throws L --strike 62 --arsenal FF:55:86,SL:30:76,CH:15:78

Pitchers you add to my_pitchers.json show up in --list and can be used with --pitcher.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
CLS = ["FB", "BRK", "OFF"]
CLS_NAME = {"FB": "Fastball", "BRK": "Breaking ball", "OFF": "Changeup"}
PT_NAME = {"FF": "4-seam fastball", "SI": "Sinker / 2-seam", "FC": "Cutter", "ST": "Sweeper", "SL": "Slider",
           "CU": "Curveball", "KC": "Knuckle curve", "SV": "Slurve", "CH": "Changeup", "FS": "Splitter"}
PT_CLASS = {"FF": "FB", "SI": "FB", "FC": "FB", "ST": "BRK", "SL": "BRK", "CU": "BRK", "KC": "BRK", "SV": "BRK",
            "CH": "OFF", "FS": "OFF"}
MODEL_SHORT = {"Multinomial logistic": "Logistic regression", "Random forest": "Random forest",
               "Gradient boosting": "Gradient boosting"}
SZ_TOP, SZ_BOT, SZ_HALF = 3.42, 1.59, 0.83
COUNTS = ["0-0", "1-0", "0-1", "2-0", "1-1", "0-2", "3-0", "2-1", "1-2", "3-1", "2-2", "3-2"]
RESULTS = ["ball", "called", "whiff", "foul"]


# ---------------------------------------------------------------- data
def load_bundle(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        sys.exit(f"Can't find {path}. Run `python train.py` first to build the models.")


def build_custom(d, bundle, default_strike):
    """d = {name, team, throws, strike_pct, pitches: [{type, usage, velo}]}"""
    pitches = [p for p in d.get("pitches", []) if p.get("type") in PT_CLASS and float(p.get("usage", 0)) > 0]
    if not d.get("name") or not pitches:
        raise ValueError(f"pitcher {d.get('name')!r} needs a name and at least one valid pitch")
    tot = sum(float(p["usage"]) for p in pitches)
    arsenal, velo = {}, {}
    for p in pitches:
        arsenal[p["type"]] = arsenal.get(p["type"], 0) + float(p["usage"]) / tot
        velo[p["type"]] = float(p["velo"])
    class_mix = {c: 0.0 for c in CLS}
    for t, w in arsenal.items():
        class_mix[PT_CLASS[t]] += w
    sp = d.get("strike_pct")
    strike = float(sp) / 100 if sp not in (None, "") else default_strike
    k, target = k_from_ball(bundle, 1 - strike)
    return dict(name=d["name"], team=d.get("team") or "Your pitchers", throws="L" if d.get("throws") == "L" else "R",
                arsenal=arsenal, velo=velo, class_mix=class_mix, arsenal_source="Entered by you", real=None,
                custom=True, strike_used=strike, strike_entered=sp not in (None, ""), command_k=k, target_zone=target)


def k_from_ball(bundle, ball):
    target = min(0.65, max(0.30, bundle["ref_zone"] - (ball - bundle["ref_ball"])))
    curve = sorted(bundle["command_curve"])
    xs, ks = [c[0] for c in curve], [c[1] for c in curve]
    return float(np.clip(np.interp(target, xs, ks), 0.6, 1.6)), target


def load_pitchers(bundle, custom_file):
    P = {}
    for n, p in bundle["pitchers"].items():
        P[n] = dict(p, name=n, throws="R", custom=False)
    reals = [p for p in bundle["pitchers"].values()]
    default_strike = sum(p["real"]["strike_pct"] * p["real"]["pitches"] for p in reals) / \
        sum(p["real"]["pitches"] for p in reals)
    if custom_file and Path(custom_file).exists():
        with open(custom_file) as f:
            for d in json.load(f).get("pitchers", []):
                try:
                    P[d["name"]] = build_custom(d, bundle, default_strike)
                except (ValueError, KeyError) as e:
                    print(f"Skipping a pitcher in {custom_file}: {e}")
    return P, default_strike


# ---------------------------------------------------------------- model
def state_key(st):
    return f"{st['count']}|{st['prevc']}|{st['prevr']}|{st['outs']}|{st['runners']}|{st['batter']}|{st['tto']}"


def mix_shift(Q, pitcher, ref, tau):
    """p ∝ mix · (situational propensity)^tau ; tau = trust in MLB situational patterns."""
    mix = np.array([pitcher["class_mix"][c] for c in CLS])
    r = np.array([ref[c] for c in CLS])
    q = np.where(mix > 0, mix * np.power(np.maximum(Q, 1e-6) / r, tau), 0.0)
    return q / q.sum(axis=-1, keepdims=True)


def predict(bundle, pitcher, st, tau):
    lefty = pitcher["throws"] == "L"
    look = dict(st, batter={"R": "L", "L": "R"}[st["batter"]]) if lefty else st   # mirror lefties
    raw = bundle["pred"].get(state_key(look))
    if raw is None:
        raise KeyError(f"no prediction for situation {state_key(look)}")
    ref = bundle.get("ref_mix") or bundle.get("scherzer_mix")
    models = {m: mix_shift(np.array(raw[i]) / 1000, pitcher, ref, tau) for i, m in enumerate(bundle["models"])}
    ens = np.mean(list(models.values()), axis=0)
    loc = {c: ((-1 if lefty else 1) * raw[3 + j][0], raw[3 + j][1]) for j, c in enumerate(CLS)}
    return models, ens, loc


def density_grid(bundle, pitcher, ens, loc, nx=161, nz=169):
    xs, zs = np.linspace(-2.0, 2.0, nx), np.linspace(0.4, 4.6, nz)
    X, Z = np.meshgrid(xs, zs)
    D = np.zeros_like(X)
    k, sgn = pitcher["command_k"], (-1 if pitcher["throws"] == "L" else 1)
    for j, c in enumerate(CLS):
        if ens[j] < 0.001:
            continue
        (a, b), (_, d) = bundle["resid_cov"][c]
        sa, sb, sd = a * k * k, sgn * b * k * k, d * k * k
        det = sa * sd - sb * sb
        dx, dz = X - loc[c][0], Z - loc[c][1]
        D += ens[j] / (2 * np.pi * np.sqrt(det)) * np.exp(-0.5 * (sd * dx * dx - 2 * sb * dx * dz + sa * dz * dz) / det)
    return xs, zs, D


def zone_prob(xs, zs, D):
    dx, dz = xs[1] - xs[0], zs[1] - zs[0]
    inside = (np.abs(xs)[None, :] <= SZ_HALF) & (zs[:, None] >= SZ_BOT) & (zs[:, None] <= SZ_TOP)
    return float((D * inside).sum() * dx * dz)


def tendencies(bundle, pitcher, tau):
    """Average predicted mix by count and batter side over all other situation inputs."""
    keys = list(bundle["pred"])
    raw = np.array([[bundle["pred"][k][i] for i in range(len(bundle["models"]))] for k in keys]) / 1000
    ref = bundle.get("ref_mix") or bundle.get("scherzer_mix")
    p = mix_shift(raw, pitcher, ref, tau).mean(axis=1)               # (states, 3)
    counts = np.array([k.split("|")[0] for k in keys])
    sides = np.array([k.split("|")[5] for k in keys])
    if pitcher["throws"] == "L":
        sides = np.where(sides == "R", "L", "R")
    return {(c, s): p[(counts == c) & (sides == s)].mean(axis=0) for c in COUNTS for s in "RL"}


# ---------------------------------------------------------------- output
def bar(v, width=20):
    n = int(round(v * width))
    return "█" * n + "·" * (width - n)


def pct(v):
    return f"{v * 100:.0f}%"


def show_prediction(bundle, pitcher, st, tau):
    models, ens, loc = predict(bundle, pitcher, st, tau)
    best = int(np.argmax(ens)); cls = CLS[best]
    types = sorted([(t, w) for t, w in pitcher["arsenal"].items() if PT_CLASS[t] == cls], key=lambda x: -x[1])
    xs, zs, D = density_grid(bundle, pitcher, ens, loc)
    side = "1B side" if loc[cls][0] > 0 else "3B side"
    prev = "first pitch" if st["prevc"] == "none" else \
        f"after a {CLS_NAME[st['prevc']].lower()} ({st['prevr']})"
    runners = ", ".join(b for b, on in zip(["1st", "2nd", "3rd"], st["runners"]) if on == "1") or "bases empty"
    print()
    print(f"  {pitcher['name']} ({pitcher['throws']}HP, {pitcher['team']})")
    print(f"  {st['count']} count, {st['outs']} out, {runners}, vs {'RHB' if st['batter'] == 'R' else 'LHB'}, "
          f"{prev}, time through order {st['tto']}  |  trust {tau:.2f}")
    print("  " + "─" * 70)
    print(f"  NEXT PITCH: {CLS_NAME[cls].upper()}  {pct(ens[best])}")
    if types:
        t = types[0][0]
        print(f"  Most likely {PT_NAME[t]}, about {pitcher['velo'].get(t, '?')} mph")
    print(f"  Aim point: {abs(loc[cls][0]):.1f} ft toward {side}, {loc[cls][1]:.1f} ft high   "
          f"| In-zone chance: {pct(zone_prob(xs, zs, D))}")
    print()
    print(f"  {'Model':<22}" + "".join(f"{CLS_NAME[c]:<18}" for c in CLS))
    for m, p in list(models.items()) + [("Ensemble (average)", ens)]:
        print(f"  {MODEL_SHORT.get(m, m):<22}" + "".join(f"{pct(v):>4} {bar(v, 12)} " for v in p))
    print()
    return models, ens, loc, (xs, zs, D)


def show_report(bundle, pitcher, tau):
    T = tendencies(bundle, pitcher, tau)
    R = pitcher.get("real")
    print("  " + "═" * 70)
    print(f"  SCOUTING REPORT: {pitcher['name']}, {pitcher['team']}   [{pitcher['arsenal_source']}]")
    print("  " + "═" * 70)
    print("  Arsenal: " + " · ".join(f"{PT_NAME[t]} {pct(w)} ({pitcher['velo'][t]} mph)" for t, w in pitcher["arsenal"].items()))
    if R:
        print(f"  Real game data: {R['pitches']} pitches, {R['batters']} batters, {pct(R['strike_pct'])} strikes, "
              f"first-pitch strikes {pct(R['first_pitch_strike']) if R['first_pitch_strike'] is not None else '–'}, "
              f"{R['whiffs']} whiffs, K {R['k']}, BB+HBP {R['bb'] + R['hbp']}, H {R['hits']}")
    else:
        print(f"  Strike rate used: {pct(pitcher['strike_used'])} ({'entered' if pitcher['strike_entered'] else 'D-III default'})")
    print()
    for s, hand in [("R", "righties"), ("L", "lefties")]:
        v0 = T[("0-0", s)]; j0 = int(np.argmax(v0))
        two = np.mean([T[(c, s)] for c in ["0-2", "1-2", "2-2"]], axis=0); jt = int(np.argmax(two))
        print(f"  • Vs {hand}: opens with a {CLS_NAME[CLS[j0]].lower()} {pct(v0[j0])} of the time; "
              f"with two strikes, expect the {CLS_NAME[CLS[jt]].lower()} ({pct(two[jt])}).")
    fb = lambda cs: np.mean([(T[(c, 'R')][0] + T[(c, 'L')][0]) / 2 for c in cs])
    print(f"  • Fastball share {pct(fb(['2-0', '3-0', '3-1']))} when behind vs {pct(fb(['0-1', '0-2', '1-2']))} when ahead.")
    v = pitcher["velo"]
    fbv = max([v[t] for t in v if PT_CLASS[t] == "FB"], default=None)
    slow = min(v.items(), key=lambda x: x[1])
    if fbv and slow[1] < fbv:
        print(f"  • Speed gap: {fbv} mph fastball vs {slow[1]} mph {PT_NAME[slow[0]].lower()} ({fbv - slow[1]:.1f} mph).")
    ball = R["ball_pct"] if R else 1 - pitcher["strike_used"]
    print(f"  • Command: {pct(ball)} balls vs {pct(bundle['ref_ball'])} for the MLB training pitchers "
          f"→ location spread ×{pitcher['command_k']:.2f}.")
    if pitcher["throws"] == "L":
        print("  • Left-hander: tendencies mirrored from right-handed training data.")
    print(f"  • Trust in MLB situational patterns = {tau:.2f} (0 = pitch mix only).")
    print()
    print(f"  {'Count':<6} {'vs RHB  (FB / BRK / OFF)':<34} {'vs LHB  (FB / BRK / OFF)':<34} {'Real ball %':>11}")
    for c in COUNTS:
        cells = []
        for s in "RL":
            p = T[(c, s)]
            cells.append(f"{pct(p[0]):>4} / {pct(p[1]):>4} / {pct(p[2]):>4}  {bar(p[0], 6)}")
        bp = R["ball_pct_by_count"].get(c) if R else None
        print(f"  {c:<6} {cells[0]:<34} {cells[1]:<34} {('–' if bp is None else pct(bp)):>11}")
    print("  (bar = fastball share)")
    print()


# ---------------------------------------------------------------- real count tendencies (scouting_stats.py)
GROUP_ORDER = ["first", "hitter", "even", "pitcher", "full", "two"]


def fmt(r):
    return "–" if r is None else pct(r)


def show_game_counts(bundle, pitcher):
    """The pitcher's real count tendencies from game data (not available for pitchers you add)."""
    G = bundle.get("game")
    PC = G["pitchers"].get(pitcher["name"]) if G and not pitcher.get("custom") else None
    if not PC:
        if not pitcher.get("custom"):
            print("  (No real count data in this bundle. Run `python scouting_stats.py` to add it.)\n")
        return
    labels = G["group_labels"]
    print(f"  PITCHER COUNT TENDENCIES (real game data, {PC['pitches']} pitches)")
    print(f"  Pitches thrown ahead in the count {fmt(PC['ahead_share'])} · behind {fmt(PC['behind_share'])} · "
          f"two-strike putaway {fmt(PC['putaway'])} ({round((PC['putaway'] or 0) * PC['reached_two'])} K of "
          f"{PC['reached_two']}) · PAs reaching 3 balls {fmt(PC['three_ball_pa'])} · {PC['pitches_per_pa']} pitches/PA")
    print(f"  {'Situation':<42}{'Pitches':>8}{'Strike %':>10}{'Called K':>10}{'Whiff %':>9}{'In play':>9}")
    for k in GROUP_ORDER:
        g = PC["groups"][k]
        print(f"  {labels[k]:<42}{g['n']:>8}{fmt(g['strike']):>10}{fmt(g['called']):>10}{fmt(g['whiff']):>9}{fmt(g['inplay']):>9}")
    print("  (Whiff % is per swing. Strike % counts everything that wasn't a ball.)\n")


def save_plot(pitcher, st, ens, loc, grid, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except ImportError:
        print("  matplotlib isn't installed, so no plot. Run: pip install matplotlib"); return
    xs, zs, D = grid
    fig, ax = plt.subplots(figsize=(4.6, 5.4), dpi=150)
    ax.imshow(D, origin="lower", extent=[xs[0], xs[-1], zs[0], zs[-1]], cmap="Blues", aspect="equal")
    ax.add_patch(Rectangle((-SZ_HALF, SZ_BOT), 2 * SZ_HALF, SZ_TOP - SZ_BOT, fill=False, lw=2, ec="#15191c"))
    for i in (1, 2):
        ax.plot([-SZ_HALF + i * 2 * SZ_HALF / 3] * 2, [SZ_BOT, SZ_TOP], color="#7c858a", lw=.8)
        ax.plot([-SZ_HALF, SZ_HALF], [SZ_BOT + i * (SZ_TOP - SZ_BOT) / 3] * 2, color="#7c858a", lw=.8)
    colors = {"FB": "#2a78d6", "BRK": "#eb6834", "OFF": "#1baf7a"}
    for j, c in enumerate(CLS):
        if ens[j] >= 0.001:
            ax.scatter(*loc[c], s=70, color=colors[c], edgecolor="white", lw=1.5, zorder=3,
                       label=f"{CLS_NAME[c]} aim ({pct(ens[j])})")
    ax.text(-1.95 if st["batter"] == "R" else 1.95, 4.45, ("RHB" if st["batter"] == "R" else "LHB") + " side",
            ha="left" if st["batter"] == "R" else "right", va="top", fontsize=8, color="#4c5459")
    ax.set_xlabel("Feet from center of plate (catcher's view)"); ax.set_ylabel("Height (ft)")
    ax.set_title(f"{pitcher['name']} · {st['count']} vs {'RHB' if st['batter'] == 'R' else 'LHB'}", fontsize=10)
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False)
    fig.tight_layout()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() else "_" for ch in pitcher["name"])
    path = Path(out_dir) / f"{safe}_{st['count']}_{st['batter']}HB.png"
    fig.savefig(path); plt.close(fig)
    print(f"  Heatmap saved: {path}")


# ---------------------------------------------------------------- input
def valid_state(st):
    b, s = map(int, st["count"].split("-"))
    if (b, s) == (0, 0):
        st["prevc"], st["prevr"] = "none", "none"
        return st
    if st["prevc"] == "none":
        raise ValueError("after the first pitch, give the previous pitch (e.g. --prev FB:ball)")
    if st["prevr"] == "ball" and b == 0:
        raise ValueError("previous pitch can't be a ball with 0 balls in the count")
    if st["prevr"] in ("called", "whiff") and s == 0:
        raise ValueError("previous pitch can't be a strike with 0 strikes in the count")
    return st


def ask(prompt, options=None, default=None, cast=str):
    while True:
        hint = f" [{default}]" if default is not None else ""
        raw = input(f"  {prompt}{hint}: ").strip()
        if not raw and default is not None:
            raw = str(default)
        try:
            v = cast(raw)
        except ValueError:
            print("    Try again."); continue
        if options and v not in options:
            print(f"    Choose one of: {', '.join(map(str, options))}"); continue
        return v


def interactive(bundle, P, tau, plot, out_dir):
    names = list(P)
    print("\n  Pitchers:")
    for i, n in enumerate(names, 1):
        p = P[n]
        tag = f"{p['real']['pitches']} real pitches" if p.get("real") else "your pitcher"
        print(f"   {i:>2}. {n} ({p['team']}, {tag})")
    while True:
        i = ask("Pick a pitcher number", list(range(1, len(names) + 1)), 1, int)
        pitcher = P[names[i - 1]]
        while True:
            st = {"batter": ask("Batter side R/L", ["R", "L"], "R", str.upper)}
            st["count"] = ask("Count balls-strikes", COUNTS, "0-0")
            st["outs"] = ask("Outs", [0, 1, 2], 0, int)
            st["runners"] = ask("Runners as 1st/2nd/3rd flags, e.g. 100 = runner on 1st", None, "000")
            if len(st["runners"]) != 3 or set(st["runners"]) - {"0", "1"}:
                print("    Use three digits of 0/1, like 010."); continue
            if st["count"] != "0-0":
                st["prevc"] = ask("Previous pitch FB/BRK/OFF", CLS, "FB", str.upper)
                st["prevr"] = ask("Previous result ball/called/whiff/foul", RESULTS, "ball", str.lower)
            else:
                st["prevc"] = st["prevr"] = "none"
            st["tto"] = ask("Time through the order 1/2/3", [1, 2, 3], 1, int)
            try:
                valid_state(st); break
            except ValueError as e:
                print(f"    {e}")
        _, ens, loc, grid = show_prediction(bundle, pitcher, st, tau)
        if plot:
            save_plot(pitcher, st, ens, loc, grid, out_dir)
        if ask("Show his full scouting report? y/n", ["y", "n"], "n", str.lower) == "y":
            show_report(bundle, pitcher, tau)
        if ask("Another prediction? y/n", ["y", "n"], "y", str.lower) == "n":
            break


def parse_arsenal(text):
    pitches = []
    for part in text.split(","):
        bits = part.strip().split(":")
        if len(bits) != 3 or bits[0].upper() not in PT_CLASS:
            raise SystemExit(f"Bad --arsenal entry {part!r}. Use TYPE:USAGE:MPH, types: {', '.join(PT_CLASS)}")
        pitches.append({"type": bits[0].upper(), "usage": float(bits[1]), "velo": float(bits[2])})
    return pitches


def main():
    ap = argparse.ArgumentParser(description="Predict the next pitch and print a scouting report.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--bundle", default=str(ROOT / "app" / "model_bundle.json"))
    ap.add_argument("--custom", default=str(ROOT / "my_pitchers.json"), help="JSON file of your own pitchers")
    ap.add_argument("--list", action="store_true", help="list available pitchers and exit")
    ap.add_argument("--pitcher", help="pitcher name (see --list)")
    ap.add_argument("--name", help="name for a one-off pitcher defined with --arsenal")
    ap.add_argument("--team", default="")
    ap.add_argument("--throws", choices=["R", "L"], default="R")
    ap.add_argument("--strike", type=float, help="strike %% for a one-off pitcher (e.g. 63)")
    ap.add_argument("--arsenal", help="one-off pitcher: TYPE:USAGE:MPH,... e.g. FF:55:87,SL:30:77,CH:15:79")
    ap.add_argument("--count", default="0-0", choices=COUNTS)
    ap.add_argument("--batter", default="R", choices=["R", "L"], help="batter side")
    ap.add_argument("--outs", type=int, default=0, choices=[0, 1, 2])
    ap.add_argument("--runners", default="000", help="1st/2nd/3rd flags, e.g. 101 = runners on 1st and 3rd")
    ap.add_argument("--prev", default="", help="previous pitch CLASS:RESULT, e.g. BRK:whiff (not needed at 0-0)")
    ap.add_argument("--tto", type=int, default=1, choices=[1, 2, 3], help="time through the order")
    ap.add_argument("--trust", type=float, help="trust in MLB situational patterns, 0-1 (default: tested value)")
    ap.add_argument("--report", action="store_true", help="also print the full scouting report")
    ap.add_argument("--plot", action="store_true", help="save a location heatmap PNG to outputs/")
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    a = ap.parse_args()

    bundle = load_bundle(a.bundle)
    P, default_strike = load_pitchers(bundle, a.custom)
    tau = a.trust if a.trust is not None else float(bundle.get("tau", 0.1))
    tau = min(1.0, max(0.0, tau))

    if a.list:
        for n, p in P.items():
            tag = f"{p['real']['pitches']} real pitches" if p.get("real") else "your pitcher"
            print(f"  {n:<22} {p['throws']}HP  {p['team']:<14} {tag}")
        return

    if a.arsenal:
        d = {"name": a.name or "Custom pitcher", "team": a.team, "throws": a.throws, "strike_pct": a.strike,
             "pitches": parse_arsenal(a.arsenal)}
        pitcher = build_custom(d, bundle, default_strike)
    elif a.pitcher:
        match = [n for n in P if n.lower() == a.pitcher.lower()] or [n for n in P if a.pitcher.lower() in n.lower()]
        if not match:
            sys.exit(f"No pitcher matching {a.pitcher!r}. Use --list to see names.")
        pitcher = P[match[0]]
    else:
        interactive(bundle, P, tau, a.plot, a.out)
        return

    pc, _, pr = a.prev.partition(":")
    st = {"count": a.count, "batter": a.batter, "outs": a.outs, "runners": a.runners, "tto": a.tto,
          "prevc": pc.upper() or "NONE", "prevr": pr.lower() or "none"}
    if len(st["runners"]) != 3 or set(st["runners"]) - {"0", "1"}:
        sys.exit("--runners needs three digits of 0/1, like 010")
    if st["prevc"] not in CLS + ["NONE"] or st["prevr"] not in RESULTS + ["none"]:
        sys.exit("--prev should look like FB:ball, BRK:whiff, OFF:foul or FB:called")
    st["prevc"] = "none" if st["prevc"] == "NONE" else st["prevc"]
    try:
        valid_state(st)
    except ValueError as e:
        sys.exit(str(e))
    _, ens, loc, grid = show_prediction(bundle, pitcher, st, tau)
    if a.plot:
        save_plot(pitcher, st, ens, loc, grid, a.out)
    if a.report:
        show_report(bundle, pitcher, tau)
        show_game_counts(bundle, pitcher)


if __name__ == "__main__":
    main()
