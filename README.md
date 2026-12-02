# D-III Next-Pitch Scout

Predicts the next pitch type (fastball / breaking ball / changeup) and location for a pitcher in a given
situation, and writes a scouting report. Three models (logistic regression, random forest, gradient
boosting) are trained on real MLB Statcast pitches (Max Scherzer and Clayton Kershaw, 2015–2025) and fitted
to each D-III pitcher's arsenal and command.

## What's in the folder

| File | What it does |
|---|---|
| `predict.py` | Command-line predictor and scouting report. Works right away using the trained models in `app/`. |
| `serve.py` | Opens the interactive scouting tool (`app/index.html`) in your browser. |
| `train.py` | Retrains every model from the CSVs in `data/` and rewrites `app/model_bundle.json` (5–15 min). |
| `tree_models.py` | Standalone random forest + gradient boosting for pitch class and location: trains, tests, shows what drives them (`--show-tree` prints a small tree as rules). |
| `scouting_stats.py` | Counts each D-III pitcher's real count tendencies from game data and adds them to the bundle (seconds; `train.py` runs it too). |
| `my_pitchers.json` | Your own pitchers: name, hand, pitches, usage %, velo. |
| `data/` | Scherzer and Kershaw Statcast files, and pitch-by-pitch game data for the D-III pitchers. |
| `extras/` | The scripts that built the D-III game file and its *estimated* tracking columns. |
| `outputs/` | Heatmap images from `predict.py --plot`. |

## Setup (once)

1. Install [Python 3.10+](https://www.python.org/downloads/) and [VS Code](https://code.visualstudio.com/).
   On Windows, tick **"Add python.exe to PATH"** in the installer.
2. In VS Code: **File → Open Folder…** and pick this `pitch-scout` folder.
   Install the **Python** extension if VS Code suggests it.
3. **Terminal → Run Task… → "Set up: create .venv and install packages"**. This makes a private
   Python environment in `.venv` and installs numpy, pandas, scikit-learn and matplotlib.
4. **Ctrl+Shift+P → "Python: Select Interpreter"** → choose the one in `.venv`.

Prefer the terminal? Same thing by hand:

```bash
# Mac / Linux
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Windows (PowerShell)
py -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run it

Open the **Run and Debug** panel (Ctrl+Shift+D), pick one from the dropdown and press ▶:

- **Predict next pitch (interactive)**: asks for pitcher, count, batter side, outs, runners, previous
  pitch and time through the order, then prints the call and saves a heatmap.
- **Scouting report: Brady Stuart**: a ready-made example.
- **Open scouting tool in browser**: the full interactive page.
- **Retrain models (5–15 min)**: rebuilds everything from `data/`.

Or from the terminal:

```bash
python predict.py                                   # interactive
python predict.py --list                            # who's available
python predict.py --pitcher "Brady Stuart" --count 1-2 --batter R --outs 1 --prev BRK:whiff
python predict.py --pitcher "Devin Parker" --report --plot
python predict.py --name "Jake Miller" --throws L --strike 62 --arsenal FF:55:86,SL:30:76,CH:15:78
python predict.py --pitcher Stuart --count 3-1 --prev FB:ball --trust 0.5   # lean harder on MLB patterns
python serve.py                                     # web tool at http://localhost:8000
python scouting_stats.py                            # refresh the pitchers' real count tendencies only
python train.py                                     # retrain
```

### What the scouting report includes

- **Pitcher count tendencies (real):** strike %, called strikes, swing rate, whiffs per swing and balls in play for
  the first pitch, hitter-ahead, even, pitcher-ahead, full and two-strike counts, plus how often he works ahead,
  his two-strike putaway rate and how many batters reach three balls.
- **Predicted pitch mix by count (model):** fastball / breaking ball / changeup for every count, vs right- and left-handed hitters.
Real count tendencies rest on small samples (5–109 game pitches per pitcher), so read them as hints.
The changeup class also covers splitters.

The report has a second tab, **Situational practice**: the three situations from Little League University's
"Situational Hitting 101" (hit-and-run; runner on 2nd, no outs; runner on 3rd, fewer than 2 outs with the infield
back or in). Each card gives the hitter's job and approach, what this pitcher is likely to throw in that base-out
state, and a 10-pitch practice round with scoring.

On the web page, **Save as PDF** opens the print dialog with a print layout, and **Download report (.html)**
saves a single file (prediction, heatmap and both report tabs) you can email or open anywhere.
Under the heatmap, **Throw a pitch** / **Throw 10** animate pitches drawn from the current prediction
(the flight path is illustrative, not tracked movement).

Situation inputs: `--count` balls-strikes, `--batter R|L`, `--outs 0-2`, `--runners` as three 0/1 digits for
1st/2nd/3rd (e.g. `101`), `--prev CLASS:RESULT` with CLASS `FB|BRK|OFF` and RESULT `ball|called|whiff|foul`
(not needed at 0-0), `--tto 1-3` time through the order.

Pitch types for arsenals: `FF` 4-seam, `SI` sinker/2-seam, `FC` cutter, `SL` slider, `ST` sweeper,
`CU` curveball, `KC` knuckle curve, `SV` slurve, `CH` changeup, `FS` splitter.

## Put it online (Streamlit Community Cloud)

`streamlit_app.py` shows the scouting tool, the video charting page and the regression page as three tabs, with the model data built in.

```bash
streamlit run streamlit_app.py          # try it locally at http://localhost:8501
```

1. Push this folder to a GitHub repository (see below).
2. At **share.streamlit.io**, sign in with GitHub, choose **Create app → Deploy a public app from GitHub**, pick the
   repository and branch `main`, and set **Main file path** to `streamlit_app.py`.
3. After retraining (`python train.py`), commit and push the new `app/model_bundle.json`; the app updates itself.

Pitchers added on the page and video charts are saved in each visitor's browser, not shared between visitors.

## Chart pitches from video (free)

Open **Chart pitches from video →** on the web tool (or `http://localhost:8000/chart.html`). The video plays in
your browser; nothing is uploaded and no paid service is used.

1. Choose the video, the pitcher (D-III pitchers with game data link to their pitch-by-pitch record), the camera angle, and the frame rate
   the camera **recorded** at (phone slo-mo: 120 or 240).
2. On a frame where the plate is clear, **Set plate** and click its two front corners (17 in): that's the ruler for location.
3. For each pitch: step to the release frame and press **R**, step to where the ball reaches the glove and press **A**,
   then click the ball.
4. Name each pitch type (or **Suggest pitch types**), then **Use as pitcher in the scouting tool** to turn the chart
   into an arsenal with measured velocities, or **Download chart (.csv)** to keep it.

Speed accuracy is about ±1 frame: roughly ±6 mph at 30 fps, ±3 at 60, ±1–2 at 120–240. Location is rough.

## See the regression model

Open **Regression model →** on the web tool (or `http://localhost:8000/model.html`). Pick a situation and it shows the
points each input adds in both regressions (pitch and location), how the result is fitted to a D-III pitcher, and how
well every model tested. `train.py` saves these points in `app/model_bundle.json`.

## Add your own pitchers

Edit `my_pitchers.json` (copy the example block). They appear in `--list`, in interactive mode, and can be
used with `--pitcher`. Usage percentages are rescaled to 100. Leave `strike_pct` as `null` to use the D-III
pitchers' average. Pitchers you add inside the web page are saved in that browser only.

## Add more MLB training pitchers

1. On [Baseball Savant's Statcast Search](https://baseballsavant.mlb.com/statcast_search), set Player Type
   to Pitcher, choose the pitcher and seasons, search, then download the CSV. Very large searches can be
   capped, so download a few seasons at a time if needed.
2. Save each file in `data/` with `statcast` in its name (e.g. `wheeler_statcast_2019_2025.csv`).
3. Run `python train.py`. Left-handers are mirrored automatically. The run prints every test result.

## How much to trust it

- **Within one pitcher the models work.** On held-out games they beat "just know his pitch mix" by about
  10% (log loss 0.775 vs 0.865), and they still help on later seasons.
- **Across pitchers they barely do.** Trained on Scherzer and used on Kershaw (or the reverse), they predicted
  *worse* than the target's overall mix. Every D-III pitcher is that cross-pitcher case, so the default
  `--trust` is 0.10: calls are mostly the pitcher's pitch mix with a small situational lean. Raise it to see
  what the full MLB patterns would say, but read those swings as hints.
- **Arsenals:** only Brady Stuart's is publicly reported. The other D-III arms use typical right-hander mixes.
  Correia, Bagshaw and Pappalardo are assumed right-handed.
- **`data/d3_title_game_ESTIMATED_tracking.csv` is simulated**, not measured. No tracking system recorded those
  pitches, and every estimated column is listed in its `estimated_fields` column. The models never train on it.
- The biggest upgrade is charting your own pitchers' pitch types: the models do well once they've seen a
  pitcher's own pitches.
