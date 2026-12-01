"""Builds data/d3_title_game_pitch_by_pitch.csv from the official play-by-play of the 2026 D-III
championship (Game 3, Denison 4, Endicott 3, 10 inn.), in the same columns as a Statcast CSV.
Every pitch result, count, base/out state and score is real; pitch tracking columns are left blank.

    python extras/build_game_csv.py data/scherzer_statcast_2015_2025.csv data/d3_title_game_pitch_by_pitch.csv
(the first file only supplies the column layout)
"""
import sys, csv
import pandas as pd

SRC = sys.argv[1]
OUT = sys.argv[2]
cols = list(pd.read_csv(SRC, nrows=1).columns)

# --- Rosters (Denison B/T from bigred.denison.edu roster; Endicott RHP from team roster) ---
BATS = {"Eron Vega":"R","Jack Lutte":"L","Erik Sundgren":"L","Jack Rollo":"S","Max Fishbein":"R",
        "Cade Nowik":"R","Nate Lloyd":"R","Andrew Fazio":"R","Kelly Crittenberger":"R"}
THROWS = {"Mahoney Daunic":"R","Devin Parker":"R","Evan Scully":"R","Brady Stuart":"R"}

DEN_DEF = {2:"Andrew Fazio",3:"Max Fishbein",4:"Eron Vega",5:"Cade Nowik",6:"Kelly Crittenberger",
           7:"Jack Lutte",8:"Erik Sundgren",9:"Nate Lloyd"}
END_DEF_A = {2:"James Benestad",3:"Cade Bernardo",4:"AJ Hamm",5:"Kyle Grabowski",6:"TJ Liponis",
             7:"John Fusco",8:"Trevor Kamuda",9:"Brenden Walsh"}
END_DEF_B9 = {**END_DEF_A, 2:"Finn Adams",7:"Paul Armstrong",8:"Brenden Walsh",9:"John Fusco"}
END_DEF_B10 = {**END_DEF_B9, 7:"John Fusco",9:"Gavin Gold"}

def end_def(inning):
    return END_DEF_A if inning < 9 else (END_DEF_B9 if inning == 9 else END_DEF_B10)

# --- Plate appearances ---------------------------------------------------------------
# (inn, half, batter, pitcher, seq, inplay, event, des, bb_type, hit_loc,
#  outs_before, (1b,2b,3b) before, runs_on_play)
E = ""
PA = [
(1,"T","Adam Regan","Mahoney Daunic","K",1,"field_out","Adam Regan lines out to second baseman Eron Vega.","line_drive",4,0,(E,E,E),0),
(1,"T","TJ Liponis","Mahoney Daunic","K",1,"field_out","TJ Liponis pops out to second baseman Eron Vega.","popup",4,1,(E,E,E),0),
(1,"T","Kyle Grabowski","Mahoney Daunic","KFF",1,"field_out","Kyle Grabowski flies out to center fielder Erik Sundgren.","fly_ball",8,2,(E,E,E),0),
(1,"B","Eron Vega","Evan Scully","KBKBBFFF",1,"field_out","Eron Vega grounds out to shortstop TJ Liponis.","ground_ball",6,0,(E,E,E),0),
(1,"B","Jack Lutte","Evan Scully","KBFBK",0,"strikeout","Jack Lutte called out on strikes.",E,E,1,(E,E,E),0),
(1,"B","Erik Sundgren","Evan Scully","FBKFBFB",1,"field_out","Erik Sundgren grounds out to second baseman AJ Hamm.","ground_ball",4,2,(E,E,E),0),
(2,"T","Cade Bernardo","Mahoney Daunic","KBF",1,"triple","Cade Bernardo triples to right field.",E,9,0,(E,E,E),0),
(2,"T","Brenden Walsh","Mahoney Daunic","BFBFS",0,"strikeout","Brenden Walsh strikes out swinging.",E,E,0,(E,E,"Cade Bernardo"),0),
(2,"T","John Fusco","Mahoney Daunic","B",1,"single","John Fusco singles up the middle. Cade Bernardo scores.",E,8,1,(E,E,"Cade Bernardo"),1),
(2,"T","AJ Hamm","Mahoney Daunic","FBFFH",0,"hit_by_pitch","AJ Hamm hit by pitch. John Fusco to 2nd.",E,E,1,("John Fusco",E,E),0),
(2,"T","James Benestad","Mahoney Daunic","B",1,"double_play","James Benestad lines into a double play, second baseman Eron Vega unassisted. John Fusco doubled off 2nd.","line_drive",4,1,("AJ Hamm","John Fusco",E),0),
(2,"B","Jack Rollo","Evan Scully","BSK",1,"field_out","Jack Rollo grounds out to second baseman AJ Hamm.","ground_ball",4,0,(E,E,E),0),
(2,"B","Max Fishbein","Evan Scully","FBBBB",0,"walk","Max Fishbein walks.",E,E,1,(E,E,E),0),
(2,"B","Cade Nowik","Evan Scully","K",1,"field_out","Cade Nowik flies out to center fielder Trevor Kamuda.","fly_ball",8,1,("Max Fishbein",E,E),0),
(2,"B","Nate Lloyd","Evan Scully","KBKFF",1,"field_out","Nate Lloyd grounds out to shortstop TJ Liponis.","ground_ball",6,2,("Max Fishbein",E,E),0),
(3,"T","Trevor Kamuda","Mahoney Daunic","BKK",1,"field_out","Trevor Kamuda flies out to right fielder Nate Lloyd.","fly_ball",9,0,(E,E,E),0),
(3,"T","Adam Regan","Mahoney Daunic","BFBBB",0,"walk","Adam Regan walks.",E,E,1,(E,E,E),0),
(3,"T","TJ Liponis","Mahoney Daunic","K",1,"home_run","TJ Liponis homers to left field. Adam Regan scores.",E,E,1,("Adam Regan",E,E),2),
(3,"T","Kyle Grabowski","Mahoney Daunic","F",1,"field_out","Kyle Grabowski grounds out to shortstop Kelly Crittenberger.","ground_ball",6,1,(E,E,E),0),
(3,"T","Cade Bernardo","Mahoney Daunic","FB",1,"double","Cade Bernardo doubles to right-center field.",E,E,2,(E,E,E),0),
(3,"T","Brenden Walsh","Devin Parker","BKSF",1,"field_out","Brenden Walsh grounds out to pitcher Devin Parker.","ground_ball",1,2,(E,"Cade Bernardo",E),0),
(3,"B","Andrew Fazio","Evan Scully","BBBKFF",1,"field_out","Andrew Fazio grounds out to second baseman AJ Hamm.","ground_ball",4,0,(E,E,E),0),
(3,"B","Kelly Crittenberger","Evan Scully","KBB",1,"field_out","Kelly Crittenberger flies out to center fielder Trevor Kamuda.","fly_ball",8,1,(E,E,E),0),
(3,"B","Eron Vega","Evan Scully","F",1,"field_out","Eron Vega grounds out to second baseman AJ Hamm.","ground_ball",4,2,(E,E,E),0),
(4,"T","John Fusco","Devin Parker","BBK",1,"field_out","John Fusco grounds out to shortstop Kelly Crittenberger.","ground_ball",6,0,(E,E,E),0),
(4,"T","AJ Hamm","Devin Parker","BB",1,"field_out","AJ Hamm flies out to shortstop Kelly Crittenberger.","fly_ball",6,1,(E,E,E),0),
(4,"T","James Benestad","Devin Parker","KKB",1,"field_out","James Benestad grounds out to third baseman Cade Nowik.","ground_ball",5,2,(E,E,E),0),
(4,"B","Jack Lutte","Evan Scully","FSS",0,"strikeout","Jack Lutte strikes out swinging.",E,E,0,(E,E,E),0),
(4,"B","Erik Sundgren","Evan Scully","FFBS",0,"strikeout","Erik Sundgren strikes out swinging.",E,E,1,(E,E,E),0),
(4,"B","Jack Rollo","Evan Scully","FBKBFS",0,"strikeout","Jack Rollo strikes out swinging, catcher James Benestad to first baseman Cade Bernardo.",E,E,2,(E,E,E),0),
(5,"T","Trevor Kamuda","Devin Parker","BKSFBS",0,"strikeout","Trevor Kamuda strikes out swinging.",E,E,0,(E,E,E),0),
(5,"T","Adam Regan","Devin Parker","BFSBH",0,"hit_by_pitch","Adam Regan hit by pitch.",E,E,1,(E,E,E),0),
(5,"T","TJ Liponis","Devin Parker","KF",1,"field_out","TJ Liponis flies out to right fielder Nate Lloyd down the right-field line.","fly_ball",9,1,("Adam Regan",E,E),0),
(5,"T","Kyle Grabowski","Devin Parker","KS",1,"field_error","Kyle Grabowski reaches on a throwing error by third baseman Cade Nowik. Adam Regan to 3rd.",E,5,2,("Adam Regan",E,E),0),
(5,"T","Cade Bernardo","Devin Parker","KKS",0,"strikeout","Cade Bernardo strikes out swinging.",E,E,2,("Kyle Grabowski",E,"Adam Regan"),0),
(5,"B","Max Fishbein","Evan Scully","FB",1,"home_run","Max Fishbein homers to left field.",E,E,0,(E,E,E),1),
(5,"B","Cade Nowik","Evan Scully","SFK",0,"strikeout","Cade Nowik called out on strikes.",E,E,0,(E,E,E),0),
(5,"B","Nate Lloyd","Evan Scully","BK",1,"field_out","Nate Lloyd grounds out to shortstop TJ Liponis.","ground_ball",6,1,(E,E,E),0),
(5,"B","Andrew Fazio","Evan Scully","KBF",1,"field_out","Andrew Fazio grounds out to second baseman AJ Hamm.","ground_ball",4,2,(E,E,E),0),
(6,"T","Brenden Walsh","Devin Parker","KFBS",0,"strikeout","Brenden Walsh strikes out swinging.",E,E,0,(E,E,E),0),
(6,"T","John Fusco","Devin Parker","KB",1,"double","John Fusco doubles to right-center field.",E,E,1,(E,E,E),0),
(6,"T","AJ Hamm","Devin Parker","SBBSBF",1,"field_out","AJ Hamm grounds out to shortstop Kelly Crittenberger.","ground_ball",6,1,(E,"John Fusco",E),0),
(6,"T","James Benestad","Devin Parker","BBBB",0,"walk","James Benestad walks.",E,E,2,(E,"John Fusco",E),0),
(6,"T","Trevor Kamuda","Devin Parker","BBKKFK",0,"strikeout","Trevor Kamuda called out on strikes.",E,E,2,("James Benestad","John Fusco",E),0),
(6,"B","Kelly Crittenberger","Evan Scully","KFBBBB",0,"walk","Kelly Crittenberger walks.",E,E,0,(E,E,E),0),
(6,"B","Eron Vega","Evan Scully","",1,"double","Eron Vega doubles to right-center field. Kelly Crittenberger scores.",E,E,0,("Kelly Crittenberger",E,E),1),
(6,"B","Jack Lutte","Colby Correia","BKF",1,"field_out","Jack Lutte grounds out to shortstop TJ Liponis up the middle. Eron Vega to 3rd.","ground_ball",6,0,(E,"Eron Vega",E),0),
(6,"B","Erik Sundgren","Colby Correia","SB",1,"single","Erik Sundgren singles through the left side. Eron Vega scores.",E,7,1,(E,E,"Eron Vega"),1),
(6,"B","Jack Rollo","Colby Correia","BBS",1,"single","Jack Rollo singles through the right side.",E,9,2,(E,E,E),0),
(6,"B","Max Fishbein","Colby Correia","",1,"single","Max Fishbein singles through the left side. Jack Rollo to 2nd.",E,7,2,("Jack Rollo",E,E),0),
(6,"B","Cade Nowik","Colby Correia","F",1,"field_out","Cade Nowik lines out to right fielder Brenden Walsh.","line_drive",9,2,("Max Fishbein","Jack Rollo",E),0),
(7,"T","Adam Regan","Devin Parker","B",1,"double","Adam Regan doubles to right-center field.",E,E,0,(E,E,E),0),
(7,"T","TJ Liponis","Devin Parker","FBF",1,"field_out","TJ Liponis lines out to second baseman Eron Vega.","line_drive",4,0,(E,"Adam Regan",E),0),
(7,"T","Kyle Grabowski","Devin Parker","SFS",0,"strikeout","Kyle Grabowski strikes out swinging.",E,E,1,(E,"Adam Regan",E),0),
(7,"T","Cade Bernardo","Devin Parker","B",1,"field_out","Cade Bernardo lines out to shortstop Kelly Crittenberger.","line_drive",6,2,(E,"Adam Regan",E),0),
(7,"B","Nate Lloyd","Colby Correia","BBKBB",0,"walk","Nate Lloyd walks.",E,E,0,(E,E,E),0),
(7,"B","Andrew Fazio","Colby Correia","FBB",1,"sac_bunt","Andrew Fazio sacrifice bunt, pitcher Colby Correia to first. Nate Lloyd to 2nd.","ground_ball",1,0,("Nate Lloyd",E,E),0),
(7,"B","Kelly Crittenberger","Kyan Bagshaw","BKB",1,"field_out","Kelly Crittenberger grounds out to shortstop TJ Liponis.","ground_ball",6,1,(E,"Nate Lloyd",E),0),
(7,"B","Eron Vega","Kyan Bagshaw","K",1,"field_out","Eron Vega flies out to right fielder Brenden Walsh.","fly_ball",9,2,(E,"Nate Lloyd",E),0),
(8,"T","Brenden Walsh","Devin Parker","FBBFS",0,"strikeout","Brenden Walsh strikes out swinging.",E,E,0,(E,E,E),0),
(8,"T","John Fusco","Devin Parker","FBB",1,"field_out","John Fusco grounds out, pitcher Devin Parker to shortstop Kelly Crittenberger to first baseman Max Fishbein.","ground_ball",1,1,(E,E,E),0),
(8,"T","AJ Hamm","Devin Parker","BBBK",1,"field_out","AJ Hamm flies out to center fielder Erik Sundgren.","fly_ball",8,2,(E,E,E),0),
(8,"B","Jack Lutte","Brady Stuart","",1,"field_out","Jack Lutte flies out to center fielder Trevor Kamuda.","fly_ball",8,0,(E,E,E),0),
(8,"B","Erik Sundgren","Brady Stuart","FFS",0,"strikeout","Erik Sundgren strikes out swinging.",E,E,1,(E,E,E),0),
(8,"B","Jack Rollo","Brady Stuart","BKKBBFFFFB",0,"walk","Jack Rollo walks.",E,E,2,(E,E,E),0),
(8,"B","Max Fishbein","Brady Stuart","KSB",1,"field_out","Max Fishbein flies out to right fielder Brenden Walsh.","fly_ball",9,2,("Bobby Haarde",E,E),0),
(9,"T","Brady Rickenbach","Devin Parker","SFS",0,"strikeout","Pinch-hitter Brady Rickenbach strikes out swinging.",E,E,0,(E,E,E),0),
(9,"T","Paul Armstrong","Devin Parker","BKFS",0,"strikeout","Pinch-hitter Paul Armstrong strikes out swinging.",E,E,1,(E,E,E),0),
(9,"T","Adam Regan","Devin Parker","KBBSBB",0,"walk","Adam Regan walks. (Pinch-runner Anthony Lucibello then caught stealing 2nd, catcher Andrew Fazio to second baseman Eron Vega, to end the inning.)",E,E,2,(E,E,E),0),
(9,"B","Cade Nowik","Brady Stuart","SKS",0,"strikeout","Cade Nowik strikes out swinging.",E,E,0,(E,E,E),0),
(9,"B","Nate Lloyd","Brady Stuart","KBFFB",1,"field_out","Nate Lloyd fouls out to first baseman Cade Bernardo.",E,3,1,(E,E,E),0),
(9,"B","Andrew Fazio","Brady Stuart","FBFFB",1,"field_out","Andrew Fazio grounds out to shortstop TJ Liponis.","ground_ball",6,2,(E,E,E),0),
(10,"T","TJ Liponis","Devin Parker","KS",1,"field_out","TJ Liponis flies out to right fielder Nate Lloyd down the right-field line.","fly_ball",9,0,(E,E,E),0),
(10,"T","Kyle Grabowski","Devin Parker","FSB",1,"field_out","Kyle Grabowski flies out to center fielder Erik Sundgren.","fly_ball",8,1,(E,E,E),0),
(10,"T","Cade Bernardo","Devin Parker","BBK",1,"field_out","Cade Bernardo grounds out to second baseman Eron Vega.","ground_ball",4,2,(E,E,E),0),
(10,"B","Kelly Crittenberger","Brady Stuart","KB",1,"single","Kelly Crittenberger singles to left field.",E,7,0,(E,E,E),0),
(10,"B","Eron Vega","Brady Stuart","BBFFB",1,"single","Eron Vega singles to center field. Kelly Crittenberger to 2nd.",E,8,0,("Kelly Crittenberger",E,E),0),
(10,"B","Jack Lutte","Matt Pappalardo","FBBF",1,"single","Jack Lutte singles to right field. Kelly Crittenberger scores. Eron Vega to 2nd. Denison wins the national championship on a walk-off.",E,9,0,("Eron Vega","Kelly Crittenberger",E),1),
]

DESC = {"B":"ball","K":"called_strike","S":"swinging_strike","F":"foul","H":"hit_by_pitch"}
TYPE = {"B":"B","K":"S","S":"S","F":"S","H":"B"}

def last_first(n):
    f, l = n.split(" ", 1)
    return f"{l}, {f}"

rows = []
score = {"END":0,"DEN":0}
bf = {}; prior_pa = {}
for ab, (inn, half, bat, pit, seq, inplay, ev, des, bbt, loc, outs, bases, runs) in enumerate(PA, 1):
    bat_team, fld_team = ("END","DEN") if half == "T" else ("DEN","END")
    pitches = list(seq) + (["X"] if inplay else [])
    bf[pit] = bf.get(pit, 0) + 1
    tto = (bf[pit] - 1) // 9 + 1
    npa = prior_pa.get(bat, 0); prior_pa[bat] = npa + 1
    stand = BATS.get(bat, "")
    if stand == "S":
        t = THROWS.get(pit, "")
        stand = {"R":"L","L":"R"}.get(t, "")
    fielders = DEN_DEF if half == "T" else end_def(inn)
    b = s = 0
    for i, p in enumerate(pitches, 1):
        final = i == len(pitches)
        r = {c: "" for c in cols}
        pre = dict(score)
        post = dict(score)
        if final:
            post[bat_team] += runs
        r.update({
            "game_date":"2026-06-04","player_name":last_first(pit),
            "description": "hit_into_play" if p == "X" else DESC[p],
            "type": "X" if p == "X" else TYPE[p],
            "events": ev if final else "", "des": des if final else "",
            "game_type":"W","stand":stand,"p_throws":THROWS.get(pit,""),
            "home_team":"DEN","away_team":"END",
            "hit_location": loc if (final and p == "X") else "",
            "bb_type": bbt if (final and p == "X") else "",
            "balls":b,"strikes":s,"game_year":2026,
            "on_1b":bases[0],"on_2b":bases[1],"on_3b":bases[2],
            "outs_when_up":outs,"inning":inn,"inning_topbot":"Top" if half=="T" else "Bot",
            "umpire":"Bryce McCalla",
            "at_bat_number":ab,"pitch_number":i,
            "home_score":pre["DEN"],"away_score":pre["END"],
            "bat_score":pre[bat_team],"fld_score":pre[fld_team],
            "post_home_score":post["DEN"],"post_away_score":post["END"],
            "post_bat_score":post[bat_team],"post_fld_score":post[fld_team],
            "home_score_diff":pre["DEN"]-pre["END"],"bat_score_diff":pre[bat_team]-pre[fld_team],
            "n_thruorder_pitcher":tto,"n_priorpa_thisgame_player_at_bat":npa,
            "batter_name":bat,"pitcher_name":pit,
        })
        for pos, name in fielders.items():
            r[f"fielder_{pos}"] = name
        rows.append(r)
        if p == "B": b += 1
        elif p in "KS": s += 1
        elif p == "F" and s < 2: s += 1
    score[bat_team] += runs

out_cols = cols + ["batter_name","pitcher_name"]
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=out_cols, quoting=csv.QUOTE_NONNUMERIC)
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in out_cols})
print(len(rows), "pitches,", len(PA), "PAs, final score", score)
