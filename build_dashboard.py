import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
ASSETS_DIR.mkdir(exist_ok=True)

# 1. Load official BTAA datasets
tb = pd.read_csv(BASE_DIR / "team_box.csv", low_memory=False)
teams = pd.read_csv(BASE_DIR / "teams.csv", low_memory=False)
rankings = pd.read_csv(BASE_DIR / "rankings.csv", low_memory=False)

b10_teams = teams[teams["conference_name"].str.contains("Big Ten", case=False, na=False)].copy()
b10_ids = set(b10_teams["team_id"].unique())
team_meta = b10_teams.set_index("team_id")[
    ["display_name", "short_name", "abbreviation", "color", "alternate_color", "logo"]
].to_dict("index")

# 2. Section 1: 12-Year Scoring Trends (2014-2026 full D1 coverage)
def build_era(df):
    g = df.groupby("season").agg(
        games=("game_id", "count"),
        ppg=("team_score", "mean"),
        fga=("field_goals_attempted", "mean"),
        fg3a=("three_point_field_goals_attempted", "mean"),
        fta=("free_throws_attempted", "mean"),
    ).reset_index()
    g["fg3_rate"] = (g["fg3a"] / g["fga"].replace(0, np.nan) * 100).round(2)
    g["ft_rate"] = (g["fta"] / g["fga"].replace(0, np.nan) * 100).round(2)
    g["ppg"] = g["ppg"].round(2)
    return g[g["season"] >= 2014].to_dict("records")

era_all = build_era(tb)
era_b10 = build_era(tb[tb["team_id"].isin(b10_ids)])

ap_26 = (
    rankings[(rankings["type"] == "ap") & (rankings["current"] > 0)]
    .set_index("team_id")["current"]
    .to_dict()
)

# 3. Sections 2, 3, 4: Big Ten Team Styles, Game-by-Game Results, & Home/Away Splits (2024-2026)
seasons_data = {}
for yr in [2024, 2025, 2026]:
    sub = tb[(tb["season"] == yr) & (tb["team_id"].isin(b10_ids))].copy()
    sub["pt_diff"] = sub["team_score"] - sub["opponent_team_score"]

    opp_rows = tb[(tb["season"] == yr) & (tb["game_id"].isin(sub["game_id"]))].copy()
    opp_rows = opp_rows[opp_rows["team_id"] != opp_rows["opponent_team_id"]]

    merged = sub.merge(
        opp_rows[[
            "game_id", "team_id", "field_goals_attempted",
            "offensive_rebounds", "turnovers", "free_throws_attempted", "team_score"
        ]],
        left_on=["game_id", "opponent_team_id"],
        right_on=["game_id", "team_id"],
        suffixes=("", "_opp"),
    )

    merged["poss"] = (
        merged["field_goals_attempted"]
        - merged["offensive_rebounds"]
        + merged["turnovers"]
        + 0.475 * merged["free_throws_attempted"]
    )
    merged["opp_poss"] = (
        merged["field_goals_attempted_opp"]
        - merged["offensive_rebounds_opp"]
        + merged["turnovers_opp"]
        + 0.475 * merged["free_throws_attempted_opp"]
    )
    merged["paint_share"] = merged["points_in_paint"] / merged["team_score"].replace(0, np.nan) * 100
    merged["fb_share"] = merged["fast_break_points"] / merged["team_score"].replace(0, np.nan) * 100
    merged["tov_share"] = merged["turnover_points"] / merged["team_score"].replace(0, np.nan) * 100
    merged["chaos_share"] = merged["fb_share"] + merged["tov_share"]
    merged["fg3_rate"] = (
        merged["three_point_field_goals_attempted"]
        / merged["field_goals_attempted"].replace(0, np.nan)
        * 100
    )

    ha = sub.groupby(["team_id", "team_home_away"]).agg(
        g=("game_id", "count"),
        w=("team_winner", lambda s: int((s == True).sum())),
        diff=("pt_diff", "mean"),
    ).reset_index()
    ha["win_pct"] = ha["w"] / ha["g"] * 100
    ha_piv = ha.pivot(index="team_id", columns="team_home_away", values=["win_pct", "diff", "g", "w"])

    game_log_map = {}
    for tid, grp in sub.sort_values("game_date").groupby("team_id"):
        game_log_map[int(tid)] = [
            {
                "d": str(row["game_date"])[5:],
                "opp": str(row["opponent_team_short_display_name"]),
                "diff": int(row["pt_diff"]),
                "ha": "H" if row["team_home_away"] == "home" else "A",
            }
            for _, row in grp.iterrows()
        ]

    agg = merged.groupby("team_id").agg(
        games=("game_id", "count"),
        wins=("team_winner", lambda s: int((s == True).sum())),
        ppg=("team_score", "mean"),
        opp_ppg=("opponent_team_score", "mean"),
        pts_sum=("team_score", "sum"),
        poss_sum=("poss", "sum"),
        opp_pts_sum=("team_score_opp", "sum"),
        opp_poss_sum=("opp_poss", "sum"),
        paint_pts=("points_in_paint", "mean"),
        fb_pts=("fast_break_points", "mean"),
        tov_pts=("turnover_points", "mean"),
        paint_share=("paint_share", "mean"),
        fb_share=("fb_share", "mean"),
        tov_share=("tov_share", "mean"),
        chaos_share=("chaos_share", "mean"),
        fg3_rate=("fg3_rate", "mean"),
    ).reset_index()

    agg["ortg"] = agg["pts_sum"] / agg["poss_sum"] * 100
    agg["drtg"] = agg["opp_pts_sum"] / agg["opp_poss_sum"] * 100
    agg["net_rtg"] = agg["ortg"] - agg["drtg"]
    agg["win_pct"] = agg["wins"] / agg["games"] * 100

    def norm01(s):
        mn, mx = s.min(), s.max()
        return ((s - mn) / (mx - mn) * 100) if mx > mn else pd.Series(50.0, index=s.index)

    agg["dna_paint"] = norm01(agg["paint_share"])
    agg["dna_chaos"] = norm01(agg["chaos_share"])
    agg["dna_3pt"] = norm01(agg["fg3_rate"])
    agg["dna_def"] = norm01(-agg["drtg"])
    agg["dna_win"] = norm01(agg["win_pct"])

    med_p = agg["paint_share"].median()
    med_c = agg["chaos_share"].median()

    rows = []
    for rank_idx, (_, r) in enumerate(agg.sort_values("net_rtg", ascending=False).iterrows(), start=1):
        tid = int(r["team_id"])
        meta = team_meta.get(tid, {})
        color = "#" + str(meta.get("color", "1B5299")).lstrip("#")
        if color.lower() in ["#ffffff", "#f5f5f5", "#000000", "#231f20"]:
            alt = "#" + str(meta.get("alternate_color", "F5B700")).lstrip("#")
            color = alt if alt.lower() != "#ffffff" else "#1B5299"
        if meta.get("short_name") == "Maryland":
            color = "#D9232E"

        if r["paint_share"] >= med_p and r["chaos_share"] >= med_c:
            archetype = "All-Around Scorer"
        elif r["paint_share"] < med_p and r["chaos_share"] >= med_c:
            archetype = "Fast-Break & Pressure"
        elif r["paint_share"] >= med_p and r["chaos_share"] < med_c:
            archetype = "Inside-the-Paint"
        else:
            archetype = "Outside Shooters"

        h_diff = float(ha_piv.loc[tid, ("diff", "home")]) if tid in ha_piv.index else 0.0
        a_diff = float(ha_piv.loc[tid, ("diff", "away")]) if tid in ha_piv.index else 0.0
        h_win = float(ha_piv.loc[tid, ("win_pct", "home")]) if tid in ha_piv.index else 0.0
        a_win = float(ha_piv.loc[tid, ("win_pct", "away")]) if tid in ha_piv.index else 0.0

        rows.append({
            "team_id": tid,
            "net_rank": rank_idx,
            "name": meta.get("short_name", str(tid)),
            "display_name": meta.get("display_name", str(tid)),
            "abbr": meta.get("abbreviation", ""),
            "color": color,
            "logo": meta.get("logo", ""),
            "ap_rank": int(ap_26[tid]) if (yr == 2026 and tid in ap_26) else None,
            "archetype": archetype,
            "record": f"{int(r['wins'])}–{int(r['games'] - r['wins'])}",
            "win_pct": round(float(r["win_pct"]), 1),
            "ppg": round(float(r["ppg"]), 1),
            "opp_ppg": round(float(r["opp_ppg"]), 1),
            "ortg": round(float(r["ortg"]), 1),
            "drtg": round(float(r["drtg"]), 1),
            "net_rtg": round(float(r["net_rtg"]), 1),
            "paint_pts": round(float(r["paint_pts"]), 1),
            "fb_pts": round(float(r["fb_pts"]), 1),
            "tov_pts": round(float(r["tov_pts"]), 1),
            "paint_share": round(float(r["paint_share"]), 1),
            "fb_share": round(float(r["fb_share"]), 1),
            "tov_share": round(float(r["tov_share"]), 1),
            "chaos_share": round(float(r["chaos_share"]), 1),
            "fg3_rate": round(float(r["fg3_rate"]), 1),
            "home_diff": round(h_diff, 1),
            "away_diff": round(a_diff, 1),
            "diff_swing": round(h_diff - a_diff, 1),
            "home_win": round(h_win, 1),
            "away_win": round(a_win, 1),
            "win_swing": round(h_win - a_win, 1),
            "heartbeat": game_log_map.get(tid, []),
            "dna": [
                round(float(r["dna_paint"]), 1),
                round(float(r["dna_chaos"]), 1),
                round(float(r["dna_3pt"]), 1),
                round(float(r["dna_def"]), 1),
                round(float(r["dna_win"]), 1),
            ],
        })
    seasons_data[str(yr)] = rows

# 4. Generate Static High-Res Preview PNG for GitHub README.md
df26 = pd.DataFrame(seasons_data["2026"])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.6), gridspec_kw={"width_ratios": [1.15, 1]})
fig.patch.set_facecolor("#F6F1E7")

ax1.set_facecolor("#FFFFFF")
med_p26 = df26["paint_share"].median()
med_c26 = df26["chaos_share"].median()
ax1.axvline(med_p26, color="#121417", linestyle="--", linewidth=1.2, alpha=0.6)
ax1.axhline(med_c26, color="#121417", linestyle="--", linewidth=1.2, alpha=0.6)

for _, r in df26.iterrows():
    c = "#D9232E" if r["name"] == "Maryland" else ("#1B5299" if r["name"] == "UCLA" else ("#F5B700" if r["name"] == "Ohio State" else "#121417"))
    sz = max(75, r["win_pct"] * 3.0)
    ax1.scatter(r["paint_share"], r["chaos_share"], s=sz, color=c, edgecolors="#121417", linewidth=1.6, zorder=4)
    dx = -0.95 if r["abbr"] == "UCLA" else 0.28
    dy = 0.45 if r["abbr"] != "WASH" else -0.85
    ax1.text(r["paint_share"] + dx, r["chaos_share"] + dy, r["abbr"], fontsize=8.5, fontweight="bold", color="#121417", zorder=5)

ax1.set_xlim(df26["paint_share"].min() - 1.2, df26["paint_share"].max() + 1.4)
ax1.set_ylim(df26["chaos_share"].min() - 1.6, df26["chaos_share"].max() + 1.6)
ax1.set_title("2026 BIG TEN: FAST-BREAK & TURNOVER PTS vs. INSIDE SCORING", fontsize=11, fontweight="bold", color="#121417", pad=10)
ax1.set_xlabel("Inside Scoring (% of Points in the Paint)", fontsize=9.5, fontweight="bold")
ax1.set_ylabel("Fast-Break & Turnover Points (% of Points)", fontsize=9.5, fontweight="bold")
for sp in ax1.spines.values():
    sp.set_linewidth(2)
    sp.set_color("#121417")
ax1.grid(True, linestyle=":", alpha=0.45, color="#999999")

df_f = df26.sort_values("diff_swing", ascending=True)
ax2.set_facecolor("#FFFFFF")
ax2.axvline(0, color="#121417", linewidth=1.3)
for _, r in df_f.iterrows():
    lc = "#D9232E" if r["name"] == "Maryland" else "#555555"
    lw = 3.0 if r["name"] == "Maryland" else 1.8
    ax2.plot([r["away_diff"], r["home_diff"]], [r["name"], r["name"]], color=lc, linewidth=lw, zorder=2)

ax2.scatter(df_f["away_diff"], df_f["name"], s=65, color="#F6F1E7", edgecolors="#1B5299", linewidth=2.2, label="Away Margin", zorder=4)
ax2.scatter(df_f["home_diff"], df_f["name"], s=75, color="#D9232E", edgecolors="#121417", linewidth=1.4, label="Home Margin", zorder=5)
ax2.set_title("HOME-COURT ADVANTAGE (AVG POINT MARGIN)", fontsize=11, fontweight="bold", color="#121417", pad=10)
ax2.set_xlabel("Average Scoring Margin (Points)", fontsize=9.5, fontweight="bold")
ax2.legend(loc="lower right", frameon=True, facecolor="#F6F1E7", edgecolor="#121417", fontsize=8.5)
for sp in ax2.spines.values():
    sp.set_linewidth(2)
    sp.set_color("#121417")
ax2.grid(True, axis="x", linestyle=":", alpha=0.45, color="#999999")

fig.suptitle("HOW BIG TEN WOMEN'S BASKETBALL WINS · 2027 BTAA DATA VIZ CHAMPIONSHIP", fontsize=14, fontweight="bold", color="#121417", y=0.98)
plt.tight_layout(rect=[0, 0.01, 1, 0.93])
preview_path = ASSETS_DIR / "preview_dashboard.png"
plt.savefig(preview_path, dpi=180, facecolor=fig.get_facecolor())
plt.close(fig)

# 5. Compile Interactive HTML (Light Default + Dim Mode Toggle, Plain-English Copy)
payload = {"era_all": era_all, "era_b10": era_b10, "seasons": seasons_data}
data_json = json.dumps(payload)

html = f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>How Big Ten Women's Basketball Wins | 2027 BTAA Data Viz Championship</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:ital,wght@0,700;0,800;0,900;1,800&family=JetBrains+Mono:wght@500;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap" rel="stylesheet">
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root, [data-theme="light"] {{
      --bg: #F6F1E7;
      --bg-glow-1: rgba(217, 35, 46, 0.09);
      --bg-glow-2: rgba(245, 183, 0, 0.14);
      --bg-glow-3: rgba(27, 82, 153, 0.08);
      --grid-dot: rgba(18, 20, 23, 0.11);
      --surface: #FFFFFF;
      --surface-alt: #FBF8F2;
      --ink: #121417;
      --muted: #4E5561;
      --border-col: #121417;
      --shadow-col: #121417;
      --crimson: #D9232E;
      --gold: #F5B700;
      --royal: #1B5299;
      --mint: #0E9F6E;
      --ticker-bg: #121417;
      --ticker-fg: #F6F1E7;
      --plot-bg: #FFFFFF;
      --btn-active-bg: #121417;
      --btn-active-fg: #FFFFFF;
    }}

    [data-theme="dim"] {{
      --bg: #161A22;
      --bg-glow-1: rgba(239, 68, 68, 0.14);
      --bg-glow-2: rgba(245, 183, 0, 0.10);
      --bg-glow-3: rgba(56, 189, 248, 0.10);
      --grid-dot: rgba(241, 245, 249, 0.08);
      --surface: #1F2531;
      --surface-alt: #272F3E;
      --ink: #F3F5F8;
      --muted: #A3AEBE;
      --border-col: #3B4659;
      --shadow-col: #0A0D12;
      --crimson: #F0444D;
      --gold: #F5B700;
      --royal: #4EA1F3;
      --mint: #10B981;
      --ticker-bg: #0D1016;
      --ticker-fg: #F3F5F8;
      --plot-bg: #1B212C;
      --btn-active-bg: #F5B700;
      --btn-active-fg: #121417;
    }}

    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      background-color: var(--bg);
      background-image:
        radial-gradient(circle at 8% 10%, var(--bg-glow-1), transparent 34%),
        radial-gradient(circle at 92% 16%, var(--bg-glow-2), transparent 38%),
        radial-gradient(circle at 52% 85%, var(--bg-glow-3), transparent 42%),
        radial-gradient(var(--grid-dot) 1px, transparent 1px);
      background-size: 100% 100%, 100% 100%, 100% 100%, 24px 24px;
      background-attachment: fixed;
      color: var(--ink);
      font-family: "Plus Jakarta Sans", -apple-system, sans-serif;
      line-height: 1.55;
      transition: background-color 0.25s ease, color 0.25s ease;
    }}
    .mono {{ font-family: "JetBrains Mono", monospace; }}

    /* Sticky Topbar */
    .topbar {{
      position: sticky; top: 0; z-index: 60;
      background: var(--bg);
      border-bottom: 2.5px solid var(--border-col);
    }}
    .topbar-inner {{
      max-width: 1240px; margin: 0 auto; padding: 10px 20px;
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
    }}
    .logo-pill {{
      background: var(--crimson); color: #fff;
      font-family: "Barlow Condensed", sans-serif; font-weight: 900; font-size: 16px;
      padding: 4px 13px; border: 2px solid var(--border-col); box-shadow: 2.5px 2.5px 0 var(--shadow-col);
      letter-spacing: 0.06em; text-transform: uppercase;
    }}
    .topbar nav {{ display: flex; flex-wrap: wrap; gap: 18px; }}
    .topbar nav a {{
      color: var(--ink); text-decoration: none; font-weight: 800; font-size: 12.5px;
      text-transform: uppercase; letter-spacing: 0.06em;
      padding-bottom: 2px; border-bottom: 2.5px solid transparent;
    }}
    .topbar nav a:hover {{ border-bottom-color: var(--crimson); }}

    .top-right {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    .yr-switch {{
      display: inline-flex; border: 2px solid var(--border-col);
      box-shadow: 2.5px 2.5px 0 var(--shadow-col); background: var(--surface);
    }}
    .yr-switch button {{
      border: none; background: transparent; color: var(--ink);
      font-family: "JetBrains Mono", monospace; font-size: 11.5px; font-weight: 700;
      padding: 5px 11px; cursor: pointer; border-right: 2px solid var(--border-col);
    }}
    .yr-switch button:last-child {{ border-right: none; }}
    .yr-switch button.active {{ background: var(--gold); color: #121417; }}

    .theme-btn {{
      background: var(--surface); color: var(--ink);
      border: 2px solid var(--border-col); box-shadow: 2.5px 2.5px 0 var(--shadow-col);
      font-family: "JetBrains Mono", monospace; font-size: 11.5px; font-weight: 700;
      padding: 5px 12px; cursor: pointer; text-transform: uppercase;
      transition: transform 0.1s;
    }}
    .theme-btn:hover {{ transform: translate(-1px, -1px); }}

    /* Scoreboard Marquee Ticker */
    .ticker {{
      background: var(--ticker-bg); color: var(--ticker-fg);
      border-bottom: 2.5px solid var(--border-col); overflow: hidden; white-space: nowrap;
      padding: 8px 0; font-family: "JetBrains Mono", monospace; font-size: 12px; font-weight: 700;
    }}
    .ticker-track {{
      display: inline-block; padding-left: 100%;
      animation: marquee 32s linear infinite;
    }}
    .ticker span {{ margin-right: 44px; }}
    .ticker .hi {{ color: var(--gold); }}
    @keyframes marquee {{
      0% {{ transform: translate(0, 0); }}
      100% {{ transform: translate(-100%, 0); }}
    }}

    .wrap {{ max-width: 1240px; margin: 0 auto; padding: 34px 20px 80px; }}

    /* Hero Poster Block */
    .hero {{
      background: var(--surface); border: 2.5px solid var(--border-col);
      box-shadow: 6px 6px 0 var(--shadow-col);
      padding: 38px 36px; margin-bottom: 30px;
      display: grid; grid-template-columns: 1.45fr 1fr; gap: 34px; align-items: center;
      position: relative; overflow: hidden;
    }}
    .hero::before {{
      content: ""; position: absolute; top: 0; left: 0; right: 0; height: 6px;
      background: linear-gradient(90deg, var(--crimson) 0%, var(--gold) 50%, var(--royal) 100%);
    }}
    @media (max-width: 860px) {{ .hero {{ grid-template-columns: 1fr; padding: 28px 22px; }} }}
    .hero-tag {{
      display: inline-block; background: var(--gold); color: #121417; border: 2px solid var(--border-col);
      padding: 4px 11px; font-family: "JetBrains Mono", monospace; font-size: 11px;
      font-weight: 700; text-transform: uppercase; margin-bottom: 14px;
    }}
    h1 {{
      font-family: "Barlow Condensed", sans-serif; font-weight: 900;
      font-size: clamp(3.1rem, 6.4vw, 5.1rem);
      line-height: 0.92; margin: 0; letter-spacing: -0.015em; text-transform: uppercase;
    }}
    h1 .accent {{ color: var(--crimson); font-style: italic; }}
    .hero-copy {{ font-size: 1.04rem; font-weight: 500; color: var(--ink); opacity: 0.9; margin: 0 0 18px; }}
    .hero-pills {{ display: flex; flex-wrap: wrap; gap: 12px; }}
    .stat-chip {{
      background: var(--surface-alt); border: 2px solid var(--border-col);
      box-shadow: 3px 3px 0 var(--shadow-col);
      padding: 11px 14px; flex: 1; min-width: 155px;
    }}
    .stat-chip .k {{ font-family: "JetBrains Mono", monospace; font-size: 10.5px; text-transform: uppercase; color: var(--muted); font-weight: 700; }}
    .stat-chip .v {{ font-family: "Barlow Condensed", sans-serif; font-size: 1.85rem; font-weight: 900; line-height: 1.05; margin-top: 2px; }}

    /* Chapter Panels */
    .panel {{
      background: var(--surface); border: 2.5px solid var(--border-col);
      box-shadow: 6px 6px 0 var(--shadow-col);
      padding: 28px; margin-bottom: 36px;
    }}
    .panel-head {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
      gap: 16px; border-bottom: 2.5px solid var(--border-col); padding-bottom: 16px; margin-bottom: 20px;
    }}
    .act-badge {{
      display: inline-block; background: var(--ink); color: var(--gold);
      font-family: "JetBrains Mono", monospace; font-size: 11px; font-weight: 700;
      padding: 3px 10px; text-transform: uppercase; margin-bottom: 8px;
    }}
    [data-theme="dim"] .act-badge {{ background: var(--gold); color: #121417; }}
    h2 {{
      font-family: "Barlow Condensed", sans-serif; font-weight: 900;
      font-size: clamp(2rem, 3.6vw, 2.9rem); line-height: 0.96; margin: 0;
      text-transform: uppercase; letter-spacing: 0.01em;
    }}
    .sub {{ color: var(--muted); margin: 6px 0 0; font-size: 0.96rem; font-weight: 500; max-width: 720px; }}

    /* Tactile Buttons */
    .btn-row {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
    .tbtn {{
      background: var(--surface-alt); color: var(--ink); border: 2px solid var(--border-col);
      box-shadow: 2.5px 2.5px 0 var(--shadow-col); padding: 7px 14px; cursor: pointer;
      font-family: "JetBrains Mono", monospace; font-size: 11.5px; font-weight: 700;
      text-transform: uppercase; transition: transform 0.1s, box-shadow 0.1s;
    }}
    .tbtn:hover {{ transform: translate(-1px, -1px); box-shadow: 3.5px 3.5px 0 var(--shadow-col); }}
    .tbtn.active {{ background: var(--btn-active-bg); color: var(--btn-active-fg); box-shadow: none; transform: translate(2px, 2px); }}

    /* Filter Chips for Section 2 */
    .filter-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
    .fchip {{
      background: var(--surface-alt); color: var(--ink); border: 2px solid var(--border-col);
      padding: 6px 13px; font-family: "JetBrains Mono", monospace; font-size: 11px; font-weight: 700;
      text-transform: uppercase; cursor: pointer;
    }}
    .fchip.active {{ background: var(--crimson); color: #fff; }}

    /* Section 2 Layout */
    .quad-layout {{ display: grid; grid-template-columns: 1.5fr 0.85fr; gap: 24px; }}
    @media (max-width: 960px) {{ .quad-layout {{ grid-template-columns: 1fr; }} }}
    .plot-box {{ border: 2px solid var(--border-col); background: var(--plot-bg); padding: 8px; }}

    /* Team Summary Card */
    .tcard {{
      background: var(--surface-alt); border: 2.5px solid var(--border-col);
      box-shadow: 4px 4px 0 var(--shadow-col);
      padding: 20px; display: flex; flex-direction: column; justify-content: space-between;
    }}
    .tcard-head {{
      display: flex; align-items: center; gap: 14px;
      border-bottom: 2px solid var(--border-col); padding-bottom: 14px; margin-bottom: 14px;
    }}
    .tcard-head img {{
      width: 58px; height: 58px; object-fit: contain;
      background: #FFFFFF; border: 2px solid var(--border-col); padding: 4px;
    }}
    .tcard-name {{
      font-family: "Barlow Condensed", sans-serif; font-size: 2.15rem; font-weight: 900;
      line-height: 0.92; margin: 0; text-transform: uppercase;
    }}
    .tcard-meta {{ font-family: "JetBrains Mono", monospace; font-size: 11.5px; color: var(--muted); margin-top: 4px; font-weight: 700; }}
    .arch-pill {{
      display: inline-block; background: var(--gold); color: #121417; border: 2px solid var(--border-col);
      font-family: "JetBrains Mono", monospace; font-size: 11px; font-weight: 700;
      padding: 3px 10px; text-transform: uppercase; margin-bottom: 14px;
    }}
    .mini-stats {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 14px; }}
    .ms-box {{ background: var(--surface); border: 2px solid var(--border-col); padding: 8px 10px; }}
    .ms-box .mk {{ font-family: "JetBrains Mono", monospace; font-size: 10px; text-transform: uppercase; color: var(--muted); }}
    .ms-box .mv {{ font-family: "Barlow Condensed", sans-serif; font-size: 1.45rem; font-weight: 800; line-height: 1.1; }}

    /* Game-by-Game Strip */
    .hb-label {{
      display: flex; justify-content: space-between;
      font-family: "JetBrains Mono", monospace; font-size: 10.5px; font-weight: 700;
      text-transform: uppercase; margin-bottom: 6px;
    }}
    .hb-strip {{
      display: flex; align-items: center; gap: 2px; height: 54px;
      background: var(--surface); border: 2px solid var(--border-col); padding: 4px 6px; position: relative;
    }}
    .hb-strip::after {{ content: ""; position: absolute; left: 0; right: 0; top: 50%; height: 1.5px; background: var(--ink); opacity: 0.25; }}
    .hb-slot {{ flex: 1; height: 100%; display: flex; flex-direction: column; justify-content: center; cursor: crosshair; z-index: 1; }}
    .hb-bar {{ width: 100%; }}
    .hb-tip {{ font-family: "JetBrains Mono", monospace; font-size: 11px; font-weight: 700; min-height: 18px; margin-top: 6px; }}

    .cta-btn {{
      margin-top: 14px; width: 100%; padding: 11px;
      background: var(--crimson); color: #fff; border: 2px solid var(--border-col);
      box-shadow: 3px 3px 0 var(--shadow-col); cursor: pointer;
      font-family: "JetBrains Mono", monospace; font-size: 12px; font-weight: 700; text-transform: uppercase;
    }}
    .cta-btn:hover {{ transform: translate(-1px, -1px); box-shadow: 4px 4px 0 var(--shadow-col); }}

    /* Section 3: Team Matchup */
    .vs-strip {{
      display: grid; grid-template-columns: 1fr auto 1fr; gap: 18px; align-items: center;
      background: var(--surface-alt); border: 2px solid var(--border-col); padding: 16px 20px; margin-bottom: 22px;
    }}
    @media (max-width: 720px) {{ .vs-strip {{ grid-template-columns: 1fr; text-align: center; }} }}
    .pick {{ display: flex; align-items: center; gap: 14px; }}
    .pick.right {{ justify-content: flex-end; text-align: right; }}
    .pick img {{ width: 50px; height: 50px; object-fit: contain; background: #FFFFFF; border: 2px solid var(--border-col); padding: 3px; }}
    select.zine-sel {{
      background: var(--surface); color: var(--ink); border: 2px solid var(--border-col);
      box-shadow: 2.5px 2.5px 0 var(--shadow-col);
      font-family: "Barlow Condensed", sans-serif; font-size: 1.4rem; font-weight: 900;
      padding: 4px 12px; cursor: pointer; text-transform: uppercase; letter-spacing: 0.02em;
    }}
    .vs-badge {{
      background: var(--gold); color: #121417; border: 2px solid var(--border-col);
      box-shadow: 2.5px 2.5px 0 var(--shadow-col);
      font-family: "Barlow Condensed", sans-serif; font-weight: 900; font-size: 1.55rem; padding: 4px 16px;
    }}

    .dna-grid {{ display: grid; grid-template-columns: 1fr 1.15fr; gap: 24px; align-items: stretch; }}
    @media (max-width: 900px) {{ .dna-grid {{ grid-template-columns: 1fr; }} }}

    .tug-box {{
      border: 2px solid var(--border-col); background: var(--surface-alt); padding: 20px;
      display: flex; flex-direction: column; justify-content: center; gap: 16px;
    }}
    .tug-row {{ display: flex; flex-direction: column; gap: 5px; }}
    .tug-labels {{
      display: flex; justify-content: space-between; align-items: center;
      font-family: "JetBrains Mono", monospace; font-size: 12px; font-weight: 700;
    }}
    .tug-track {{
      display: grid; grid-template-columns: 1fr 1fr; gap: 4px; height: 22px;
      background: var(--surface); border: 2px solid var(--border-col); padding: 2px;
    }}
    .tug-left {{ display: flex; justify-content: flex-end; }}
    .tug-right {{ display: flex; justify-content: flex-start; }}
    .tug-fill {{ height: 100%; transition: width 0.35s ease; }}

    .note {{ font-family: "JetBrains Mono", monospace; font-size: 11.5px; color: var(--muted); margin-top: 12px; }}
    footer {{
      border-top: 2.5px solid var(--border-col); padding-top: 20px; margin-top: 20px;
      display: flex; flex-wrap: wrap; justify-content: space-between; gap: 12px;
      font-family: "JetBrains Mono", monospace; font-size: 11.5px; color: var(--muted);
    }}
  </style>
</head>
<body>
  <div class="topbar">
    <div class="topbar-inner">
      <div class="logo-pill">#TerpsLoveData · BTAA 2027</div>
      <nav>
        <a href="#sec1">01 Scoring Trends</a>
        <a href="#sec2">02 Team Styles</a>
        <a href="#sec3">03 Team Matchup</a>
        <a href="#sec4">04 Home vs. Away</a>
      </nav>
      <div class="top-right">
        <span class="mono" style="font-size:11px;font-weight:700;">SEASON:</span>
        <div class="yr-switch">
          <button id="yr2024" onclick="setSeason('2024')">2024</button>
          <button id="yr2025" onclick="setSeason('2025')">2025</button>
          <button id="yr2026" class="active" onclick="setSeason('2026')">2026</button>
        </div>
        <button class="theme-btn" id="themeToggle" onclick="toggleTheme()">☾ Dim Mode</button>
      </div>
    </div>
  </div>

  <div class="ticker">
    <div class="ticker-track">
      <span><span class="hi">2026 BIG TEN #1:</span> UCLA 37–1 (+38.7 NET RATING)</span>
      <span><span class="hi">FAST-BREAK LEADERS:</span> OHIO STATE 49.2% OF POINTS FROM FAST BREAKS &amp; TURNOVERS</span>
      <span><span class="hi">MARYLAND TERPS:</span> 24–9 · #3 IN BIG TEN NET RATING (+24.2) · 82.3 PPG</span>
      <span><span class="hi">BIGGEST HOME BOOST:</span> PURDUE +31.4 PT HOME-TO-ROAD SWING</span>
      <span><span class="hi">12-YEAR SHIFT:</span> NCAA 3-POINT ATTEMPT SHARE ROSE FROM 28.6% (2014) TO 34.0% (2026)</span>
    </div>
  </div>

  <div class="wrap">
    <header class="hero">
      <div>
        <div class="hero-tag">2027 BTAA Student Data Viz Championship · University of Maryland</div>
        <h1>How Big Ten Women's Basketball <span class="accent">Wins</span></h1>
      </div>
      <div>
        <p class="hero-copy">
          Over the past decade, college women's basketball shifted heavily toward three-point shooting.
          Inside the 18 team Big Ten, teams now win in four distinct ways; from fast break pressure to
          inside-the-paint dominance and strong home-court play.
        </p>
        <div class="hero-pills">
          <div class="stat-chip">
            <div class="k">3-Point Share (2014→26)</div>
            <div class="v" style="color:var(--royal);">28.6% → 34.0%</div>
          </div>
          <div class="stat-chip">
            <div class="k">Maryland 2026</div>
            <div class="v" style="color:var(--crimson);">#3 Net (+24.2)</div>
          </div>
        </div>
      </div>
    </header>

    <!-- SECTION 1 -->
    <section class="panel" id="sec1">
      <div class="panel-head">
        <div>
          <div class="act-badge">01 · 12-Year Trend</div>
          <h2>More Three-Pointers, Fewer Free Throws (2014–2026)</h2>
          <p class="sub">In 2016, three-point attempts passed free-throw attempts across Division I women's basketball; and the gap has widened every year since.</p>
        </div>
        <div class="btn-row">
          <button class="tbtn active" id="btnAll" onclick="renderEra('all')">All NCAA D1</button>
          <button class="tbtn" id="btnB10" onclick="renderEra('b10')">Big Ten Only</button>
        </div>
      </div>
      <div class="plot-box">
        <div id="eraChart" style="height:350px;"></div>
      </div>
      <div class="note">
        Data Note: 2006–2013 rows in team_box.csv reflect sparse early ESPN logging (10–1,184 team-games/yr). Full D1 trend view starts in 2014 (3,444–12,058 team-games/yr).
      </div>
    </section>

    <!-- SECTION 2 -->
    <section class="panel" id="sec2">
      <div class="panel-head">
        <div>
          <div class="act-badge">02 · Team Styles (<span class="yr-tag">2026</span>)</div>
          <h2>Fast-Break Scoring vs. Inside Scoring</h2>
          <p class="sub">See where each Big Ten team gets its points: close to the basket (inside the paint) or off fast breaks and opponent turnovers. Click any school logo to view its season stats and game-by-game results.</p>
        </div>
      </div>

      <div class="filter-row">
        <button class="fchip active" onclick="setArchFilter('ALL', this)">All 18 Teams</button>
        <button class="fchip" onclick="setArchFilter('All-Around Scorer', this)">All-Around Scorers</button>
        <button class="fchip" onclick="setArchFilter('Fast-Break & Pressure', this)">Fast-Break &amp; Pressure</button>
        <button class="fchip" onclick="setArchFilter('Inside-the-Paint', this)">Inside-the-Paint</button>
        <button class="fchip" onclick="setArchFilter('Outside Shooters', this)">Outside Shooters</button>
      </div>

      <div class="quad-layout">
        <div class="plot-box">
          <div id="quadChart" style="height:520px;"></div>
        </div>
        <aside class="tcard">
          <div>
            <div class="tcard-head">
              <img id="dosLogo" src="" alt="" />
              <div>
                <h3 class="tcard-name" id="dosName">Maryland</h3>
                <div class="tcard-meta" id="dosSub">24–9 · AP #20</div>
              </div>
            </div>
            <div class="arch-pill" id="dosArch">All-Around Scorer</div>
            <div class="mini-stats">
              <div class="ms-box"><div class="mk">Net Rating</div><div class="mv" id="dosNet">+24.2</div></div>
              <div class="ms-box"><div class="mk">Big Ten Rank</div><div class="mv" id="dosNetRank">#3 / 18</div></div>
              <div class="ms-box"><div class="mk">Points / Game</div><div class="mv" id="dosPPG">82.3</div></div>
              <div class="ms-box"><div class="mk">Off / Def Rating</div><div class="mv" id="dosOD">109.9 / 85.7</div></div>
              <div class="ms-box"><div class="mk">Inside Scoring</div><div class="mv" id="dosPaint">47.7%</div></div>
              <div class="ms-box"><div class="mk">Fast-Break + TOV</div><div class="mv" id="dosChaos">43.7%</div></div>
            </div>
            <div>
              <div class="hb-label">
                <span>Game-by-Game Results (Margin)</span>
                <span id="hbCount">33 GP</span>
              </div>
              <div class="hb-strip" id="hbStrip"></div>
              <div class="hb-tip" id="hbTip">Hover any bar to inspect a game</div>
            </div>
          </div>
          <button class="cta-btn" onclick="sendDossierToMatchup()">Compare in Team Matchup ↓</button>
        </aside>
      </div>
    </section>

    <!-- SECTION 3 -->
    <section class="panel" id="sec3">
      <div class="panel-head">
        <div>
          <div class="act-badge">03 · Head-to-Head (<span class="yr-tag">2026</span>)</div>
          <h2>Compare Any Two Big Ten Teams</h2>
          <p class="sub">Pick two schools to compare their strengths across five key categories (scored 0–100 within the Big Ten) and side-by-side stat bars.</p>
        </div>
      </div>

      <div class="vs-strip">
        <div class="pick">
          <img id="logoA" src="" alt="" />
          <div>
            <select class="zine-sel" id="selA" onchange="renderDNA()"></select>
            <div class="mono" style="font-size:11.5px;color:var(--muted);margin-top:4px;" id="metaA"></div>
          </div>
        </div>
        <div class="vs-badge">VS</div>
        <div class="pick right">
          <div>
            <select class="zine-sel" id="selB" onchange="renderDNA()"></select>
            <div class="mono" style="font-size:11.5px;color:var(--muted);margin-top:4px;" id="metaB"></div>
          </div>
          <img id="logoB" src="" alt="" />
        </div>
      </div>

      <div class="dna-grid">
        <div class="plot-box">
          <div id="radarChart" style="height:390px;"></div>
        </div>
        <div class="tug-box" id="tugBars"></div>
      </div>
    </section>

    <!-- SECTION 4 -->
    <section class="panel" id="sec4">
      <div class="panel-head">
        <div>
          <div class="act-badge">04 · Home vs. Away (<span class="yr-tag">2026</span>)</div>
          <h2>The Home-Court Advantage</h2>
          <p class="sub">How much better does each Big Ten team play at home compared to on the road? Switch between average point margin and win percentage.</p>
        </div>
        <div class="btn-row">
          <button class="tbtn active" id="fmDiff" onclick="setFortressMetric('diff')">Avg Margin</button>
          <button class="tbtn" id="fmWin" onclick="setFortressMetric('win')">Win %</button>
          <button class="tbtn active" id="fsSwing" onclick="setFortressSort('swing')">Biggest Gap</button>
          <button class="tbtn" id="fsHome" onclick="setFortressSort('home')">Best at Home</button>
          <button class="tbtn" id="fsAway" onclick="setFortressSort('away')">Best on Road</button>
        </div>
      </div>
      <div class="plot-box">
        <div id="fortressChart" style="height:560px;"></div>
      </div>
    </section>

    <footer>
      <div>SOURCE: 2027 BTAA NCAA WOMEN'S BASKETBALL DATASET (SPORTSDATAVERSE / ESPN). RAW DATA DOWNLOADS DISABLED.</div>
      <div>BUILT FOR THE 2027 BTAA DATA VIZ CHAMPIONSHIP · AI USED FOR UI DESIGN AND COSMETIC STYLING ADJUSTMENTS.</div>
    </footer>
  </div>

  <script>
    const DATA = {data_json};
    let currentSeason = "2026";
    let currentEraScope = "all";
    let inspectedTeam = "Maryland";
    let archFilter = "ALL";
    let fortressMetric = "diff";
    let fortressSort = "swing";
    const plotCfg = {{ responsive: true, displayModeBar: false }};

    function isDim() {{
      return document.documentElement.getAttribute("data-theme") === "dim";
    }}

    function palette() {{
      return isDim()
        ? {{
            bg: "#1B212C",
            polarBg: "#232A38",
            ink: "#F3F5F8",
            muted: "#A3AEBE",
            grid: "#2E3748",
            line: "#94A3B8",
            royal: "#4EA1F3",
            crimson: "#F0444D",
            gold: "#F5B700"
          }}
        : {{
            bg: "#FFFFFF",
            polarBg: "#FBF8F2",
            ink: "#121417",
            muted: "#4E5561",
            grid: "#EAE4D8",
            line: "#121417",
            royal: "#1B5299",
            crimson: "#D9232E",
            gold: "#F5B700"
          }};
    }}

    function toggleTheme() {{
      const next = isDim() ? "light" : "dim";
      document.documentElement.setAttribute("data-theme", next);
      document.getElementById("themeToggle").textContent = next === "dim" ? "☀ Light Mode" : "☾ Dim Mode";
      renderEra(currentEraScope);
      renderQuad();
      renderDNA();
      renderFortress();
    }}

    function median(arr) {{
      const s = [...arr].sort((a, b) => a - b);
      const m = Math.floor(s.length / 2);
      return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
    }}

    function renderEra(scope) {{
      currentEraScope = scope;
      document.getElementById("btnAll").classList.toggle("active", scope === "all");
      document.getElementById("btnB10").classList.toggle("active", scope === "b10");
      const p = palette();
      const rows = scope === "all" ? DATA.era_all : DATA.era_b10;
      const yrs = rows.map(r => r.season);
      const fg3 = rows.map(r => r.fg3_rate);
      const ft = rows.map(r => r.ft_rate);
      const lastYr = yrs[yrs.length - 1];

      Plotly.newPlot("eraChart", [
        {{
          x: yrs, y: fg3, name: "3-Point Attempts", mode: "lines+markers",
          line: {{ color: p.royal, width: 3.5 }},
          marker: {{ size: 8, color: p.royal, line: {{ color: p.ink, width: 1.5 }} }},
          hovertemplate: "<b>%{{x}}</b><br>3-Point Share: %{{y:.1f}}%<extra></extra>"
        }},
        {{
          x: yrs, y: ft, name: "Free-Throw Attempts", mode: "lines+markers",
          line: {{ color: p.crimson, width: 3, dash: "dot" }},
          marker: {{ size: 8, color: p.gold, line: {{ color: p.ink, width: 1.5 }} }},
          hovertemplate: "<b>%{{x}}</b><br>Free-Throw Share: %{{y:.1f}}%<extra></extra>"
        }}
      ], {{
        paper_bgcolor: p.bg, plot_bgcolor: p.bg,
        font: {{ family: "JetBrains Mono, monospace", color: p.ink, size: 11 }},
        showlegend: false,
        margin: {{ t: 24, r: 145, b: 44, l: 56 }},
        xaxis: {{ dtick: 1, showgrid: false, linecolor: p.line, linewidth: 2, range: [2013.6, 2026.5] }},
        yaxis: {{ title: "% OF SHOT ATTEMPTS", gridcolor: p.grid, range: [24, 37], zeroline: false }},
        annotations: [
          {{
            x: lastYr, y: fg3[fg3.length - 1], xanchor: "left", xshift: 10,
            text: `<b>3-POINTERS</b> ${{fg3[fg3.length - 1].toFixed(1)}}%`,
            showarrow: false, font: {{ color: p.royal, size: 11 }}
          }},
          {{
            x: lastYr, y: ft[ft.length - 1], xanchor: "left", xshift: 10,
            text: `<b>FREE THROWS</b> ${{ft[ft.length - 1].toFixed(1)}}%`,
            showarrow: false, font: {{ color: p.crimson, size: 11 }}
          }}
        ]
      }}, plotCfg);
    }}

    function setArchFilter(val, btn) {{
      archFilter = val;
      document.querySelectorAll(".fchip").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderQuad();
    }}

    function renderHeartbeat(teamObj) {{
      const strip = document.getElementById("hbStrip");
      const tip = document.getElementById("hbTip");
      const games = teamObj.heartbeat || [];
      document.getElementById("hbCount").textContent = `${{games.length}} GP`;
      strip.innerHTML = "";
      tip.textContent = "Hover any bar to inspect a game";
      const maxAbs = Math.max(25, ...games.map(g => Math.abs(g.diff)));

      games.forEach(g => {{
        const slot = document.createElement("div");
        slot.className = "hb-slot";
        const bar = document.createElement("div");
        bar.className = "hb-bar";
        const pct = Math.max(8, Math.min(48, (Math.abs(g.diff) / maxAbs) * 48));
        bar.style.height = pct + "%";
        if (g.diff >= 0) {{
          bar.style.background = "#0E9F6E";
          bar.style.marginBottom = pct + "%";
        }} else {{
          bar.style.background = "#D9232E";
          bar.style.marginTop = pct + "%";
        }}
        slot.onmouseenter = () => {{
          const sign = g.diff >= 0 ? "+" : "";
          const wl = g.diff >= 0 ? "WIN" : "LOSS";
          const loc = g.ha === "H" ? "vs" : "@";
          tip.textContent = `${{g.d}} · ${{wl}} (${{sign}}${{g.diff}}) ${{loc}} ${{g.opp}}`;
        }};
        slot.appendChild(bar);
        strip.appendChild(slot);
      }});
    }}

    function updateDossier(teamName) {{
      const rows = DATA.seasons[currentSeason];
      const t = rows.find(r => r.name === teamName) || rows[0];
      inspectedTeam = t.name;
      document.getElementById("dosLogo").src = t.logo;
      document.getElementById("dosName").textContent = t.name;
      document.getElementById("dosSub").textContent = `${{t.record}}${{t.ap_rank ? " · AP #" + t.ap_rank : ""}} · ${{currentSeason}}`;
      document.getElementById("dosArch").textContent = t.archetype;
      document.getElementById("dosNetRank").textContent = `#${{t.net_rank}} / 18`;
      document.getElementById("dosNet").textContent = `${{t.net_rtg >= 0 ? "+" : ""}}${{t.net_rtg.toFixed(1)}}`;
      document.getElementById("dosOD").textContent = `${{t.ortg.toFixed(1)}} / ${{t.drtg.toFixed(1)}}`;
      document.getElementById("dosPPG").textContent = t.ppg.toFixed(1);
      document.getElementById("dosPaint").textContent = `${{t.paint_share.toFixed(1)}}%`;
      document.getElementById("dosChaos").textContent = `${{t.chaos_share.toFixed(1)}}%`;
      renderHeartbeat(t);
    }}

    function sendDossierToMatchup() {{
      document.getElementById("selA").value = inspectedTeam;
      renderDNA();
      document.getElementById("sec3").scrollIntoView({{ behavior: "smooth" }});
    }}

    function populateSelectors() {{
      const rows = DATA.seasons[currentSeason];
      const selA = document.getElementById("selA");
      const selB = document.getElementById("selB");
      const prevA = selA.value || "Maryland";
      const prevB = selB.value || "UCLA";
      selA.innerHTML = ""; selB.innerHTML = "";
      rows.forEach(r => {{
        selA.add(new Option(r.name, r.name));
        selB.add(new Option(r.name, r.name));
      }});
      selA.value = rows.some(r => r.name === prevA) ? prevA : rows[0].name;
      selB.value = rows.some(r => r.name === prevB) ? prevB : rows[1].name;
    }}

    function setSeason(yr) {{
      currentSeason = yr;
      ["2024", "2025", "2026"].forEach(y =>
        document.getElementById("yr" + y).classList.toggle("active", y === yr)
      );
      document.querySelectorAll(".yr-tag").forEach(el => el.textContent = yr);
      populateSelectors();
      updateDossier(inspectedTeam);
      renderQuad();
      renderDNA();
      renderFortress();
    }}

    function renderQuad() {{
      const p = palette();
      const rows = DATA.seasons[currentSeason];
      const medP = median(rows.map(r => r.paint_share));
      const medC = median(rows.map(r => r.chaos_share));
      const minX = Math.min(...rows.map(r => r.paint_share)) - 2.3;
      const maxX = Math.max(...rows.map(r => r.paint_share)) + 2.3;
      const minY = Math.min(...rows.map(r => r.chaos_share)) - 2.8;
      const maxY = Math.max(...rows.map(r => r.chaos_share)) + 2.8;

      const trace = {{
        x: rows.map(r => r.paint_share),
        y: rows.map(r => r.chaos_share),
        text: rows.map(r => r.name),
        customdata: rows.map(r => [r.record, r.net_rtg, r.ppg, r.archetype]),
        mode: "markers",
        marker: {{
          size: 36,
          color: rows.map(r => r.name === inspectedTeam ? "rgba(245,183,0,0.42)" : "rgba(0,0,0,0)"),
          line: {{
            color: rows.map(r => r.name === inspectedTeam ? p.ink : "rgba(0,0,0,0)"),
            width: 2.5
          }}
        }},
        hovertemplate:
          "<b>%{{text}}</b> (%{{customdata[0]}})<br>" +
          "%{{customdata[3]}}<br>" +
          "Inside Scoring: %{{x:.1f}}% | Fast-Break + TOV: %{{y:.1f}}%<br>" +
          "PPG: %{{customdata[2]}} | Net Rating: %{{customdata[1]:+.1f}}<extra></extra>"
      }};

      const logos = rows.map(r => ({{
        source: r.logo, xref: "x", yref: "y",
        x: r.paint_share, y: r.chaos_share,
        sizex: (maxX - minX) * 0.088, sizey: (maxY - minY) * 0.088,
        xanchor: "center", yanchor: "middle", layer: "above",
        opacity: (archFilter === "ALL" || r.archetype === archFilter) ? 1.0 : 0.16
      }}));

      const layout = {{
        paper_bgcolor: p.bg, plot_bgcolor: p.bg,
        font: {{ family: "JetBrains Mono, monospace", color: p.ink, size: 11 }},
        margin: {{ t: 22, r: 22, b: 48, l: 58 }},
        xaxis: {{ title: "INSIDE SCORING (% OF POINTS IN THE PAINT)", range: [minX, maxX], gridcolor: p.grid, zeroline: false }},
        yaxis: {{ title: "FAST-BREAK & TURNOVER POINTS (% OF POINTS)", range: [minY, maxY], gridcolor: p.grid, zeroline: false }},
        images: logos,
        shapes: [
          {{ type: "line", x0: medP, x1: medP, y0: minY, y1: maxY, line: {{ color: p.line, dash: "dash", width: 1.5 }} }},
          {{ type: "line", y0: medC, y1: medC, x0: minX, x1: maxX, line: {{ color: p.line, dash: "dash", width: 1.5 }} }}
        ],
        annotations: [
          {{ x: 0.99, y: 0.99, xref: "paper", yref: "paper", text: "ALL-AROUND SCORERS", showarrow: false, bgcolor: "#F5B700", bordercolor: "#121417", borderwidth: 1.5, borderpad: 4, font: {{ size: 9.5, color: "#121417" }}, xanchor: "right", yanchor: "top" }},
          {{ x: 0.01, y: 0.99, xref: "paper", yref: "paper", text: "FAST-BREAK & PRESSURE", showarrow: false, bgcolor: "#D9232E", bordercolor: "#121417", borderwidth: 1.5, borderpad: 4, font: {{ size: 9.5, color: "#FFFFFF" }}, xanchor: "left", yanchor: "top" }},
          {{ x: 0.99, y: 0.01, xref: "paper", yref: "paper", text: "INSIDE-THE-PAINT", showarrow: false, bgcolor: "#1B5299", bordercolor: "#121417", borderwidth: 1.5, borderpad: 4, font: {{ size: 9.5, color: "#FFFFFF" }}, xanchor: "right", yanchor: "bottom" }},
          {{ x: 0.01, y: 0.01, xref: "paper", yref: "paper", text: "OUTSIDE SHOOTERS", showarrow: false, bgcolor: p.polarBg, bordercolor: p.line, borderwidth: 1.5, borderpad: 4, font: {{ size: 9.5, color: p.ink }}, xanchor: "left", yanchor: "bottom" }}
        ]
      }};

      Plotly.newPlot("quadChart", [trace], layout, plotCfg).then(gd => {{
        gd.on("plotly_click", ev => {{
          updateDossier(ev.points[0].text);
          renderQuad();
        }});
      }});
    }}

    function renderDNA() {{
      const p = palette();
      const rows = DATA.seasons[currentSeason];
      const A = rows.find(r => r.name === document.getElementById("selA").value) || rows[0];
      const B = rows.find(r => r.name === document.getElementById("selB").value) || rows[1];

      document.getElementById("logoA").src = A.logo;
      document.getElementById("logoB").src = B.logo;
      document.getElementById("metaA").textContent = `${{A.record}} · NET ${{A.net_rtg >= 0 ? "+" : ""}}${{A.net_rtg.toFixed(1)}}`;
      document.getElementById("metaB").textContent = `${{B.record}} · NET ${{B.net_rtg >= 0 ? "+" : ""}}${{B.net_rtg.toFixed(1)}}`;

      const colA = A.color;
      const colB = B.color === A.color ? p.royal : B.color;
      const cats = ["INSIDE SCORING", "FAST BREAK & TOV", "3-POINT VOLUME", "DEFENSE", "WIN RATE", "INSIDE SCORING"];

      Plotly.newPlot("radarChart", [
        {{
          type: "scatterpolar", r: [...A.dna, A.dna[0]], theta: cats,
          fill: "toself", name: A.name,
          line: {{ color: colA, width: 3 }}, fillcolor: colA + "44"
        }},
        {{
          type: "scatterpolar", r: [...B.dna, B.dna[0]], theta: cats,
          fill: "toself", name: B.name,
          line: {{ color: colB, width: 3, dash: "dot" }}, fillcolor: colB + "33"
        }}
      ], {{
        paper_bgcolor: p.bg,
        font: {{ family: "JetBrains Mono, monospace", color: p.ink, size: 10.5 }},
        polar: {{
          bgcolor: p.polarBg,
          radialaxis: {{ visible: true, range: [0, 105], showticklabels: false, gridcolor: p.grid }},
          angularaxis: {{ gridcolor: p.grid, linecolor: p.line, linewidth: 1.5 }}
        }},
        margin: {{ t: 32, r: 46, b: 36, l: 46 }},
        legend: {{ orientation: "h", y: -0.08 }}
      }}, plotCfg);

      const specs = [
        {{ label: "POINTS PER GAME", a: A.ppg, b: B.ppg, max: 95, fmt: v => v.toFixed(1) }},
        {{ label: "OFFENSIVE RATING", a: A.ortg, b: B.ortg, max: 130, fmt: v => v.toFixed(1) }},
        {{ label: "POINTS IN THE PAINT / G", a: A.paint_pts, b: B.paint_pts, max: 50, fmt: v => v.toFixed(1) }},
        {{ label: "FAST-BREAK & TOV SHARE", a: A.chaos_share, b: B.chaos_share, max: 55, fmt: v => v.toFixed(1) + "%" }},
        {{ label: "3-POINT ATTEMPT SHARE", a: A.fg3_rate, b: B.fg3_rate, max: 45, fmt: v => v.toFixed(1) + "%" }}
      ];
      const tug = document.getElementById("tugBars");
      tug.innerHTML = specs.map(s => {{
        const wA = Math.min(100, Math.max(8, (s.a / s.max) * 100));
        const wB = Math.min(100, Math.max(8, (s.b / s.max) * 100));
        return `
          <div class="tug-row">
            <div class="tug-labels">
              <span style="color:${{colA}}">${{s.fmt(s.a)}}</span>
              <span>${{s.label}}</span>
              <span style="color:${{colB}}">${{s.fmt(s.b)}}</span>
            </div>
            <div class="tug-track">
              <div class="tug-left"><div class="tug-fill" style="width:${{wA}}%;background:${{colA}};"></div></div>
              <div class="tug-right"><div class="tug-fill" style="width:${{wB}}%;background:${{colB}};"></div></div>
            </div>
          </div>
        `;
      }}).join("");
    }}

    function setFortressMetric(m) {{
      fortressMetric = m;
      document.getElementById("fmDiff").classList.toggle("active", m === "diff");
      document.getElementById("fmWin").classList.toggle("active", m === "win");
      renderFortress();
    }}

    function setFortressSort(s) {{
      fortressSort = s;
      document.getElementById("fsSwing").classList.toggle("active", s === "swing");
      document.getElementById("fsHome").classList.toggle("active", s === "home");
      document.getElementById("fsAway").classList.toggle("active", s === "away");
      renderFortress();
    }}

    function renderFortress() {{
      const p = palette();
      const isDiff = fortressMetric === "diff";
      const hKey = isDiff ? "home_diff" : "home_win";
      const aKey = isDiff ? "away_diff" : "away_win";
      const sKey = isDiff ? "diff_swing" : "win_swing";

      const rows = [...DATA.seasons[currentSeason]].sort((x, y) => {{
        if (fortressSort === "home") return x[hKey] - y[hKey];
        if (fortressSort === "away") return x[aKey] - y[aKey];
        return x[sKey] - y[sKey];
      }});

      const names = rows.map(r => r.name);
      const shapes = rows.map(r => ({{
        type: "line", x0: r[aKey], x1: r[hKey], y0: r.name, y1: r.name,
        line: {{ color: r.name === "Maryland" ? p.crimson : p.line, width: r.name === "Maryland" ? 3.5 : 2 }}
      }}));

      Plotly.newPlot("fortressChart", [
        {{
          x: rows.map(r => r[aKey]), y: names, mode: "markers", name: "Away",
          marker: {{ size: 12, color: p.bg, line: {{ color: p.royal, width: 2.8 }} }},
          hovertemplate: "<b>%{{y}} (Away)</b><br>" + (isDiff ? "Avg Margin: %{{x:+.1f}} pts" : "Win Rate: %{{x:.1f}}%") + "<extra></extra>"
        }},
        {{
          x: rows.map(r => r[hKey]), y: names, mode: "markers+text", name: "Home",
          marker: {{ size: 13, color: p.crimson, line: {{ color: p.ink, width: 1.6 }} }},
          text: rows.map(r => `  Δ ${{r[sKey] >= 0 ? "+" : ""}}${{r[sKey].toFixed(1)}}${{isDiff ? "" : "%"}}`),
          textposition: "middle right",
          textfont: {{ size: 10.5, color: p.ink }},
          hovertemplate: "<b>%{{y}} (Home)</b><br>" + (isDiff ? "Avg Margin: %{{x:+.1f}} pts" : "Win Rate: %{{x:.1f}}%") + "<extra></extra>"
        }}
      ], {{
        paper_bgcolor: p.bg, plot_bgcolor: p.bg,
        font: {{ family: "JetBrains Mono, monospace", color: p.ink, size: 11 }},
        showlegend: true,
        legend: {{ orientation: "h", y: 1.07 }},
        margin: {{ t: 24, r: 80, b: 44, l: 118 }},
        shapes: shapes,
        xaxis: {{
          title: isDiff ? "AVERAGE SCORING MARGIN (PTS)" : "WIN PERCENTAGE (%)",
          gridcolor: p.grid,
          zeroline: isDiff, zerolinecolor: p.line, zerolinewidth: 1.5,
          range: isDiff ? [-26, 40] : [0, 114]
        }},
        yaxis: {{ showgrid: false }}
      }}, plotCfg);
    }}

    renderEra("all");
    setSeason("2026");
  </script>
</body>
</html>
"""

out_path = BASE_DIR / "index.html"
with open(out_path, "w", encoding="utf-8") as f:
    f.write(html)

# 6. Auto-Generate GitHub README.md (Plain English + Minimal Cosmetic AI Note)
readme = """# 🏀 How Big Ten Women's Basketball Wins

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Launch%20Interactive%20Dashboard-GitHub%20Pages-D9232E?style=for-the-badge&logo=github)](https://laflamex07.github.io/btaa-2027-wbb-dna/)
![Event](https://img.shields.io/badge/2027%20BTAA-Data%20Viz%20Championship-F5B700?style=for-the-badge)
![University](https://img.shields.io/badge/University%20of%20Maryland-%23TerpsLoveData-121417?style=for-the-badge)

## About This Project

**How Big Ten Women's Basketball Wins** is an interactive visual story exploring how college women's basketball has changed over the past decade—and how the 18 teams in the Big Ten win games in very different ways.

Starting with a 12-year look at Division I shot selection (2014–2026), where three-point attempts climbed from 28.6% to 34.0% while free-throw attempts declined, the dashboard zooms into the Big Ten by comparing **Fast-Break & Turnover Scoring** against **Inside-the-Paint Scoring**. Clicking any school logo opens its season profile and game-by-game margin strip. Visitors can also compare any two Big Ten teams head-to-head across five core categories and see how strongly home-court advantage swings scoring margins across all 18 arenas.

---

## Visual Preview

![How Big Ten Women's Basketball Wins Preview](assets/preview_dashboard.png)

*(Click the **Launch Interactive Dashboard** badge above to switch between Light and Dim modes, toggle 2024–2026 seasons, filter team styles, and compare any two Big Ten schools.)*

---

## What's Inside
1. **01 · 12-Year Trend (2014–2026):** Tracks Division I vs. Big Ten three-point attempt share overtaking free-throw attempt share.
2. **02 · Team Styles:** Maps all 18 Big Ten teams by inside-the-paint scoring vs. fast-break & turnover scoring, with clickable school logos and game-by-game margin bars.
3. **03 · Head-to-Head Matchup:** Compares any two Big Ten teams across five normalized categories (*Inside Scoring, Fast Break & TOV, 3-Point Volume, Defense, Win Rate*) with side-by-side stat bars.
4. **04 · Home vs. Away:** Shows each team's home-court advantage in average scoring margin and win percentage.

---

## Data Source
* **Source:** Official 2027 BTAA NCAA Women's Basketball Dataset (SportsDataverse / ESPN `team_box.csv`, `teams.csv`, `rankings.csv`). Raw data files are excluded from this repository in compliance with BTAA guidelines.
* **Note:** AI was used only for minor cosmetic styling adjustments.
"""

readme_path = BASE_DIR / "README.md"
with open(readme_path, "w", encoding="utf-8") as f:
    f.write(readme)

print(f"Generated:\n - {out_path}\n - {preview_path}\n - {readme_path}")