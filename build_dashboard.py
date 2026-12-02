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

# 2. Act I: Era Trends (2014-2026 full D1 coverage)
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

# 3. Acts II, III, IV: Big Ten Style DNA, Game Heartbeat, & Home/Away Splits (2024-2026)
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

    heartbeat_map = {}
    for tid, grp in sub.sort_values("game_date").groupby("team_id"):
        heartbeat_map[int(tid)] = [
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
        color = "#" + str(meta.get("color", "111111")).lstrip("#")
        if color.lower() in ["#ffffff", "#f5f5f5"]:
            color = "#111111"
        if meta.get("short_name") == "Maryland":
            color = "#E03A3E"

        if r["paint_share"] >= med_p and r["chaos_share"] >= med_c:
            archetype = "Two-Way Juggernaut"
        elif r["paint_share"] < med_p and r["chaos_share"] >= med_c:
            archetype = "Full-Court Frenzy"
        elif r["paint_share"] >= med_p and r["chaos_share"] < med_c:
            archetype = "Half-Court Bully"
        else:
            archetype = "Perimeter / Tempo"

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
            "heartbeat": heartbeat_map.get(tid, []),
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
fig.patch.set_facecolor("#FBF8F1")

ax1.set_facecolor("#FFFFFF")
med_p26 = df26["paint_share"].median()
med_c26 = df26["chaos_share"].median()
ax1.axvline(med_p26, color="#111111", linestyle="--", linewidth=1.2, alpha=0.6)
ax1.axhline(med_c26, color="#111111", linestyle="--", linewidth=1.2, alpha=0.6)

for _, r in df26.iterrows():
    c = "#E03A3E" if r["name"] == "Maryland" else ("#1D5B9B" if r["name"] == "UCLA" else ("#F4B400" if r["name"] == "Ohio State" else "#111111"))
    sz = max(75, r["win_pct"] * 3.0)
    ax1.scatter(r["paint_share"], r["chaos_share"], s=sz, color=c, edgecolors="#111111", linewidth=1.6, zorder=4)
    dx = -0.95 if r["abbr"] == "UCLA" else 0.28
    dy = 0.45 if r["abbr"] != "WASH" else -0.85
    ax1.text(r["paint_share"] + dx, r["chaos_share"] + dy, r["abbr"], fontsize=8.5, fontweight="bold", color="#111111", zorder=5)

ax1.set_xlim(df26["paint_share"].min() - 1.2, df26["paint_share"].max() + 1.4)
ax1.set_ylim(df26["chaos_share"].min() - 1.6, df26["chaos_share"].max() + 1.6)
ax1.set_title("2026 BIG TEN: HYPE (CHAOS) vs. PAINT CONTROL", fontsize=11.5, fontweight="bold", color="#111111", pad=10)
ax1.set_xlabel("Paint Scoring Share (% of Total Points)", fontsize=9.5, fontweight="bold")
ax1.set_ylabel("Chaos Share: Fast Break + Turnover Pts (%)", fontsize=9.5, fontweight="bold")
for sp in ax1.spines.values():
    sp.set_linewidth(2)
    sp.set_color("#111111")
ax1.grid(True, linestyle=":", alpha=0.45, color="#999999")

df_f = df26.sort_values("diff_swing", ascending=True)
ax2.set_facecolor("#FFFFFF")
ax2.axvline(0, color="#111111", linewidth=1.3)
for _, r in df_f.iterrows():
    lc = "#E03A3E" if r["name"] == "Maryland" else "#555555"
    lw = 3.0 if r["name"] == "Maryland" else 1.8
    ax2.plot([r["away_diff"], r["home_diff"]], [r["name"], r["name"]], color=lc, linewidth=lw, zorder=2)

ax2.scatter(df_f["away_diff"], df_f["name"], s=65, color="#FBF8F1", edgecolors="#1D5B9B", linewidth=2.2, label="Away Margin", zorder=4)
ax2.scatter(df_f["home_diff"], df_f["name"], s=75, color="#E03A3E", edgecolors="#111111", linewidth=1.4, label="Home Margin", zorder=5)
ax2.set_title("HOME-COURT FORTRESS (AVG MARGIN SWING)", fontsize=11.5, fontweight="bold", color="#111111", pad=10)
ax2.set_xlabel("Average Scoring Margin (Points)", fontsize=9.5, fontweight="bold")
ax2.legend(loc="lower right", frameon=True, facecolor="#FBF8F1", edgecolor="#111111", fontsize=8.5)
for sp in ax2.spines.values():
    sp.set_linewidth(2)
    sp.set_color("#111111")
ax2.grid(True, axis="x", linestyle=":", alpha=0.45, color="#999999")

fig.suptitle("THE DNA OF BIG TEN WOMEN'S BASKETBALL · 2027 BTAA DATA VIZ CHAMPIONSHIP", fontsize=14, fontweight="bold", color="#111111", y=0.98)
plt.tight_layout(rect=[0, 0.01, 1, 0.93])
preview_path = ASSETS_DIR / "preview_dashboard.png"
plt.savefig(preview_path, dpi=180, facecolor=fig.get_facecolor())
plt.close(fig)

# 5. Compile Neo-Brutalist Sports-Zine Interactive HTML
payload = {"era_all": era_all, "era_b10": era_b10, "seasons": seasons_data}
data_json = json.dumps(payload)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>The DNA of Big Ten Hoops | 2027 BTAA Data Viz Championship</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Space+Grotesk:wght@400;500;700&family=Syne:wght@700;800&display=swap" rel="stylesheet">
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: #FBF8F1;
      --surface: #FFFFFF;
      --ink: #111111;
      --muted: #525252;
      --crimson: #E03A3E;
      --gold: #F4B400;
      --royal: #1D5B9B;
      --mint: #10B981;
      --border: 2.5px solid #111111;
      --shadow: 5px 5px 0px #111111;
      --shadow-sm: 3px 3px 0px #111111;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      background-color: var(--bg);
      background-image: radial-gradient(#DED7C8 1px, transparent 1px);
      background-size: 22px 22px;
      color: var(--ink);
      font-family: "Space Grotesk", -apple-system, sans-serif;
      line-height: 1.5;
    }}
    .mono {{ font-family: "JetBrains Mono", monospace; }}
    .syne {{ font-family: "Syne", sans-serif; }}

    /* Sticky Zine Nav */
    .topbar {{
      position: sticky; top: 0; z-index: 60;
      background: var(--bg);
      border-bottom: var(--border);
    }}
    .topbar-inner {{
      max-width: 1240px; margin: 0 auto; padding: 10px 20px;
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
    }}
    .logo-pill {{
      background: var(--crimson); color: #fff; font-weight: 800; font-size: 12px;
      padding: 5px 12px; border: 2px solid var(--ink); box-shadow: 2px 2px 0 var(--ink);
      letter-spacing: 0.06em; text-transform: uppercase;
    }}
    .topbar nav {{ display: flex; flex-wrap: wrap; gap: 16px; }}
    .topbar nav a {{
      color: var(--ink); text-decoration: none; font-weight: 700; font-size: 12.5px;
      text-transform: uppercase; letter-spacing: 0.05em;
      padding-bottom: 2px; border-bottom: 2px solid transparent;
    }}
    .topbar nav a:hover {{ border-bottom-color: var(--crimson); }}

    .yr-switch {{ display: inline-flex; border: 2px solid var(--ink); box-shadow: 2px 2px 0 var(--ink); background: #fff; }}
    .yr-switch button {{
      border: none; background: transparent; color: var(--ink);
      font-family: "JetBrains Mono", monospace; font-size: 11.5px; font-weight: 700;
      padding: 5px 11px; cursor: pointer; border-right: 2px solid var(--ink);
    }}
    .yr-switch button:last-child {{ border-right: none; }}
    .yr-switch button.active {{ background: var(--gold); }}

    /* Scoreboard Marquee Ticker */
    .ticker {{
      background: var(--ink); color: var(--bg);
      border-bottom: var(--border); overflow: hidden; white-space: nowrap;
      padding: 7px 0; font-family: "JetBrains Mono", monospace; font-size: 12px; font-weight: 700;
    }}
    .ticker-track {{
      display: inline-block; padding-left: 100%;
      animation: marquee 32s linear infinite;
    }}
    .ticker span {{ margin-right: 42px; }}
    .ticker .hi {{ color: var(--gold); }}
    @keyframes marquee {{
      0% {{ transform: translate(0, 0); }}
      100% {{ transform: translate(-100%, 0); }}
    }}

    .wrap {{ max-width: 1240px; margin: 0 auto; padding: 34px 20px 80px; }}

    /* Hero Poster Block */
    .hero {{
      background: var(--surface); border: var(--border); box-shadow: var(--shadow);
      padding: 36px 34px; margin-bottom: 28px;
      display: grid; grid-template-columns: 1.45fr 1fr; gap: 32px; align-items: center;
      position: relative;
    }}
    @media (max-width: 860px) {{ .hero {{ grid-template-columns: 1fr; padding: 26px 22px; }} }}
    .hero-tag {{
      display: inline-block; background: var(--gold); border: 2px solid var(--ink);
      padding: 4px 10px; font-family: "JetBrains Mono", monospace; font-size: 11px;
      font-weight: 700; text-transform: uppercase; margin-bottom: 14px;
    }}
    h1 {{
      font-family: "Syne", sans-serif; font-weight: 800;
      font-size: clamp(2.4rem, 5.2vw, 4.2rem);
      line-height: 0.96; margin: 0; letter-spacing: -0.03em; text-transform: uppercase;
    }}
    h1 .accent {{ color: var(--crimson); }}
    .hero-copy {{ font-size: 1.04rem; color: #262626; margin: 0 0 18px; }}
    .hero-pills {{ display: flex; flex-wrap: wrap; gap: 10px; }}
    .stat-chip {{
      background: var(--bg); border: 2px solid var(--ink); box-shadow: var(--shadow-sm);
      padding: 10px 14px; flex: 1; min-width: 150px;
    }}
    .stat-chip .k {{ font-family: "JetBrains Mono", monospace; font-size: 10.5px; text-transform: uppercase; color: var(--muted); }}
    .stat-chip .v {{ font-family: "Syne", sans-serif; font-size: 1.35rem; font-weight: 800; margin-top: 2px; }}

    /* Chapter Cards */
    .panel {{
      background: var(--surface); border: var(--border); box-shadow: var(--shadow);
      padding: 28px; margin-bottom: 34px;
    }}
    .panel-head {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
      gap: 16px; border-bottom: 2px solid var(--ink); padding-bottom: 16px; margin-bottom: 20px;
    }}
    .act-badge {{
      display: inline-block; background: var(--ink); color: var(--gold);
      font-family: "JetBrains Mono", monospace; font-size: 11px; font-weight: 700;
      padding: 3px 9px; text-transform: uppercase; margin-bottom: 8px;
    }}
    h2 {{
      font-family: "Syne", sans-serif; font-weight: 800;
      font-size: clamp(1.5rem, 2.8vw, 2.2rem); margin: 0; text-transform: uppercase; letter-spacing: -0.02em;
    }}
    .sub {{ color: var(--muted); margin: 6px 0 0; font-size: 0.95rem; max-width: 680px; }}

    /* Tactile Buttons */
    .btn-row {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
    .tbtn {{
      background: var(--bg); color: var(--ink); border: 2px solid var(--ink);
      box-shadow: 2px 2px 0 var(--ink); padding: 7px 14px; cursor: pointer;
      font-family: "JetBrains Mono", monospace; font-size: 11.5px; font-weight: 700;
      text-transform: uppercase; transition: transform 0.1s, box-shadow 0.1s;
    }}
    .tbtn:hover {{ transform: translate(-1px, -1px); box-shadow: 3px 3px 0 var(--ink); }}
    .tbtn.active {{ background: var(--ink); color: #fff; box-shadow: none; transform: translate(2px, 2px); }}

    /* Filter Chips for Act II */
    .filter-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
    .fchip {{
      background: var(--bg); border: 2px solid var(--ink); padding: 5px 12px;
      font-family: "JetBrains Mono", monospace; font-size: 11px; font-weight: 700;
      text-transform: uppercase; cursor: pointer;
    }}
    .fchip.active {{ background: var(--crimson); color: #fff; }}

    /* Act II Layout */
    .quad-layout {{ display: grid; grid-template-columns: 1.5fr 0.85fr; gap: 24px; }}
    @media (max-width: 960px) {{ .quad-layout {{ grid-template-columns: 1fr; }} }}
    .plot-box {{ border: 2px solid var(--ink); background: #fff; padding: 8px; }}

    /* Trading Card Dossier */
    .tcard {{
      background: var(--bg); border: var(--border); box-shadow: var(--shadow-sm);
      padding: 20px; display: flex; flex-direction: column; justify-content: space-between;
    }}
    .tcard-head {{
      display: flex; align-items: center; gap: 14px;
      border-bottom: 2px solid var(--ink); padding-bottom: 14px; margin-bottom: 14px;
    }}
    .tcard-head img {{
      width: 56px; height: 56px; object-fit: contain;
      background: #fff; border: 2px solid var(--ink); padding: 4px;
    }}
    .tcard-name {{ font-family: "Syne", sans-serif; font-size: 1.55rem; font-weight: 800; line-height: 1; margin: 0; text-transform: uppercase; }}
    .tcard-meta {{ font-family: "JetBrains Mono", monospace; font-size: 11.5px; color: var(--muted); margin-top: 4px; }}
    .arch-pill {{
      display: inline-block; background: var(--gold); border: 2px solid var(--ink);
      font-family: "JetBrains Mono", monospace; font-size: 11px; font-weight: 700;
      padding: 3px 9px; text-transform: uppercase; margin-bottom: 14px;
    }}
    .mini-stats {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 14px; }}
    .ms-box {{ background: #fff; border: 2px solid var(--ink); padding: 8px 10px; }}
    .ms-box .mk {{ font-family: "JetBrains Mono", monospace; font-size: 10px; text-transform: uppercase; color: var(--muted); }}
    .ms-box .mv {{ font-family: "JetBrains Mono", monospace; font-size: 1.05rem; font-weight: 700; }}

    /* Heartbeat Strip */
    .hb-label {{
      display: flex; justify-content: space-between;
      font-family: "JetBrains Mono", monospace; font-size: 10.5px; font-weight: 700;
      text-transform: uppercase; margin-bottom: 6px;
    }}
    .hb-strip {{
      display: flex; align-items: center; gap: 2px; height: 54px;
      background: #fff; border: 2px solid var(--ink); padding: 4px 6px; position: relative;
    }}
    .hb-strip::after {{ content: ""; position: absolute; left: 0; right: 0; top: 50%; height: 1.5px; background: #111; opacity: 0.25; }}
    .hb-slot {{ flex: 1; height: 100%; display: flex; flex-direction: column; justify-content: center; cursor: crosshair; z-index: 1; }}
    .hb-bar {{ width: 100%; }}
    .hb-tip {{ font-family: "JetBrains Mono", monospace; font-size: 11px; font-weight: 700; min-height: 18px; margin-top: 6px; }}

    .cta-btn {{
      margin-top: 14px; width: 100%; padding: 11px;
      background: var(--crimson); color: #fff; border: 2px solid var(--ink);
      box-shadow: 3px 3px 0 var(--ink); cursor: pointer;
      font-family: "JetBrains Mono", monospace; font-size: 12px; font-weight: 700; text-transform: uppercase;
    }}
    .cta-btn:hover {{ transform: translate(-1px, -1px); box-shadow: 4px 4px 0 var(--ink); }}

    /* Act III: Tale of the Tape + Tug-of-War Bars */
    .vs-strip {{
      display: grid; grid-template-columns: 1fr auto 1fr; gap: 18px; align-items: center;
      background: var(--bg); border: 2px solid var(--ink); padding: 16px 20px; margin-bottom: 22px;
    }}
    @media (max-width: 720px) {{ .vs-strip {{ grid-template-columns: 1fr; text-align: center; }} }}
    .pick {{ display: flex; align-items: center; gap: 14px; }}
    .pick.right {{ justify-content: flex-end; text-align: right; }}
    .pick img {{ width: 48px; height: 48px; object-fit: contain; background: #fff; border: 2px solid var(--ink); padding: 3px; }}
    select.zine-sel {{
      background: #fff; border: 2px solid var(--ink); box-shadow: 2px 2px 0 var(--ink);
      font-family: "Syne", sans-serif; font-size: 1.05rem; font-weight: 800;
      padding: 6px 12px; cursor: pointer; text-transform: uppercase;
    }}
    .vs-badge {{
      background: var(--gold); border: 2px solid var(--ink); box-shadow: 2px 2px 0 var(--ink);
      font-family: "Syne", sans-serif; font-weight: 800; font-size: 1.2rem; padding: 6px 14px;
    }}

    .dna-grid {{ display: grid; grid-template-columns: 1fr 1.15fr; gap: 24px; align-items: stretch; }}
    @media (max-width: 900px) {{ .dna-grid {{ grid-template-columns: 1fr; }} }}

    .tug-box {{
      border: 2px solid var(--ink); background: var(--bg); padding: 20px;
      display: flex; flex-direction: column; justify-content: center; gap: 16px;
    }}
    .tug-row {{ display: flex; flex-direction: column; gap: 5px; }}
    .tug-labels {{
      display: flex; justify-content: space-between; align-items: center;
      font-family: "JetBrains Mono", monospace; font-size: 12px; font-weight: 700;
    }}
    .tug-track {{
      display: grid; grid-template-columns: 1fr 1fr; gap: 4px; height: 22px;
      background: #fff; border: 2px solid var(--ink); padding: 2px;
    }}
    .tug-left {{ display: flex; justify-content: flex-end; }}
    .tug-right {{ display: flex; justify-content: flex-start; }}
    .tug-fill {{ height: 100%; transition: width 0.35s ease; }}

    .note {{ font-family: "JetBrains Mono", monospace; font-size: 11.5px; color: var(--muted); margin-top: 12px; }}
    footer {{
      border-top: var(--border); padding-top: 20px; margin-top: 20px;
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
        <a href="#act1">01 Shot Diet</a>
        <a href="#act2">02 Style Map</a>
        <a href="#act3">03 DNA Matchup</a>
        <a href="#act4">04 Home Fortress</a>
      </nav>
      <div style="display:flex;align-items:center;gap:8px;">
        <span class="mono" style="font-size:11px;font-weight:700;">SEASON:</span>
        <div class="yr-switch">
          <button id="yr2024" onclick="setSeason('2024')">2024</button>
          <button id="yr2025" onclick="setSeason('2025')">2025</button>
          <button id="yr2026" class="active" onclick="setSeason('2026')">2026</button>
        </div>
      </div>
    </div>
  </div>

  <div class="ticker">
    <div class="ticker-track">
      <span><span class="hi">2026 BIG TEN #1:</span> UCLA 37–1 (+38.7 NET RTG)</span>
      <span><span class="hi">CHAOS KINGS:</span> OHIO STATE 49.2% FAST BREAK + TURNOVER PTS</span>
      <span><span class="hi">TERPS SPOTLIGHT:</span> MARYLAND 24–9 · #3 NET RTG (+24.2) · 82.3 PPG</span>
      <span><span class="hi">BIGGEST HOME SWING:</span> PURDUE +31.4 PT HOME-TO-ROAD GAP</span>
      <span><span class="hi">20-YEAR SHIFT:</span> NCAA 3PA RATE JUMPED FROM 28.6% (2014) TO 34.0% (2026)</span>
    </div>
  </div>

  <div class="wrap">
    <header class="hero">
      <div>
        <div class="hero-tag">2027 BTAA Student Data Viz Championship · UMD</div>
        <h1>The <span class="accent">DNA</span> of Big Ten Hoops</h1>
      </div>
      <div>
        <p class="hero-copy">
          NCAA women's basketball traded free throws for threes over the last decade—and inside the
          18-team Big Ten, winning now splits into four unmistakable tactical identities.
        </p>
        <div class="hero-pills">
          <div class="stat-chip">
            <div class="k">3PA Rate (2014→26)</div>
            <div class="v" style="color:var(--royal);">28.6% → 34.0%</div>
          </div>
          <div class="stat-chip">
            <div class="k">Maryland 2026</div>
            <div class="v" style="color:var(--crimson);">#3 Net (+24.2)</div>
          </div>
        </div>
      </div>
    </header>

    <!-- ACT I -->
    <section class="panel" id="act1">
      <div class="panel-head">
        <div>
          <div class="act-badge">Act 01 · Macro Evolution</div>
          <h2>The Modern Shot Diet (2014–2026)</h2>
          <p class="sub">In 2016, three-point attempt rate overtook free-throw attempt rate across D1 women's basketball—and kept climbing.</p>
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
        Data Note: 2006–2013 rows in team_box.csv reflect sparse early ESPN coverage (10–1,184 team-games/yr). Full D1 trend view starts in 2014 (3,444–12,058 team-games/yr).
      </div>
    </section>

    <!-- ACT II -->
    <section class="panel" id="act2">
      <div class="panel-head">
        <div>
          <div class="act-badge">Act 02 · Interactive Style Map (<span class="yr-tag">2026</span>)</div>
          <h2>Hype (Chaos) vs. Paint Control</h2>
          <p class="sub">Filter by play-style zone or click any school logo to flip its trading card and inspect its game-by-game season heartbeat.</p>
        </div>
      </div>

      <div class="filter-row">
        <button class="fchip active" onclick="setArchFilter('ALL', this)">All 18 Teams</button>
        <button class="fchip" onclick="setArchFilter('Two-Way Juggernaut', this)">Two-Way Juggernauts</button>
        <button class="fchip" onclick="setArchFilter('Full-Court Frenzy', this)">Full-Court Frenzy</button>
        <button class="fchip" onclick="setArchFilter('Half-Court Bully', this)">Half-Court Bullies</button>
        <button class="fchip" onclick="setArchFilter('Perimeter / Tempo', this)">Perimeter / Tempo</button>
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
            <div class="arch-pill" id="dosArch">Two-Way Juggernaut</div>
            <div class="mini-stats">
              <div class="ms-box"><div class="mk">Net Rating</div><div class="mv" id="dosNet">+24.2</div></div>
              <div class="ms-box"><div class="mk">Big Ten Rank</div><div class="mv" id="dosNetRank">#3 / 18</div></div>
              <div class="ms-box"><div class="mk">Points / Game</div><div class="mv" id="dosPPG">82.3</div></div>
              <div class="ms-box"><div class="mk">ORtg / DRtg</div><div class="mv" id="dosOD">109.9 / 85.7</div></div>
              <div class="ms-box"><div class="mk">Paint Share</div><div class="mv" id="dosPaint">47.7%</div></div>
              <div class="ms-box"><div class="mk">Chaos Share</div><div class="mv" id="dosChaos">43.7%</div></div>
            </div>
            <div>
              <div class="hb-label">
                <span>Season Heartbeat (Margin)</span>
                <span id="hbCount">33 GP</span>
              </div>
              <div class="hb-strip" id="hbStrip"></div>
              <div class="hb-tip" id="hbTip">Hover any game bar to inspect result</div>
            </div>
          </div>
          <button class="cta-btn" onclick="sendDossierToMatchup()">Lock into DNA Matchup ↓</button>
        </aside>
      </div>
    </section>

    <!-- ACT III -->
    <section class="panel" id="act3">
      <div class="panel-head">
        <div>
          <div class="act-badge">Act 03 · Head-to-Head (<span class="yr-tag">2026</span>)</div>
          <h2>Style DNA: Tale of the Tape</h2>
          <p class="sub">Compare any two Big Ten programs across 5 conference-scaled DNA dimensions and live tug-of-war stat bars.</p>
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

    <!-- ACT IV -->
    <section class="panel" id="act4">
      <div class="panel-head">
        <div>
          <div class="act-badge">Act 04 · Venue Splits (<span class="yr-tag">2026</span>)</div>
          <h2>The Home-Court Fortress</h2>
          <p class="sub">Home vs. Away gap across all 18 Big Ten arenas. Toggle between average point margin and win percentage.</p>
        </div>
        <div class="btn-row">
          <button class="tbtn active" id="fmDiff" onclick="setFortressMetric('diff')">Avg Margin</button>
          <button class="tbtn" id="fmWin" onclick="setFortressMetric('win')">Win %</button>
          <button class="tbtn active" id="fsSwing" onclick="setFortressSort('swing')">Sort: Swing</button>
          <button class="tbtn" id="fsHome" onclick="setFortressSort('home')">Home</button>
          <button class="tbtn" id="fsAway" onclick="setFortressSort('away')">Road Grit</button>
        </div>
      </div>
      <div class="plot-box">
        <div id="fortressChart" style="height:560px;"></div>
      </div>
    </section>

    <footer>
      <div>SOURCE: 2027 BTAA NCAA WOMEN'S BASKETBALL DATASET (SPORTSDATAVERSE / ESPN). RAW DATA DOWNLOADS DISABLED.</div>
      <div>AI DISCLOSURE: GENERATIVE AI ASSISTED WITH CODE ARCHITECTURE AND VISUAL DESIGN PROTOTYPING.</div>
    </footer>
  </div>

  <script>
    const DATA = {data_json};
    let currentSeason = "2026";
    let inspectedTeam = "Maryland";
    let archFilter = "ALL";
    let fortressMetric = "diff";
    let fortressSort = "swing";
    const plotCfg = {{ responsive: true, displayModeBar: false }};

    function median(arr) {{
      const s = [...arr].sort((a, b) => a - b);
      const m = Math.floor(s.length / 2);
      return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
    }}

    function renderEra(scope) {{
      document.getElementById("btnAll").classList.toggle("active", scope === "all");
      document.getElementById("btnB10").classList.toggle("active", scope === "b10");
      const rows = scope === "all" ? DATA.era_all : DATA.era_b10;
      const yrs = rows.map(r => r.season);
      const fg3 = rows.map(r => r.fg3_rate);
      const ft = rows.map(r => r.ft_rate);
      const lastYr = yrs[yrs.length - 1];

      Plotly.newPlot("eraChart", [
        {{
          x: yrs, y: fg3, name: "3PA Rate", mode: "lines+markers",
          line: {{ color: "#1D5B9B", width: 3.5 }},
          marker: {{ size: 8, color: "#1D5B9B", line: {{ color: "#111", width: 1.5 }} }},
          hovertemplate: "<b>%{{x}}</b><br>3PA Rate: %{{y:.1f}}%<extra></extra>"
        }},
        {{
          x: yrs, y: ft, name: "FT Rate", mode: "lines+markers",
          line: {{ color: "#E03A3E", width: 3, dash: "dot" }},
          marker: {{ size: 8, color: "#F4B400", line: {{ color: "#111", width: 1.5 }} }},
          hovertemplate: "<b>%{{x}}</b><br>FT Rate: %{{y:.1f}}%<extra></extra>"
        }}
      ], {{
        paper_bgcolor: "#FFFFFF", plot_bgcolor: "#FFFFFF",
        font: {{ family: "JetBrains Mono, monospace", color: "#111111", size: 11 }},
        showlegend: false,
        margin: {{ t: 24, r: 128, b: 44, l: 56 }},
        xaxis: {{ dtick: 1, showgrid: false, linecolor: "#111111", linewidth: 2, range: [2013.6, 2026.5] }},
        yaxis: {{ title: "% OF FGA", gridcolor: "#ECE7DD", range: [24, 37], zeroline: false }},
        annotations: [
          {{
            x: lastYr, y: fg3[fg3.length - 1], xanchor: "left", xshift: 10,
            text: `<b>3PA RATE</b> ${{fg3[fg3.length - 1].toFixed(1)}}%`,
            showarrow: false, font: {{ color: "#1D5B9B", size: 11 }}
          }},
          {{
            x: lastYr, y: ft[ft.length - 1], xanchor: "left", xshift: 10,
            text: `<b>FT RATE</b> ${{ft[ft.length - 1].toFixed(1)}}%`,
            showarrow: false, font: {{ color: "#E03A3E", size: 11 }}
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
      tip.textContent = "Hover any game bar to inspect result";
      const maxAbs = Math.max(25, ...games.map(g => Math.abs(g.diff)));

      games.forEach(g => {{
        const slot = document.createElement("div");
        slot.className = "hb-slot";
        const bar = document.createElement("div");
        bar.className = "hb-bar";
        const pct = Math.max(8, Math.min(48, (Math.abs(g.diff) / maxAbs) * 48));
        bar.style.height = pct + "%";
        if (g.diff >= 0) {{
          bar.style.background = "#10B981";
          bar.style.marginBottom = pct + "%";
        }} else {{
          bar.style.background = "#E03A3E";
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
      document.getElementById("act3").scrollIntoView({{ behavior: "smooth" }});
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
          color: rows.map(r => r.name === inspectedTeam ? "rgba(244,180,0,0.4)" : "rgba(0,0,0,0)"),
          line: {{
            color: rows.map(r => r.name === inspectedTeam ? "#111111" : "rgba(0,0,0,0)"),
            width: 2.5
          }}
        }},
        hovertemplate:
          "<b>%{{text}}</b> (%{{customdata[0]}})<br>" +
          "%{{customdata[3]}}<br>" +
          "Paint: %{{x:.1f}}% | Chaos: %{{y:.1f}}%<br>" +
          "PPG: %{{customdata[2]}} | Net Rtg: %{{customdata[1]:+.1f}}<extra></extra>"
      }};

      const logos = rows.map(r => ({{
        source: r.logo, xref: "x", yref: "y",
        x: r.paint_share, y: r.chaos_share,
        sizex: (maxX - minX) * 0.088, sizey: (maxY - minY) * 0.088,
        xanchor: "center", yanchor: "middle", layer: "above",
        opacity: (archFilter === "ALL" || r.archetype === archFilter) ? 1.0 : 0.16
      }}));

      const layout = {{
        paper_bgcolor: "#FFFFFF", plot_bgcolor: "#FFFFFF",
        font: {{ family: "JetBrains Mono, monospace", color: "#111111", size: 11 }},
        margin: {{ t: 22, r: 22, b: 48, l: 58 }},
        xaxis: {{ title: "PAINT SCORING SHARE (%)", range: [minX, maxX], gridcolor: "#ECE7DD", zeroline: false }},
        yaxis: {{ title: "CHAOS SHARE: FB + TOV PTS (%)", range: [minY, maxY], gridcolor: "#ECE7DD", zeroline: false }},
        images: logos,
        shapes: [
          {{ type: "line", x0: medP, x1: medP, y0: minY, y1: maxY, line: {{ color: "#111111", dash: "dash", width: 1.5 }} }},
          {{ type: "line", y0: medC, y1: medC, x0: minX, x1: maxX, line: {{ color: "#111111", dash: "dash", width: 1.5 }} }}
        ],
        annotations: [
          {{ x: 0.99, y: 0.99, xref: "paper", yref: "paper", text: "TWO-WAY JUGGERNAUTS", showarrow: false, bgcolor: "#F4B400", bordercolor: "#111", borderwidth: 1.5, borderpad: 4, font: {{ size: 9.5, color: "#111" }}, xanchor: "right", yanchor: "top" }},
          {{ x: 0.01, y: 0.99, xref: "paper", yref: "paper", text: "FULL-COURT FRENZY", showarrow: false, bgcolor: "#E03A3E", bordercolor: "#111", borderwidth: 1.5, borderpad: 4, font: {{ size: 9.5, color: "#fff" }}, xanchor: "left", yanchor: "top" }},
          {{ x: 0.99, y: 0.01, xref: "paper", yref: "paper", text: "HALF-COURT BULLIES", showarrow: false, bgcolor: "#1D5B9B", bordercolor: "#111", borderwidth: 1.5, borderpad: 4, font: {{ size: 9.5, color: "#fff" }}, xanchor: "right", yanchor: "bottom" }},
          {{ x: 0.01, y: 0.01, xref: "paper", yref: "paper", text: "PERIMETER / TEMPO", showarrow: false, bgcolor: "#FBF8F1", bordercolor: "#111", borderwidth: 1.5, borderpad: 4, font: {{ size: 9.5, color: "#111" }}, xanchor: "left", yanchor: "bottom" }}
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
      const rows = DATA.seasons[currentSeason];
      const A = rows.find(r => r.name === document.getElementById("selA").value) || rows[0];
      const B = rows.find(r => r.name === document.getElementById("selB").value) || rows[1];

      document.getElementById("logoA").src = A.logo;
      document.getElementById("logoB").src = B.logo;
      document.getElementById("metaA").textContent = `${{A.record}} · NET ${{A.net_rtg >= 0 ? "+" : ""}}${{A.net_rtg.toFixed(1)}}`;
      document.getElementById("metaB").textContent = `${{B.record}} · NET ${{B.net_rtg >= 0 ? "+" : ""}}${{B.net_rtg.toFixed(1)}}`;

      const colA = A.color;
      const colB = B.color === A.color ? "#1D5B9B" : B.color;
      const cats = ["PAINT SHARE", "CHAOS SHARE", "3PA RATE", "DEF STOP", "WIN RATE", "PAINT SHARE"];

      Plotly.newPlot("radarChart", [
        {{
          type: "scatterpolar", r: [...A.dna, A.dna[0]], theta: cats,
          fill: "toself", name: A.name,
          line: {{ color: colA, width: 3 }}, fillcolor: colA + "40"
        }},
        {{
          type: "scatterpolar", r: [...B.dna, B.dna[0]], theta: cats,
          fill: "toself", name: B.name,
          line: {{ color: colB, width: 3, dash: "dot" }}, fillcolor: colB + "30"
        }}
      ], {{
        paper_bgcolor: "#FFFFFF",
        font: {{ family: "JetBrains Mono, monospace", color: "#111111", size: 10.5 }},
        polar: {{
          bgcolor: "#FBF8F1",
          radialaxis: {{ visible: true, range: [0, 105], showticklabels: false, gridcolor: "#D6CFC2" }},
          angularaxis: {{ gridcolor: "#D6CFC2", linecolor: "#111111", linewidth: 1.5 }}
        }},
        margin: {{ t: 32, r: 44, b: 36, l: 44 }},
        legend: {{ orientation: "h", y: -0.08 }}
      }}, plotCfg);

      // Custom Animated Tug-of-War Bars
      const specs = [
        {{ label: "POINTS PER GAME", a: A.ppg, b: B.ppg, max: 95, fmt: v => v.toFixed(1) }},
        {{ label: "OFFENSIVE RATING", a: A.ortg, b: B.ortg, max: 130, fmt: v => v.toFixed(1) }},
        {{ label: "PAINT POINTS / G", a: A.paint_pts, b: B.paint_pts, max: 50, fmt: v => v.toFixed(1) }},
        {{ label: "CHAOS SHARE (FB+TOV)", a: A.chaos_share, b: B.chaos_share, max: 55, fmt: v => v.toFixed(1) + "%" }},
        {{ label: "3-POINT ATTEMPT RATE", a: A.fg3_rate, b: B.fg3_rate, max: 45, fmt: v => v.toFixed(1) + "%" }}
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
        line: {{ color: r.name === "Maryland" ? "#E03A3E" : "#111111", width: r.name === "Maryland" ? 3.5 : 2 }}
      }}));

      Plotly.newPlot("fortressChart", [
        {{
          x: rows.map(r => r[aKey]), y: names, mode: "markers", name: "Away",
          marker: {{ size: 12, color: "#FBF8F1", line: {{ color: "#1D5B9B", width: 2.8 }} }},
          hovertemplate: "<b>%{{y}} (Away)</b><br>" + (isDiff ? "Avg Margin: %{{x:+.1f}} pts" : "Win Rate: %{{x:.1f}}%") + "<extra></extra>"
        }},
        {{
          x: rows.map(r => r[hKey]), y: names, mode: "markers+text", name: "Home",
          marker: {{ size: 13, color: "#E03A3E", line: {{ color: "#111111", width: 1.8 }} }},
          text: rows.map(r => `  Δ ${{r[sKey] >= 0 ? "+" : ""}}${{r[sKey].toFixed(1)}}${{isDiff ? "" : "%"}}`),
          textposition: "middle right",
          textfont: {{ size: 10.5, color: "#111111" }},
          hovertemplate: "<b>%{{y}} (Home)</b><br>" + (isDiff ? "Avg Margin: %{{x:+.1f}} pts" : "Win Rate: %{{x:.1f}}%") + "<extra></extra>"
        }}
      ], {{
        paper_bgcolor: "#FFFFFF", plot_bgcolor: "#FFFFFF",
        font: {{ family: "JetBrains Mono, monospace", color: "#111111", size: 11 }},
        showlegend: true,
        legend: {{ orientation: "h", y: 1.07 }},
        margin: {{ t: 24, r: 80, b: 44, l: 118 }},
        shapes: shapes,
        xaxis: {{
          title: isDiff ? "AVERAGE SCORING MARGIN (PTS)" : "WIN PERCENTAGE (%)",
          gridcolor: "#ECE7DD",
          zeroline: isDiff, zerolinecolor: "#111111", zerolinewidth: 1.5,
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

# 6. Auto-Generate GitHub README.md with Embedded Preview + Live Launch Button
readme = """# 🏀 The DNA of Big Ten Women's Basketball

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Launch%20Interactive%20Dashboard-GitHub%20Pages-E03A3E?style=for-the-badge&logo=github)](https://laflamex07.github.io/btaa-2027-wbb-dna/)
![Event](https://img.shields.io/badge/2027%20BTAA-Data%20Viz%20Championship-F4B400?style=for-the-badge)
![University](https://img.shields.io/badge/University%20of%20Maryland-%23TerpsLoveData-111111?style=for-the-badge)

> **Explore how a decade-long NCAA shot-diet shift fractured into four unmistakable Big Ten play-styles—from full-court chaos to paint dominance and home-court fortresses.**

---

## Visual Preview

![The DNA of Big Ten Women's Basketball Preview](assets/preview_dashboard.png)

*(Click the red **Launch Interactive Dashboard** badge above to filter archetypes, inspect every team's game-by-game Season Heartbeat, and run live Head-to-Head DNA matchups across 2024–2026.)*

---

## What's Inside the Interactive Story
1. **Act 01 · The Modern Shot Diet (2014–2026):** Tracks NCAA Division I vs. Big Ten three-point attempt rate (`28.6% → 34.0%`) overtaking free-throw attempt rate (`32.8% → 28.3%`).
2. **Act 02 · Hype (Chaos) vs. Paint Control:** Plots all 18 Big Ten schools with official logos across four tactical archetypes, paired with a clickable **Trading-Card Dossier** and **Season Heartbeat Barcode**.
3. **Act 03 · Style DNA (Tale of the Tape):** Overlays any two Big Ten teams on a 5-axis normalized radar (*Paint Share, Chaos Share, 3PA Rate, Defensive Stop, Win Rate*) alongside animated tug-of-war stat bars.
4. **Act 04 · The Home-Court Fortress:** Compares Home vs. Away scoring margins and win percentages across every Big Ten arena.

---

## Data & AI Disclosure
* **Source:** Official 2027 BTAA NCAA Women's Basketball Dataset (SportsDataverse / ESPN `team_box.csv`, `teams.csv`, `rankings.csv`). Raw data files are excluded from this repository in compliance with BTAA guidelines.
* **AI Disclosure:** Generative AI was used to assist with Python data pipeline structuring, Plotly/HTML interactivity, and UI layout prototyping.
"""

readme_path = BASE_DIR / "README.md"
with open(readme_path, "w", encoding="utf-8") as f:
    f.write(readme)

print(f"Generated:\n - {out_path}\n - {preview_path}\n - {readme_path}")