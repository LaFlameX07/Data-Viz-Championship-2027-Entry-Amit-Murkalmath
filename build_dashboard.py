import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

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

# 3. Act II & III: Big Ten Style DNA Profiles (2024-2026)
seasons_data = {}
for yr in [2024, 2025, 2026]:
    sub = tb[(tb["season"] == yr) & (tb["team_id"].isin(b10_ids))].copy()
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
        color = "#" + str(meta.get("color", "1f2937")).lstrip("#")
        if color.lower() in ["#ffffff", "#f5f5f5"]:
            color = "#1f2937"
        if meta.get("short_name") == "Maryland":
            color = "#C8102E"

        if r["paint_share"] >= med_p and r["chaos_share"] >= med_c:
            archetype = "Two-Way Juggernaut"
        elif r["paint_share"] < med_p and r["chaos_share"] >= med_c:
            archetype = "Full-Court Frenzy"
        elif r["paint_share"] >= med_p and r["chaos_share"] < med_c:
            archetype = "Half-Court Bully"
        else:
            archetype = "Perimeter / Tempo"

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
            "dna": [
                round(float(r["dna_paint"]), 1),
                round(float(r["dna_chaos"]), 1),
                round(float(r["dna_3pt"]), 1),
                round(float(r["dna_def"]), 1),
                round(float(r["dna_win"]), 1),
            ],
        })
    seasons_data[str(yr)] = rows

payload = {"era_all": era_all, "era_b10": era_b10, "seasons": seasons_data}
data_json = json.dumps(payload)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>The DNA of Big Ten Hoops — 2027 BTAA Data Viz Championship</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&display=swap" rel="stylesheet">
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --paper: #F7F4EE;
      --paper-alt: #EFEAE0;
      --ink: #141414;
      --ink-soft: #525252;
      --rule: #D6CFC2;
      --rule-dark: #141414;
      --terp: #C8102E;
      --ucla: #1D5B9B;
      --ochre: #B45309;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      background: var(--paper);
      color: var(--ink);
      font-family: "IBM Plex Sans", -apple-system, sans-serif;
      -webkit-font-smoothing: antialiased;
      line-height: 1.55;
    }}
    .mono {{ font-family: "IBM Plex Mono", monospace; }}
    .serif {{ font-family: "Instrument Serif", Georgia, serif; }}

    /* Top Masthead Bar */
    .topbar {{
      position: sticky; top: 0; z-index: 50;
      background: rgba(247, 244, 238, 0.94);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--rule-dark);
    }}
    .topbar-inner {{
      max-width: 1220px; margin: 0 auto; padding: 10px 24px;
      display: flex; justify-content: space-between; align-items: center; gap: 16px;
      font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em;
    }}
    .topbar nav {{ display: flex; gap: 20px; }}
    .topbar a {{ color: var(--ink); text-decoration: none; font-weight: 600; }}
    .topbar a:hover {{ color: var(--terp); }}

    .wrap {{ max-width: 1220px; margin: 0 auto; padding: 0 24px 80px; }}

    /* Editorial Hero */
    .hero {{
      padding: 52px 0 36px;
      border-bottom: 2px solid var(--rule-dark);
      display: grid; grid-template-columns: 1.45fr 1fr; gap: 40px; align-items: end;
    }}
    @media (max-width: 860px) {{ .hero {{ grid-template-columns: 1fr; gap: 24px; }} }}
    .kicker {{
      font-family: "IBM Plex Mono", monospace;
      font-size: 12px; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase;
      color: var(--terp); margin-bottom: 12px;
    }}
    h1 {{
      font-family: "Instrument Serif", Georgia, serif;
      font-weight: 400; font-size: clamp(2.8rem, 6vw, 4.7rem);
      line-height: 0.98; margin: 0; letter-spacing: -0.02em;
    }}
    h1 em {{ font-style: italic; color: var(--terp); }}
    .deck {{
      font-size: 1.05rem; color: var(--ink-soft); margin: 0;
      border-left: 2px solid var(--terp); padding-left: 18px;
    }}

    /* Newspaper Stat Strip (No SaaS Cards) */
    .stat-strip {{
      display: grid; grid-template-columns: repeat(4, 1fr);
      border-bottom: 1px solid var(--rule-dark);
    }}
    @media (max-width: 860px) {{ .stat-strip {{ grid-template-columns: repeat(2, 1fr); }} }}
    .stat-cell {{
      padding: 20px 20px 22px;
      border-right: 1px solid var(--rule);
    }}
    .stat-cell:first-child {{ padding-left: 0; }}
    .stat-cell:last-child {{ border-right: none; }}
    .stat-num {{
      font-family: "IBM Plex Mono", monospace;
      font-size: 1.65rem; font-weight: 600; letter-spacing: -0.03em; line-height: 1.15;
    }}
    .stat-label {{
      font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em;
      color: var(--ink-soft); margin-bottom: 6px; font-weight: 600;
    }}
    .stat-note {{ font-size: 12.5px; color: var(--ink-soft); margin-top: 4px; }}

    /* Section Structure */
    section.chapter {{
      padding: 52px 0 44px;
      border-bottom: 1px solid var(--rule);
    }}
    .chapter-head {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
      gap: 20px; margin-bottom: 24px;
    }}
    .ch-num {{
      font-family: "IBM Plex Mono", monospace;
      font-size: 12px; font-weight: 600; color: var(--terp);
      letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 6px;
    }}
    h2 {{
      font-family: "Instrument Serif", Georgia, serif;
      font-weight: 400; font-size: clamp(1.9rem, 3.2vw, 2.7rem);
      line-height: 1.05; margin: 0;
    }}
    .ch-lead {{ color: var(--ink-soft); max-width: 660px; margin: 8px 0 0; font-size: 0.96rem; }}

    /* Editorial Segmented Controls */
    .seg {{
      display: inline-flex; border: 1px solid var(--rule-dark); background: transparent;
    }}
    .seg button {{
      border: none; background: transparent; color: var(--ink);
      font-family: "IBM Plex Mono", monospace; font-size: 12px; font-weight: 600;
      padding: 8px 15px; cursor: pointer; text-transform: uppercase; letter-spacing: 0.06em;
      border-right: 1px solid var(--rule-dark);
    }}
    .seg button:last-child {{ border-right: none; }}
    .seg button.active {{ background: var(--ink); color: var(--paper); }}
    .seg button:hover:not(.active) {{ background: var(--paper-alt); }}

    /* Act II Layout: Quadrant + Live Team Dossier */
    .quad-grid {{
      display: grid; grid-template-columns: 1.55fr 0.75fr; gap: 28px; align-items: stretch;
    }}
    @media (max-width: 960px) {{ .quad-grid {{ grid-template-columns: 1fr; }} }}
    .chart-frame {{
      border: 1px solid var(--rule); background: #FCFBF8; padding: 12px;
    }}
    .dossier {{
      border-top: 3px solid var(--ink); border-bottom: 1px solid var(--rule-dark);
      background: var(--paper-alt); padding: 22px 20px;
      display: flex; flex-direction: column; justify-content: space-between;
    }}
    .dossier-top {{ display: flex; align-items: center; gap: 14px; margin-bottom: 16px; }}
    .dossier-top img {{ width: 52px; height: 52px; object-fit: contain; }}
    .dossier-name {{ font-family: "Instrument Serif", Georgia, serif; font-size: 1.9rem; line-height: 1; margin: 0; }}
    .dossier-sub {{ font-family: "IBM Plex Mono", monospace; font-size: 12px; color: var(--ink-soft); margin-top: 4px; }}
    .arch-tag {{
      display: inline-block; font-family: "IBM Plex Mono", monospace;
      font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.07em;
      padding: 3px 8px; border: 1px solid var(--ink); margin-bottom: 16px;
    }}
    .stat-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    .stat-table tr {{ border-bottom: 1px solid var(--rule); }}
    .stat-table td {{ padding: 8px 0; }}
    .stat-table td:last-child {{ text-align: right; font-family: "IBM Plex Mono", monospace; font-weight: 600; }}
    .dossier-btn {{
      margin-top: 18px; width: 100%; padding: 10px 12px;
      background: var(--ink); color: var(--paper); border: none; cursor: pointer;
      font-family: "IBM Plex Mono", monospace; font-size: 12px; font-weight: 600;
      text-transform: uppercase; letter-spacing: 0.07em;
    }}
    .dossier-btn:hover {{ background: var(--terp); }}

    /* Act III Tale of the Tape */
    .matchup-bar {{
      display: grid; grid-template-columns: 1fr auto 1fr; gap: 20px; align-items: center;
      border-top: 2px solid var(--ink); border-bottom: 1px solid var(--rule-dark);
      padding: 18px 0; margin-bottom: 24px;
    }}
    @media (max-width: 720px) {{ .matchup-bar {{ grid-template-columns: 1fr; text-align: center; }} }}
    .team-pick {{ display: flex; align-items: center; gap: 14px; }}
    .team-pick.right {{ justify-content: flex-end; text-align: right; }}
    .team-pick img {{ width: 46px; height: 46px; object-fit: contain; }}
    .vs-label {{
      font-family: "Instrument Serif", Georgia, serif; font-style: italic;
      font-size: 2rem; color: var(--ink-soft); text-align: center;
    }}
    select.editorial-select {{
      appearance: none; background: transparent; border: none; border-bottom: 1.5px solid var(--ink);
      font-family: "IBM Plex Sans", sans-serif; font-size: 1.05rem; font-weight: 700;
      color: var(--ink); padding: 4px 18px 4px 0; cursor: pointer;
    }}
    .dna-grid {{ display: grid; grid-template-columns: 1fr 1.15fr; gap: 28px; align-items: center; }}
    @media (max-width: 900px) {{ .dna-grid {{ grid-template-columns: 1fr; }} }}

    .footnote {{
      font-family: "IBM Plex Mono", monospace;
      font-size: 11.5px; color: var(--ink-soft); margin-top: 12px;
    }}
    footer {{
      padding-top: 24px; display: flex; flex-wrap: wrap; justify-content: space-between;
      gap: 16px; font-family: "IBM Plex Mono", monospace; font-size: 11.5px; color: var(--ink-soft);
    }}
  </style>
</head>
<body>
  <div class="topbar">
    <div class="topbar-inner">
      <div class="mono" style="font-weight:600;">#TERPSLOVEDATA · BTAA 2027</div>
      <nav>
        <a href="#act1">01 Shot Diet</a>
        <a href="#act2">02 Style Map</a>
        <a href="#act3">03 Team DNA</a>
      </nav>
    </div>
  </div>

  <div class="wrap">
    <header class="hero">
      <div>
        <div class="kicker">2027 Big Ten Academic Alliance · Data Viz Championship</div>
        <h1>The <em>DNA</em> of Big Ten Women's Basketball</h1>
      </div>
      <p class="deck">
        Over the past decade, NCAA women's basketball traded free throws for three-pointers.
        Inside the 18-team Big Ten, that macro shift has fractured into distinct winning
        identities—from full-court chaos to relentless paint control.
      </p>
    </header>

    <div class="stat-strip">
      <div class="stat-cell">
        <div class="stat-label">NCAA 3PA Rate (2014–26)</div>
        <div class="stat-num" style="color:var(--ucla);">28.6% → 34.0%</div>
        <div class="stat-note">Highest three-point share in dataset</div>
      </div>
      <div class="stat-cell">
        <div class="stat-label">2026 #1 Net Rating</div>
        <div class="stat-num">UCLA +38.7</div>
        <div class="stat-note">37–1 · 52.4% points in the paint</div>
      </div>
      <div class="stat-cell">
        <div class="stat-label">2026 Chaos Leader</div>
        <div class="stat-num" style="color:var(--ochre);">Ohio St 49.2%</div>
        <div class="stat-note">Fast break + turnover pts share</div>
      </div>
      <div class="stat-cell">
        <div class="stat-label">Maryland Terps (2026)</div>
        <div class="stat-num" style="color:var(--terp);">#3 Net +24.2</div>
        <div class="stat-note">24–9 · 82.3 PPG · 43.7% chaos share</div>
      </div>
    </div>

    <!-- ACT I -->
    <section class="chapter" id="act1">
      <div class="chapter-head">
        <div>
          <div class="ch-num">Act 01 · Macro Evolution</div>
          <h2>The Modern Shot Diet (2014–2026)</h2>
          <p class="ch-lead">
            In 2016, three-point attempt rate crossed free-throw attempt rate across Division I—and never looked back.
          </p>
        </div>
        <div class="seg">
          <button id="btnAll" class="active" onclick="renderEra('all')">All NCAA D1</button>
          <button id="btnB10" onclick="renderEra('b10')">Big Ten Only</button>
        </div>
      </div>
      <div class="chart-frame">
        <div id="eraChart" style="height:360px;"></div>
      </div>
      <div class="footnote">
        Note: 2006–2013 rows in team_box.csv reflect sparse early ESPN logging (10–1,184 team-games/yr). Trend view starts at 2014 (3,444–12,058 team-games/yr).
      </div>
    </section>

    <!-- ACT II -->
    <section class="chapter" id="act2">
      <div class="chapter-head">
        <div>
          <div class="ch-num">Act 02 · Conference Archetypes</div>
          <h2>The Big Ten "Hype &amp; Control" Map</h2>
          <p class="ch-lead">
            Every Big Ten team plotted by <strong>Chaos Share</strong> (Fast Break + Turnover Points %) against
            <strong>Paint Share</strong>. Click any school logo to inspect its full profile.
          </p>
        </div>
        <div class="seg">
          <button id="yr2024" onclick="setSeason('2024')">2024</button>
          <button id="yr2025" onclick="setSeason('2025')">2025</button>
          <button id="yr2026" class="active" onclick="setSeason('2026')">2026</button>
        </div>
      </div>

      <div class="quad-grid">
        <div class="chart-frame">
          <div id="quadChart" style="height:500px;"></div>
        </div>
        <aside class="dossier" id="dossierPanel">
          <div>
            <div class="dossier-top">
              <img id="dosLogo" src="" alt="" />
              <div>
                <h3 class="dossier-name" id="dosName">Maryland</h3>
                <div class="dossier-sub" id="dosSub">24–9 · AP #20</div>
              </div>
            </div>
            <div class="arch-tag" id="dosArch">Two-Way Juggernaut</div>
            <table class="stat-table">
              <tr><td>Big Ten Net Rank</td><td id="dosNetRank">#3</td></tr>
              <tr><td>Net Rating (ORtg − DRtg)</td><td id="dosNet">+24.2</td></tr>
              <tr><td>Off / Def Rating</td><td id="dosOD">109.9 / 85.7</td></tr>
              <tr><td>Points Per Game</td><td id="dosPPG">82.3</td></tr>
              <tr><td>Paint Scoring Share</td><td id="dosPaint">47.7%</td></tr>
              <tr><td>Chaos Share (FB + TOV)</td><td id="dosChaos">43.7%</td></tr>
              <tr><td>3-Point Attempt Rate</td><td id="dos3PA">31.9%</td></tr>
            </table>
          </div>
          <button class="dossier-btn" onclick="sendDossierToMatchup()">Compare in Team DNA ↓</button>
        </aside>
      </div>
    </section>

    <!-- ACT III -->
    <section class="chapter" id="act3" style="border-bottom:none;">
      <div class="chapter-head">
        <div>
          <div class="ch-num">Act 03 · Head-to-Head Fingerprint</div>
          <h2>Style DNA: Tale of the Tape</h2>
          <p class="ch-lead">
            Five normalized Big Ten percentiles (0–100) show how two teams build wins in completely different shapes.
          </p>
        </div>
      </div>

      <div class="matchup-bar">
        <div class="team-pick">
          <img id="logoA" src="" alt="" />
          <div>
            <select class="editorial-select" id="selA" onchange="renderDNA()"></select>
            <div class="mono" style="font-size:12px;color:var(--ink-soft);" id="metaA"></div>
          </div>
        </div>
        <div class="vs-label">vs.</div>
        <div class="team-pick right">
          <div>
            <select class="editorial-select" id="selB" onchange="renderDNA()"></select>
            <div class="mono" style="font-size:12px;color:var(--ink-soft);" id="metaB"></div>
          </div>
          <img id="logoB" src="" alt="" />
        </div>
      </div>

      <div class="dna-grid">
        <div class="chart-frame">
          <div id="radarChart" style="height:410px;"></div>
        </div>
        <div class="chart-frame">
          <div id="barChart" style="height:410px;"></div>
        </div>
      </div>
    </section>

    <footer>
      <div>SOURCE: 2027 BTAA NCAA WOMEN'S BASKETBALL DATASET (SPORTSDATAVERSE / ESPN). DATA DOWNLOADS DISABLED.</div>
      <div>AI DISCLOSURE: GENERATIVE AI ASSISTED WITH CODE ARCHITECTURE AND LAYOUT DESIGN.</div>
    </footer>
  </div>

  <script>
    const DATA = {data_json};
    let currentSeason = "2026";
    let inspectedTeam = "Maryland";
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
          line: {{ color: "#1D5B9B", width: 3 }},
          marker: {{ size: 6, color: "#1D5B9B" }},
          hovertemplate: "<b>%{{x}}</b><br>3PA Rate: %{{y:.1f}}%<extra></extra>"
        }},
        {{
          x: yrs, y: ft, name: "FT Rate", mode: "lines+markers",
          line: {{ color: "#B45309", width: 2.5, dash: "dot" }},
          marker: {{ size: 6, color: "#B45309" }},
          hovertemplate: "<b>%{{x}}</b><br>FT Rate: %{{y:.1f}}%<extra></extra>"
        }}
      ], {{
        paper_bgcolor: "#FCFBF8", plot_bgcolor: "#FCFBF8",
        font: {{ family: "IBM Plex Mono, monospace", color: "#141414", size: 11 }},
        showlegend: false,
        margin: {{ t: 24, r: 120, b: 44, l: 56 }},
        xaxis: {{ dtick: 1, showgrid: false, linecolor: "#141414", range: [2013.6, 2026.5] }},
        yaxis: {{ title: "% of FGA", gridcolor: "#E7E2D8", range: [24, 37], zeroline: false }},
        annotations: [
          {{
            x: lastYr, y: fg3[fg3.length - 1], xanchor: "left", xshift: 10,
            text: `<b>3PA RATE</b> ${{fg3[fg3.length - 1].toFixed(1)}}%`,
            showarrow: false, font: {{ color: "#1D5B9B", size: 11 }}
          }},
          {{
            x: lastYr, y: ft[ft.length - 1], xanchor: "left", xshift: 10,
            text: `<b>FT RATE</b> ${{ft[ft.length - 1].toFixed(1)}}%`,
            showarrow: false, font: {{ color: "#B45309", size: 11 }}
          }}
        ]
      }}, plotCfg);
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
      document.getElementById("dos3PA").textContent = `${{t.fg3_rate.toFixed(1)}}%`;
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
      populateSelectors();
      updateDossier(inspectedTeam);
      renderQuad();
      renderDNA();
    }}

    function renderQuad() {{
      const rows = DATA.seasons[currentSeason];
      const medP = median(rows.map(r => r.paint_share));
      const medC = median(rows.map(r => r.chaos_share));
      const minX = Math.min(...rows.map(r => r.paint_share)) - 2.2;
      const maxX = Math.max(...rows.map(r => r.paint_share)) + 2.2;
      const minY = Math.min(...rows.map(r => r.chaos_share)) - 2.6;
      const maxY = Math.max(...rows.map(r => r.chaos_share)) + 2.6;

      // Invisible interactive hit targets underneath crisp ESPN logos
      const trace = {{
        x: rows.map(r => r.paint_share),
        y: rows.map(r => r.chaos_share),
        text: rows.map(r => r.name),
        customdata: rows.map(r => [r.record, r.net_rtg, r.ppg, r.archetype]),
        mode: "markers",
        marker: {{
          size: 32,
          color: rows.map(r => r.name === inspectedTeam ? "rgba(200,16,46,0.16)" : "rgba(0,0,0,0)"),
          line: {{
            color: rows.map(r => r.name === inspectedTeam ? "#C8102E" : "rgba(0,0,0,0)"),
            width: 2
          }}
        }},
        hovertemplate:
          "<b>%{{text}}</b> (%{{customdata[0]}})<br>" +
          "%{{customdata[3]}}<br>" +
          "Paint: %{{x:.1f}}% | Chaos: %{{y:.1f}}%<br>" +
          "PPG: %{{customdata[2]}} | Net Rtg: %{{customdata[1]:+.1f}}<extra></extra>"
      }};

      const logos = rows.map(r => ({{
        source: r.logo,
        xref: "x", yref: "y",
        x: r.paint_share, y: r.chaos_share,
        sizex: (maxX - minX) * 0.085,
        sizey: (maxY - minY) * 0.085,
        xanchor: "center", yanchor: "middle",
        layer: "above"
      }}));

      const layout = {{
        paper_bgcolor: "#FCFBF8", plot_bgcolor: "#FCFBF8",
        font: {{ family: "IBM Plex Mono, monospace", color: "#141414", size: 11 }},
        margin: {{ t: 20, r: 20, b: 48, l: 56 }},
        xaxis: {{ title: "PAINT SCORING SHARE (%)", range: [minX, maxX], gridcolor: "#ECE7DD", zeroline: false }},
        yaxis: {{ title: "CHAOS SHARE: FB + TOV PTS (%)", range: [minY, maxY], gridcolor: "#ECE7DD", zeroline: false }},
        images: logos,
        shapes: [
          {{ type: "line", x0: medP, x1: medP, y0: minY, y1: maxY, line: {{ color: "#141414", dash: "dot", width: 1.2 }} }},
          {{ type: "line", y0: medC, y1: medC, x0: minX, x1: maxX, line: {{ color: "#141414", dash: "dot", width: 1.2 }} }}
        ],
        annotations: [
          {{ x: 0.99, y: 0.99, xref: "paper", yref: "paper", text: "TWO-WAY JUGGERNAUTS", showarrow: false, font: {{ size: 10, color: "#1D5B9B" }}, xanchor: "right", yanchor: "top" }},
          {{ x: 0.01, y: 0.99, xref: "paper", yref: "paper", text: "FULL-COURT FRENZY", showarrow: false, font: {{ size: 10, color: "#B45309" }}, xanchor: "left", yanchor: "top" }},
          {{ x: 0.99, y: 0.01, xref: "paper", yref: "paper", text: "HALF-COURT BULLIES", showarrow: false, font: {{ size: 10, color: "#525252" }}, xanchor: "right", yanchor: "bottom" }},
          {{ x: 0.01, y: 0.01, xref: "paper", yref: "paper", text: "PERIMETER / TEMPO", showarrow: false, font: {{ size: 10, color: "#525252" }}, xanchor: "left", yanchor: "bottom" }}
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
      document.getElementById("metaA").textContent = `${{A.record}} · Net ${{A.net_rtg >= 0 ? "+" : ""}}${{A.net_rtg.toFixed(1)}} · ${{A.archetype}}`;
      document.getElementById("metaB").textContent = `${{B.record}} · Net ${{B.net_rtg >= 0 ? "+" : ""}}${{B.net_rtg.toFixed(1)}} · ${{B.archetype}}`;

      const colA = A.color;
      const colB = B.color === A.color ? "#1D5B9B" : B.color;
      const cats = ["PAINT SHARE", "CHAOS SHARE", "3PA RATE", "DEF STOP", "WIN RATE", "PAINT SHARE"];

      Plotly.newPlot("radarChart", [
        {{
          type: "scatterpolar", r: [...A.dna, A.dna[0]], theta: cats,
          fill: "toself", name: A.name,
          line: {{ color: colA, width: 2.5 }}, fillcolor: colA + "33"
        }},
        {{
          type: "scatterpolar", r: [...B.dna, B.dna[0]], theta: cats,
          fill: "toself", name: B.name,
          line: {{ color: colB, width: 2.5, dash: "dot" }}, fillcolor: colB + "26"
        }}
      ], {{
        paper_bgcolor: "#FCFBF8",
        font: {{ family: "IBM Plex Mono, monospace", color: "#141414", size: 10.5 }},
        polar: {{
          bgcolor: "#F7F4EE",
          radialaxis: {{ visible: true, range: [0, 105], showticklabels: false, gridcolor: "#D6CFC2" }},
          angularaxis: {{ gridcolor: "#D6CFC2", linecolor: "#141414" }}
        }},
        margin: {{ t: 36, r: 44, b: 36, l: 44 }},
        legend: {{ orientation: "h", y: -0.08 }}
      }}, plotCfg);

      const metrics = ["Fast Break Pts", "Turnover Pts", "Paint Pts", "Net Rating", "Points / Game"];
      const vA = [A.fb_pts, A.tov_pts, A.paint_pts, A.net_rtg, A.ppg];
      const vB = [B.fb_pts, B.tov_pts, B.paint_pts, B.net_rtg, B.ppg];

      Plotly.newPlot("barChart", [
        {{
          y: metrics, x: vA, name: A.name, type: "bar", orientation: "h",
          marker: {{ color: colA }}, text: vA.map(v => v.toFixed(1)), textposition: "outside"
        }},
        {{
          y: metrics, x: vB, name: B.name, type: "bar", orientation: "h",
          marker: {{ color: colB }}, text: vB.map(v => v.toFixed(1)), textposition: "outside"
        }}
      ], {{
        barmode: "group",
        paper_bgcolor: "#FCFBF8", plot_bgcolor: "#FCFBF8",
        font: {{ family: "IBM Plex Mono, monospace", color: "#141414", size: 11 }},
        margin: {{ t: 24, r: 42, b: 36, l: 112 }},
        xaxis: {{ gridcolor: "#ECE7DD", zerolinecolor: "#141414" }},
        yaxis: {{ showgrid: false }},
        legend: {{ orientation: "h", y: 1.1 }}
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
print(f"Generated {out_path} successfully!")