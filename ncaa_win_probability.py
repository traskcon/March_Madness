"""
NCAA Basketball Win Probability Predictor
==========================================
Uses historical regular season & tournament data to train an XGBoost
model that predicts win probability for any matchup between two teams.

Supports both Men's (M) and Women's (W) tournaments.

Usage
-----
    # Run standalone demo:
    python ncaa_win_probability.py

    # Or import as a module:
    from ncaa_win_probability import NCAAWinPredictor

    predictor = NCAAWinPredictor(gender="M", data_dir="/path/to/csvs")
    prob = predictor.predict(1181, 1246)          # by TeamID
    prob = predictor.predict("Duke", "Gonzaga")   # by name (requires MTeams.csv)

Required CSV files (place in same folder as this script, or set data_dir):
    MNCAATourneyCompactResults.csv      WNCAATourneyCompactResults.csv
    MNCAATourneyDetailedResults.csv     WNCAATourneyDetailedResults.csv
    MRegularSeasonCompactResults.csv    WRegularSeasonCompactResults.csv
    MRegularSeasonDetailedResults.csv   WRegularSeasonDetailedResults.csv

Optional (enables name-based lookup):
    MTeams.csv  /  WTeams.csv
"""

import os
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ── Backend selection ────────────────────────────────────────────────────────
try:
    from xgboost import XGBClassifier
    _BACKEND = "xgboost"
    _MODEL_PARAMS = dict(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        gamma=1.0,
        reg_alpha=0.1,
        reg_lambda=1.0,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
except ImportError:
    # Leaner GBM fallback to keep training time reasonable
    from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier
    _BACKEND = "sklearn-gbm"
    _MODEL_PARAMS = dict(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.8,
        min_samples_leaf=20,
        random_state=42,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

_BOX_SCORE_COLS = [
    "FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA",
    "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF",
]

# Per-team season-average features fed to the model
FEATURE_STATS = [
    "WinPct",     # win percentage
    "PointDiff",  # avg scoring margin
    "PPG",        # points per game
    "OppPPG",     # opponent points per game (defense)
    "eFGPct",     # effective field-goal %
    "FG3Pct",     # 3-point %
    "FTPct",      # free-throw %
    "FTRate",     # free-throw rate (FTA / FGA)
    "TOVRate",    # turnover rate (TO / possessions)
    "ORRate",     # offensive rebound rate
    "AstRate",    # assist rate (Ast / FGM)
    "BlkRate",    # block rate (Blk / opp FGA)
    "StlRate",    # steal rate (Stl / opp FGA)
    "Pace",       # estimated possessions per game
]


# ─────────────────────────────────────────────────────────────────────────────
# Path resolution
# ─────────────────────────────────────────────────────────────────────────────

def _auto_data_dir() -> str:
    """Locate data CSVs: env var → cwd → script directory."""
    sentinel = "MRegularSeasonCompactResults.csv"
    env = os.environ.get("NCAA_DATA_DIR", "")
    if env and os.path.exists(os.path.join(env, sentinel)):
        return env
    cwd = os.getcwd()
    if os.path.exists(os.path.join(cwd, sentinel)):
        return cwd
    return os.path.dirname(os.path.abspath(__file__))


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────────────────────

def _possessions(fga, off_reb, to, fta):
    """Oliver formula: FGA - OR + TO + 0.44*FTA."""
    return fga - off_reb + to + 0.44 * fta


def build_team_season_stats(detailed: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-team per-season stats from detailed game logs.
    Returns a DataFrame indexed by (Season, TeamID).
    """
    halves = []
    for prefix, opp, result in [("W", "L", 1), ("L", "W", 0)]:
        rename = {
            f"{prefix}TeamID": "TeamID",
            f"{prefix}Score":  "Score",
            f"{opp}Score":     "OppScore",
        }
        for col in _BOX_SCORE_COLS:
            rename[f"{prefix}{col}"] = col
            rename[f"{opp}{col}"]    = f"Opp{col}"

        keep = (
            ["Season", "TeamID", "Score", "OppScore"]
            + _BOX_SCORE_COLS
            + [f"Opp{c}" for c in _BOX_SCORE_COLS]
        )
        sub = detailed.rename(columns=rename)[keep].copy()
        sub["Win"] = result
        halves.append(sub)

    games = pd.concat(halves, ignore_index=True)

    agg_dict = {"Games": ("Win", "count"), "Wins": ("Win", "sum"),
                "PPG": ("Score", "mean"), "OppPPG": ("OppScore", "mean")}
    for c in _BOX_SCORE_COLS:
        agg_dict[c]        = (c,        "mean")
        agg_dict[f"Opp{c}"] = (f"Opp{c}", "mean")

    agg = games.groupby(["Season", "TeamID"]).agg(**agg_dict).reset_index()

    agg["WinPct"]    = agg["Wins"] / agg["Games"]
    agg["PointDiff"] = agg["PPG"] - agg["OppPPG"]

    agg["FGPct"]  = np.where(agg["FGA"]  > 0, agg["FGM"]  / agg["FGA"],  0)
    agg["FG3Pct"] = np.where(agg["FGA3"] > 0, agg["FGM3"] / agg["FGA3"], 0)
    agg["FTPct"]  = np.where(agg["FTA"]  > 0, agg["FTM"]  / agg["FTA"],  0)
    agg["eFGPct"] = np.where(agg["FGA"]  > 0,
                             (agg["FGM"] + 0.5 * agg["FGM3"]) / agg["FGA"], 0)
    agg["FTRate"] = np.where(agg["FGA"]  > 0, agg["FTA"]  / agg["FGA"],  0)

    agg["Pace"]    = _possessions(agg["FGA"], agg["OR"], agg["TO"], agg["FTA"])
    agg["TOVRate"] = np.where(agg["Pace"]   > 0, agg["TO"]  / agg["Pace"],   0)
    agg["ORRate"]  = np.where(agg["OR"] + agg["OppOR"] > 0,
                              agg["OR"] / (agg["OR"] + agg["OppOR"]), 0)
    agg["AstRate"] = np.where(agg["FGM"]    > 0, agg["Ast"] / agg["FGM"],    0)
    agg["BlkRate"] = np.where(agg["OppFGA"] > 0, agg["Blk"] / agg["OppFGA"], 0)
    agg["StlRate"] = np.where(agg["OppFGA"] > 0, agg["Stl"] / agg["OppFGA"], 0)

    return agg.set_index(["Season", "TeamID"])


def matchup_features(stats_a: pd.Series, stats_b: pd.Series) -> np.ndarray:
    """
    Feature vector = [A_stats | B_stats | A-B differentials].
    Gives the model both absolute quality signals and relative advantage.
    """
    a    = stats_a[FEATURE_STATS].values.astype(np.float32)
    b    = stats_b[FEATURE_STATS].values.astype(np.float32)
    return np.concatenate([a, b, a - b])


def build_training_data(
    team_stats: pd.DataFrame,
    tourney:    pd.DataFrame,
    regular:    pd.DataFrame,
    tourney_weight:         float = 3.0,
    max_regular_rows:       int   = 60_000,
) -> tuple:
    """
    Build (X, y, sample_weights) for model training.

    Tournament games are up-weighted as the primary target distribution.
    Regular-season rows are capped to keep training time manageable.
    Each game is added twice (winner view + loser view) for symmetry.
    """
    X_rows, y_rows, w_rows = [], [], []

    def _add(df: pd.DataFrame, weight: float):
        for _, row in df.iterrows():
            s, w_id, l_id = row["Season"], row["WTeamID"], row["LTeamID"]
            if (s, w_id) not in team_stats.index:
                continue
            if (s, l_id) not in team_stats.index:
                continue
            ws = team_stats.loc[(s, w_id)]
            ls = team_stats.loc[(s, l_id)]
            X_rows.append(matchup_features(ws, ls)); y_rows.append(1); w_rows.append(weight)
            X_rows.append(matchup_features(ls, ws)); y_rows.append(0); w_rows.append(weight)

    _add(tourney, tourney_weight)
    reg_sample = regular.sample(n=min(max_regular_rows, len(regular)), random_state=42)
    _add(reg_sample, 1.0)

    return (
        np.array(X_rows, dtype=np.float32),
        np.array(y_rows, dtype=np.int32),
        np.array(w_rows, dtype=np.float32),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Predictor
# ─────────────────────────────────────────────────────────────────────────────

class NCAAWinPredictor:
    """
    NCAA basketball win-probability predictor.

    Parameters
    ----------
    gender : "M" or "W"
    data_dir : str, optional
        Path to the directory containing CSV files.
        Auto-detected if not provided (checks cwd, then script dir).
    tourney_weight : float
        How much more to weight tournament vs. regular-season games.
    """

    def __init__(
        self,
        gender:         str   = "M",
        data_dir:       str   = './Data',
        tourney_weight: float = 3.0,
    ):
        if gender not in ("M", "W"):
            raise ValueError("gender must be 'M' or 'W'")
        self.gender         = gender
        self.data_dir       = data_dir or _auto_data_dir()
        self.tourney_weight = tourney_weight

        self.model:      object         = None
        self.scaler:     StandardScaler = StandardScaler()
        self.team_stats: pd.DataFrame   = None

        self._name_to_id: dict[str, int] = {}
        self._id_to_name: dict[int, str] = {}

        self._load_data()
        self.train()

    # ── I/O ──────────────────────────────────────────────────────────────────

    def _csv(self, name: str) -> str:
        return os.path.join(self.data_dir, name)

    def _load_data(self):
        g = self.gender
        self._tourney_compact  = pd.read_csv(self._csv(f"{g}NCAATourneyCompactResults.csv"))
        self._tourney_detailed = pd.read_csv(self._csv(f"{g}NCAATourneyDetailedResults.csv"))
        self._reg_compact      = pd.read_csv(self._csv(f"{g}RegularSeasonCompactResults.csv"))
        self._reg_detailed     = pd.read_csv(self._csv(f"{g}RegularSeasonDetailedResults.csv"))

        teams_path = self._csv(f"{g}Teams.csv")
        if os.path.exists(teams_path):
            teams    = pd.read_csv(teams_path)
            name_col = "TeamName" if "TeamName" in teams.columns else teams.columns[1]
            self._name_to_id = {str(r[name_col]).lower(): int(r["TeamID"])
                                 for _, r in teams.iterrows()}
            self._id_to_name = {int(r["TeamID"]): str(r[name_col])
                                 for _, r in teams.iterrows()}
        else:
            all_ids = (set(self._tourney_compact["WTeamID"]) |
                       set(self._tourney_compact["LTeamID"]) |
                       set(self._reg_compact["WTeamID"])     |
                       set(self._reg_compact["LTeamID"]))
            self._name_to_id = {str(i): i for i in all_ids}
            self._id_to_name = {i: str(i) for i in all_ids}

        print(f"[{g}] {len(self._tourney_compact):,} tourney games | "
              f"{len(self._reg_compact):,} regular-season games | "
              f"{len(self._id_to_name):,} teams")

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, verbose: bool = True):
        """Compute team stats and fit the predictive model."""
        g = self.gender
        if verbose:
            print(f"[{g}] Computing team-season stats …")

        combined        = pd.concat([self._reg_detailed, self._tourney_detailed],
                                    ignore_index=True)
        self.team_stats = build_team_season_stats(combined)

        if verbose:
            print(f"[{g}] Building training matchups …")

        X, y, w = build_training_data(
            self.team_stats, self._tourney_compact, self._reg_compact,
            tourney_weight=self.tourney_weight,
        )

        X_tr, X_val, y_tr, y_val, w_tr, _ = train_test_split(
            X, y, w, test_size=0.15, random_state=42, stratify=y
        )
        X_tr_sc  = self.scaler.fit_transform(X_tr)
        X_val_sc = self.scaler.transform(X_val)

        if verbose:
            print(f"[{g}] Training {_BACKEND} on "
                  f"{len(y_tr):,} samples ({len(y_val):,} held out) …")

        self.model = XGBClassifier(**_MODEL_PARAMS)
        self.model.fit(X_tr_sc, y_tr, sample_weight=w_tr)

        proba   = self.model.predict_proba(X_val_sc)[:, 1]
        val_ll  = log_loss(y_val, proba)
        val_auc = roc_auc_score(y_val, proba)

        if verbose:
            print(f"[{g}] Holdout  log-loss: {val_ll:.4f}  |  AUC: {val_auc:.4f}")
            print(f"[{g}] Model ready ✓\n")

    # ── Resolution helpers ───────────────────────────────────────────────────

    def _resolve(self, team) -> int:
        """Return TeamID from a name string or numeric ID."""
        if isinstance(team, (int, np.integer)):
            return int(team)
        key = str(team).strip().lower()
        if key in self._name_to_id:
            return self._name_to_id[key]
        matches = [k for k in self._name_to_id if key in k]
        if len(matches) == 1:
            return self._name_to_id[matches[0]]
        if len(matches) > 1:
            opts = [self._id_to_name[self._name_to_id[m]] for m in matches[:8]]
            raise ValueError(f"Ambiguous team '{team}'. Matches: {opts}")
        raise ValueError(
            f"Team '{team}' not found.  "
            "Pass a numeric TeamID, or provide MTeams.csv / WTeams.csv for name lookup."
        )

    def _get_stats(self, team_id: int, season):
        """Return (stats_series, actual_season) closest to the requested season."""
        df    = self.team_stats.reset_index()
        avail = df[df["TeamID"] == team_id]["Season"].values
        if len(avail) == 0:
            raise ValueError(f"No data for TeamID {team_id}.")
        s = int(avail.max()) if season is None \
            else int(avail[np.argmin(np.abs(avail - season))])
        return self.team_stats.loc[(s, team_id)], s

    # ── Public API ───────────────────────────────────────────────────────────

    def predict(self, team_a, team_b, season=None, verbose: bool = True) -> float:
        """
        Win probability of team_a beating team_b.

        Parameters
        ----------
        team_a, team_b : str or int
            Team name (requires Teams.csv) or numeric TeamID.
        season : int, optional
            Pull stats from this season (most recent if None).
        verbose : bool
            Print a formatted matchup summary.

        Returns
        -------
        float — win probability for team_a, between 0 and 1
        """
        id_a = self._resolve(team_a)
        id_b = self._resolve(team_b)
        sa, szn_a = self._get_stats(id_a, season)
        sb, szn_b = self._get_stats(id_b, season)

        feat = matchup_features(sa, sb).reshape(1, -1)
        prob = float(self.model.predict_proba(self.scaler.transform(feat))[0, 1])

        if verbose:
            na = self._id_to_name.get(id_a, str(id_a))
            nb = self._id_to_name.get(id_b, str(id_b))
            _print_matchup(na, nb, prob, sa, sb, szn_a, szn_b)

        return prob

    def predict_bracket(self, matchups: list, season=None) -> pd.DataFrame:
        """
        Predict win probabilities for a list of (team_a, team_b) matchups.

        Returns pd.DataFrame with columns: TeamA, TeamB, WinProbA, WinProbB
        """
        records = []
        for ta, tb in matchups:
            p  = self.predict(ta, tb, season=season, verbose=False)
            na = self._id_to_name.get(self._resolve(ta), str(ta))
            nb = self._id_to_name.get(self._resolve(tb), str(tb))
            records.append({"TeamA": na, "TeamB": nb,
                            "WinProbA": round(p, 4), "WinProbB": round(1 - p, 4)})
        return pd.DataFrame(records)
    
    def predict_all_matchups(self, games: pd.DataFrame, season=2026) -> pd.DataFrame:
        """
        Predict win probabilities for all possible matchups. Required for Kaggle March Madness submission
        
        Returns pd.DataFrame with columns: TeamA, TeamB, WinProbA
        """
        preds = []
        for _, row in games.iterrows():
            parts = row['ID'].split("_")
            t1, t2 = int(parts[1]), int(parts[2])
            p = self.predict(t1, t2, season=season, verbose=False)
            preds.append(p)
        games["Pred"] = preds
        return games

    def top_teams(self, season=None, n: int = 25) -> pd.DataFrame:
        """
        Rank all teams in a given season by predicted win probability
        against a league-average opponent.

        Returns pd.DataFrame sorted descending by PredScore.
        """
        df = self.team_stats.reset_index()
        df = df[df["Season"] == (season if season else df["Season"].max())]
        avg = df[FEATURE_STATS].mean()

        records = []
        for _, row in df.iterrows():
            feat = matchup_features(row[FEATURE_STATS], avg).reshape(1, -1)
            p    = float(self.model.predict_proba(self.scaler.transform(feat))[0, 1])
            records.append({
                "TeamID":    int(row["TeamID"]),
                "TeamName":  self._id_to_name.get(int(row["TeamID"]), str(int(row["TeamID"]))),
                "Season":    int(row["Season"]),
                "WinPct":    round(row["WinPct"],    3),
                "PointDiff": round(row["PointDiff"], 1),
                "eFGPct":    round(row["eFGPct"],    3),
                "PPG":       round(row["PPG"],        1),
                "PredScore": round(p,                 4),
            })

        return (pd.DataFrame(records)
                  .sort_values("PredScore", ascending=False)
                  .head(n)
                  .reset_index(drop=True))

    def feature_importance(self) -> pd.DataFrame:
        """Return feature importances ranked descending."""
        names = (
            [f"A_{s}"  for s in FEATURE_STATS]
            + [f"B_{s}" for s in FEATURE_STATS]
            + [f"D_{s}" for s in FEATURE_STATS]   # D = differential A-B
        )
        if hasattr(self.model, "feature_importances_"):
            imps = self.model.feature_importances_
        else:
            imps = [np.nan] * len(names)
        return (pd.DataFrame({"feature": names, "importance": imps})
                  .sort_values("importance", ascending=False)
                  .reset_index(drop=True))


# ─────────────────────────────────────────────────────────────────────────────
# Pretty-print helpers
# ─────────────────────────────────────────────────────────────────────────────

def _bar(p: float, w: int = 34) -> str:
    n = round(p * w)
    return "█" * n + "░" * (w - n)


def _print_matchup(na, nb, prob, sa, sb, szn_a, szn_b):
    W = 66
    print("\n" + "═" * W)
    print(f"{'  NCAA WIN PROBABILITY':^{W}}")
    print("═" * W)
    print(f"  {na:<26}  vs  {nb}")
    print(f"  ({szn_a} stats)                    ({szn_b} stats)")
    print("─" * W)
    print(f"  {na:<24}  {prob:>5.1%}  {_bar(prob)}")
    print(f"  {nb:<24}  {1-prob:>5.1%}  {_bar(1-prob)}")
    print("─" * W)

    def _row(label, va, vb, fmt=".3f"):
        va, vb = float(va), float(vb)
        edge = "◀ " if va > vb else ("  " if va == vb else "  ")
        return f"  {label:<18} {format(va, fmt):>8}  {edge}  {format(vb, fmt):>8}"

    print(_row("Win %",         sa["WinPct"],    sb["WinPct"]))
    print(_row("Pt Diff/g",     sa["PointDiff"], sb["PointDiff"], ".1f"))
    print(_row("PPG",           sa["PPG"],       sb["PPG"],       ".1f"))
    print(_row("Opp PPG",       sa["OppPPG"],    sb["OppPPG"],    ".1f"))
    print(_row("eFG%",          sa["eFGPct"],    sb["eFGPct"]))
    print(_row("3PT%",          sa["FG3Pct"],    sb["FG3Pct"]))
    print(_row("FT%",           sa["FTPct"],     sb["FTPct"]))
    print(_row("Off Reb Rate",  sa["ORRate"],    sb["ORRate"]))
    print(_row("Turnover Rate", sa["TOVRate"],   sb["TOVRate"]))
    print("═" * W + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 66)
    print(f"  NCAA Win Probability Predictor  [backend: {_BACKEND}]")
    print("=" * 66 + "\n")

    # ── Men's ────────────────────────────────────────────────────────────────
    men = NCAAWinPredictor(gender="M")

    print("── Men's Top 15 Teams (most recent season) ──────────────────")
    print(men.top_teams(n=15).to_string(index=False))
    print()

    # Kaggle Kaggle March Madness TeamIDs (consistent across all seasons):
    #   1112=Arizona  1163=Connecticut(UConn)  1181=Duke  1211=Florida
    #   1246=Gonzaga  1277=Kansas  1314=North Carolina  1393=UCLA
    print("── Example matchups ─────────────────────────────────────────")
    men.predict(1181, 1246)   # Duke vs Gonzaga
    men.predict(1277, 1314)   # Kansas vs North Carolina

    print("── Bracket summary ──────────────────────────────────────────")
    bracket = men.predict_bracket(
        [(1181, 1246), (1277, 1314), (1112, 1393), (1163, 1211)]
    )
    print(bracket.to_string(index=False))
    print()

    # ── Women's ──────────────────────────────────────────────────────────────
    women = NCAAWinPredictor(gender="W")

    print("── Women's Top 15 Teams (most recent season) ────────────────")
    print(women.top_teams(n=15).to_string(index=False))
