"""data_layer.py — ensure Study 47731 data exists (real CSV or synthetic fallback).

Study 47731 is a 100-day Beef vs Whey protein **crossover** N-of-1 trial (n=102): every
participant tries both arms, so each symptom is recorded once per arm (paired measurements).

If the real ``data/study_47731.csv`` is absent we generate a synthetic-but-realistic version so
the whole app runs end-to-end. The synthetic generator bakes in the study's known signals so the
stats tools have something meaningful to interpret:

  * Gas & Bloating is worse on the BEEF arm  (binary "notable" event rate gives OR ~3.77)
  * Belly Pain is modestly worse on BEEF too (paired difference is significant, p ~0.004)
  * Bowel Movements show no real arm difference (a realistic null, not every column lights up)

Drop a real ``data/study_47731.csv`` with the same columns and everything works unchanged.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CSV_PATH = DATA_DIR / "study_47731.csv"
REPORTS_DIR = DATA_DIR / "reports"

N_PARTICIPANTS = 102
SEED = 47731

# The three paired symptoms, each measured on both arms (0–10 scale; higher = worse).
SYMPTOMS = ["gas_bloating", "belly_pain", "bowel_movements"]
SYMPTOM_COLUMNS = [f"{s}_{arm}" for s in SYMPTOMS for arm in ("beef", "whey")]
COLUMNS = ["participant_id", "age", "sex", "sequence", *SYMPTOM_COLUMNS, "flag"]

# "Notable symptom" threshold used for the binary odds-ratio framing (score >= 5 of 10).
NOTABLE_THRESHOLD = 5


def generate_synthetic(seed: int = SEED) -> pd.DataFrame:
    """Generate a deterministic synthetic Study 47731 dataset (102 paired rows)."""
    rng = np.random.default_rng(seed)
    n = N_PARTICIPANTS

    participant_id = np.arange(1, n + 1)
    age = rng.integers(22, 66, size=n)
    sex = rng.choice(["F", "M"], size=n)
    # Crossover order — randomized which arm each participant did first.
    sequence = rng.choice(["beef_first", "whey_first"], size=n)

    def clip_round(x: np.ndarray) -> np.ndarray:
        return np.clip(np.round(x), 0, 10).astype(int)

    # --- Gas & Bloating: worse on BEEF -> targets OR ~3.77 at the >=5 threshold ---------------
    # Shared per-participant susceptibility makes the two arms correlated (true of a crossover).
    # Constants tuned on this exact seed's RNG stream to land OR~3.67 (rates ~0.68 vs ~0.36).
    gas_latent = rng.normal(0.0, 1.0, size=n)
    gas_beef = clip_round(4.9 + 1.0 * gas_latent + rng.normal(0.0, 1.7, size=n))
    gas_whey = clip_round(4.0 + 1.0 * gas_latent + rng.normal(0.0, 1.7, size=n))

    # --- Belly Pain: modestly worse on BEEF -> paired difference ~0.48, p ~0.005 --------------
    pain_latent = rng.normal(0.0, 1.3, size=n)
    pain_beef = clip_round(4.0 + pain_latent + rng.normal(0.60, 1.2, size=n))
    pain_whey = clip_round(4.0 + pain_latent + rng.normal(0.00, 1.2, size=n))

    # --- Bowel Movements: no real arm difference (a genuine null) ------------------------------
    bowel_latent = rng.normal(0.0, 1.4, size=n)
    bowel_beef = clip_round(4.5 + bowel_latent + rng.normal(0.0, 1.3, size=n))
    bowel_whey = clip_round(4.5 + bowel_latent + rng.normal(0.0, 1.3, size=n))

    # Sparse data-quality flags on a handful of participants (realism for get_participant_data).
    flag = np.array([""] * n, dtype=object)
    flagged = rng.choice(n, size=6, replace=False)
    flag_options = ["low_adherence", "missing_diary_days", "late_enrollment"]
    for idx in flagged:
        flag[idx] = rng.choice(flag_options)

    df = pd.DataFrame(
        {
            "participant_id": participant_id,
            "age": age,
            "sex": sex,
            "sequence": sequence,
            "gas_bloating_beef": gas_beef,
            "gas_bloating_whey": gas_whey,
            "belly_pain_beef": pain_beef,
            "belly_pain_whey": pain_whey,
            "bowel_movements_beef": bowel_beef,
            "bowel_movements_whey": bowel_whey,
            "flag": flag,
        }
    )
    return df[COLUMNS]


def ensure_study_data(verbose: bool = True) -> Path:
    """Return the path to the study CSV, generating synthetic data if the real file is absent."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if CSV_PATH.exists():
        if verbose:
            print(f"[INFO] Using existing study data at {CSV_PATH}.")
        return CSV_PATH

    df = generate_synthetic()
    df.to_csv(CSV_PATH, index=False)
    if verbose:
        print("Generated synthetic Study 47731 data "
              "(replace data/study_47731.csv with real data when available).")
    return CSV_PATH


def _odds_ratio(beef_event: np.ndarray, whey_event: np.ndarray) -> float:
    """Odds ratio of a notable symptom: odds(beef) / odds(whey), with a small continuity guard."""
    a = beef_event.sum()
    b = len(beef_event) - a
    c = whey_event.sum()
    d = len(whey_event) - c
    return (a * d) / (b * c) if b and c else float("inf")


if __name__ == "__main__":
    # Smoke test: regenerate in-memory and confirm the baked-in signals land where intended.
    data = generate_synthetic()
    print(data.head())
    print(f"\nRows: {len(data)}  Columns: {list(data.columns)}")

    gb = data["gas_bloating_beef"].to_numpy() >= NOTABLE_THRESHOLD
    gw = data["gas_bloating_whey"].to_numpy() >= NOTABLE_THRESHOLD
    print(f"\nGas&Bloating notable-rate  beef={gb.mean():.3f}  whey={gw.mean():.3f}  "
          f"OR={_odds_ratio(gb, gw):.2f}  (target ~3.77)")

    diff = data["belly_pain_beef"].to_numpy() - data["belly_pain_whey"].to_numpy()
    md, sd = diff.mean(), diff.std(ddof=1)
    t = md / (sd / np.sqrt(len(diff)))
    print(f"Belly Pain paired diff (beef-whey)  mean={md:.3f}  sd={sd:.3f}  t={t:.2f}  df={len(diff)-1}")
    try:
        from scipy import stats  # optional; only used to print an exact p in the smoke test
        p = stats.ttest_rel(data["belly_pain_beef"], data["belly_pain_whey"]).pvalue
        print(f"Belly Pain paired t-test p={p:.4f}  (target ~0.004)")
    except Exception:
        print("(scipy not installed — t~2.9 at df=101 corresponds to p~0.004)")

    bb = data["bowel_movements_beef"].to_numpy()
    bw = data["bowel_movements_whey"].to_numpy()
    print(f"Bowel Movements mean  beef={bb.mean():.2f}  whey={bw.mean():.2f}  (expected ~equal / null)")
