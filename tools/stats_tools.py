"""stats_tools.py — custom Python tools for the stats_agent.

These turn raw trial numbers into plain English for a non-statistician. Every function returns a
sentence-style string (never a bare number) because translating statistics into clear language is
the whole point of this agent. None of them overclaim.
"""

from __future__ import annotations

import math

from langchain_core.tools import tool


@tool
def calculate_nnt(control_event_rate: float, treatment_event_rate: float) -> str:
    """Compute Absolute Risk Reduction (ARR) and Number Needed to Treat (NNT) with a plain explanation.

    Both rates are proportions between 0 and 1 (e.g. 0.45 means 45% of people had the event).
    ARR = control_event_rate - treatment_event_rate; NNT = 1 / ARR. Use this when the user gives a
    control event rate and a treatment event rate and asks for the NNT or how many people must be
    treated to benefit one.

    Args:
        control_event_rate: Event proportion in the control arm (0–1).
        treatment_event_rate: Event proportion in the treatment arm (0–1).
    """
    # Accept percentages entered as 45 instead of 0.45, with a note.
    note = ""
    c, t = float(control_event_rate), float(treatment_event_rate)
    if c > 1 or t > 1:
        c, t = c / 100.0, t / 100.0
        note = " (I read your inputs as percentages and converted them to proportions.)"
    if not (0 <= c <= 1 and 0 <= t <= 1):
        return "Please give both event rates as proportions between 0 and 1 (e.g. 0.45 and 0.20)."

    arr = c - t
    if abs(arr) < 1e-9:
        return (f"The event rates are identical ({c:.0%} vs {t:.0%}), so the Absolute Risk Reduction is 0 "
                f"and the NNT is undefined — this treatment shows no benefit or harm on this outcome.{note}")
    if arr < 0:
        nnh = math.ceil(1 / abs(arr))
        return (f"The treatment arm had a HIGHER event rate ({t:.0%} vs {c:.0%}), so instead of a benefit "
                f"this is a harm. Absolute Risk Increase = {abs(arr):.0%}. Number Needed to Harm ≈ {nnh}: "
                f"about 1 extra person is harmed for every {nnh} treated.{note}")

    nnt = math.ceil(1 / arr)
    if nnt <= 5:
        strength = "a strong, practical effect for a dietary intervention"
    elif nnt <= 20:
        strength = "a moderate, plausibly worthwhile effect"
    else:
        strength = "a small effect — many people must switch for one to benefit"
    return (f"Absolute Risk Reduction = {arr:.0%} ({c:.0%} → {t:.0%}). NNT ≈ {nnt}: you would treat about "
            f"{nnt} people to get one additional good outcome compared with control. That is {strength}.{note}")


@tool
def interpret_odds_ratio(odds_ratio: float, outcome: str) -> str:
    """Translate an odds ratio (OR) into plain language for a given outcome.

    Use this when the user has an odds ratio and asks what it means (e.g. "our OR for Gas & Bloating
    is 3.77 — what does that mean?"). Explains direction (OR>1 = higher odds, OR<1 = lower odds,
    OR=1 = no difference) and rough magnitude, and notes that odds are not the same as probability.

    Args:
        odds_ratio: The odds ratio value (must be > 0).
        outcome: The outcome it refers to, e.g. "Gas & Bloating".
    """
    orv = float(odds_ratio)
    if orv <= 0:
        return "An odds ratio must be greater than 0. Please check the value."
    if abs(orv - 1) < 1e-9:
        return f"An odds ratio of 1.0 for {outcome} means no difference in odds between the two arms."

    if orv > 1:
        direction = "HIGHER"
        factor = orv
    else:
        direction = "LOWER"
        factor = 1 / orv  # express protective effects as an easy-to-read multiple

    if factor < 1.5:
        magnitude = "a small difference"
    elif factor < 2.5:
        magnitude = "a moderate difference"
    elif factor < 5:
        magnitude = "a fairly large difference"
    else:
        magnitude = "a very large difference"

    arm = "the exposed/first arm"
    return (f"An odds ratio of {orv:.2f} for {outcome} means about {factor:.1f}× {direction} odds of this "
            f"symptom in {arm} versus the comparison arm — {magnitude}. "
            f"Caution: odds are not the same as probability, and the OR doesn't tell you the baseline rate "
            f"or whether the result is statistically significant (check the p-value or confidence interval).")


@tool
def interpret_p_value(p_value: float, comparison: str) -> str:
    """Explain what a p-value means for a comparison, at the conventional 0.05 threshold.

    Use this when the user has a p-value and asks whether a result is significant or what it means.
    States significance vs 0.05, grades the strength of evidence, and cautions that statistical
    significance is not the same as practical importance. Does not overclaim.

    Args:
        p_value: The p-value (0–1).
        comparison: What was compared, e.g. "Belly Pain on beef vs whey".
    """
    p = float(p_value)
    if not (0 <= p <= 1):
        return "A p-value must be between 0 and 1. Please check the value."

    if p < 0.001:
        evidence = "very strong evidence against the idea of 'no difference'"
    elif p < 0.01:
        evidence = "strong evidence against 'no difference'"
    elif p < 0.05:
        evidence = "moderate evidence against 'no difference'"
    elif p < 0.10:
        evidence = "weak/suggestive evidence — it does not cross the usual line"
    else:
        evidence = "little to no evidence against 'no difference'"

    verdict = "statistically significant" if p < 0.05 else "not statistically significant"
    return (f"For {comparison}, p = {p:.4g}. At the standard 0.05 cutoff this is {verdict} ({evidence}). "
            f"Important caveats: a p-value does NOT tell you how big or important the effect is, and "
            f"'not significant' is not proof of 'no effect' — it can also mean the study was too small. "
            f"Always pair the p-value with the actual effect size (e.g. the change score or odds ratio).")


@tool
def change_score(baseline: float, endpoint: float) -> str:
    """Compute a change score (endpoint − baseline) and describe its size and direction.

    This is the study's primary 'change score' analysis for a single measure. Use it when the user
    gives a baseline value and an endpoint value and wants the change explained.

    Args:
        baseline: The starting value (e.g. baseline symptom score).
        endpoint: The ending value (e.g. end-of-arm symptom score).
    """
    b, e = float(baseline), float(endpoint)
    change = e - b
    if abs(change) < 1e-9:
        return f"No change: the value stayed at {b:g} from baseline to endpoint."

    direction = "increased" if change > 0 else "decreased"
    pct = f" ({abs(change) / abs(b) * 100:.0f}% relative change)" if b != 0 else ""
    return (f"The value {direction} by {abs(change):g} points, from {b:g} to {e:g}{pct}. "
            f"Whether that is good or bad depends on the measure: for a symptom score (higher = worse), "
            f"a decrease is an improvement and an increase is a worsening.")


if __name__ == "__main__":
    import config  # noqa: F401  (reconfigures stdout to UTF-8 for the console smoke test)

    print(calculate_nnt.invoke({"control_event_rate": 0.45, "treatment_event_rate": 0.20}))
    print()
    print(interpret_odds_ratio.invoke({"odds_ratio": 3.77, "outcome": "Gas & Bloating"}))
    print()
    print(interpret_p_value.invoke({"p_value": 0.004, "comparison": "Belly Pain on beef vs whey"}))
    print()
    print(change_score.invoke({"baseline": 6.0, "endpoint": 4.0}))
