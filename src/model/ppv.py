"""
Positive predictive value math (the honesty beat).

PPV = (sens * prev) / (sens * prev + (1 - spec) * (1 - prev))

Even with a "good" classifier (~85% sens/spec), at the real-world base rate of
undiagnosed dementia (~3.6-8%), most positive flags are NOT true positives.
This is exactly why Canary only ever recommends a look, never a diagnosis.
"""

from __future__ import annotations

from src import config


def ppv(sensitivity: float, specificity: float, prevalence: float) -> float:
    tp = sensitivity * prevalence
    fp = (1.0 - specificity) * (1.0 - prevalence)
    return tp / (tp + fp) if (tp + fp) > 0 else float("nan")


def ppv_range() -> tuple[float, float]:
    """Return (low, high) PPV across the base-rate range in config."""
    p = config.PPV
    hi = ppv(p["sensitivity"], p["specificity"], p["base_rate_high"])
    lo = ppv(p["sensitivity"], p["specificity"], p["base_rate_low"])
    return lo, hi


def ppv_summary() -> dict:
    lo, hi = ppv_range()
    return {
        "sensitivity": config.PPV["sensitivity"],
        "specificity": config.PPV["specificity"],
        "base_rate_low": config.PPV["base_rate_low"],
        "base_rate_high": config.PPV["base_rate_high"],
        "ppv_low": round(lo, 3),
        "ppv_high": round(hi, 3),
        "ppv_low_pct": round(lo * 100),
        "ppv_high_pct": round(hi * 100),
        "plain_language": config.PPV_PLAIN_LANGUAGE,
    }


if __name__ == "__main__":
    s = ppv_summary()
    print("PPV honesty math:")
    print(f"  sens={s['sensitivity']}, spec={s['specificity']}")
    print(f"  base rate {s['base_rate_low']*100:.1f}% -> PPV {s['ppv_high_pct']}%")
    print(f"  base rate {s['base_rate_high']*100:.1f}% -> PPV {s['ppv_low_pct']}%")
    print(f"  => real-world PPV ~= {s['ppv_low_pct']}-{s['ppv_high_pct']}%")
