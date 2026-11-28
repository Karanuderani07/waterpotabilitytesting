"""Single source of truth for schema, seeds and reference limits."""

from __future__ import annotations

SEED = 42
TARGET = "Potability"

RAW_FEATURES: list[str] = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

# Physically plausible bounds, used for API input validation (not for clipping training data).
PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
    "ph": (0.0, 14.0),
    "Hardness": (0.0, 1000.0),
    "Solids": (0.0, 100_000.0),
    "Chloramines": (0.0, 30.0),
    "Sulfate": (0.0, 2000.0),
    "Conductivity": (0.0, 3000.0),
    "Organic_carbon": (0.0, 60.0),
    "Trihalomethanes": (0.0, 400.0),
    "Turbidity": (0.0, 50.0),
}

# Reference limits from WHO / US EPA drinking-water guidance, used for transparent
# rule-based flags. They are *context*, not ground truth for the dataset labels.
# name: (lower, upper, short description)
GUIDELINES: dict[str, tuple[float | None, float | None, str]] = {
    "ph": (6.5, 8.5, "pH outside 6.5-8.5 (EPA secondary range)"),
    "Chloramines": (None, 4.0, "Chloramines above 4 mg/L (EPA MRDL)"),
    "Trihalomethanes": (None, 80.0, "Trihalomethanes above 80 ug/L (EPA MCL)"),
    "Turbidity": (None, 5.0, "Turbidity above 5 NTU (WHO upper limit)"),
    "Sulfate": (None, 250.0, "Sulfate above 250 mg/L (EPA secondary, taste)"),
}
