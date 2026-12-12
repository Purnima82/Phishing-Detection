"""Feature schema: which columns exist and which ones the live scanner can truly compute.

IMPORTANT (train/serve skew)
----------------------------
The UCI dataset contains 30 features that were extracted from the *page content and
third-party services* by the dataset authors. `feature_engineering.py` re-implements
them at request time, but 13 of the 30 cannot be computed without fetching the page
or calling paid APIs, so the live extractor returns a hard-coded constant for them, and
Abnormal_URL is constant by construction (14 columns in total).
A model trained on the real values of those columns therefore sees uninformative
inputs in production. `tests/test_features.py` verifies this list stays correct.
"""
from __future__ import annotations

from feature_engineering import FEATURE_COLUMNS

TARGET = "Result"      # original label column: -1 = phishing, 1 = legitimate
LABEL = "label"        # cleaned label: 1 = phishing, 0 = legitimate

STUBBED_FEATURES: list[str] = [
    "Favicon", "Request_URL", "URL_of_Anchor", "Links_in_tags", "SFH",
    "on_mouseover", "RightClick", "popUpWidnow", "Iframe",
    "web_traffic", "Page_Rank", "Google_Index", "Links_pointing_to_page",
    "Abnormal_URL",  # live check is `netloc in url`, which is always true -> constant
]
LIVE_FEATURES: list[str] = [c for c in FEATURE_COLUMNS if c not in STUBBED_FEATURES]

VARIANTS: dict[str, list[str]] = {"full": list(FEATURE_COLUMNS), "live": LIVE_FEATURES}
VALID_VALUES = {-1, 0, 1}


def columns_for(variant: str) -> list[str]:
    try:
        return VARIANTS[variant]
    except KeyError:
        raise ValueError(f"Unknown model variant {variant!r}; choose from {sorted(VARIANTS)}") from None
