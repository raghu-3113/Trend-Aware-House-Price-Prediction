"""Paris apartment market. All prices are EUR and areas are square metres."""

from pathlib import Path

SNAPSHOT = Path(__file__).resolve().parents[1] / "models/paris-v1.json"
BANDS = ((15, 29), (30, 49), (50, 79), (80, 150))


def estimate(snapshot: dict, district: int, area: int) -> tuple[float, float, float]:
    """Estimate a qualifying sale using the latest size and district median."""
    if not 1 <= district <= 20 or not 15 <= area <= 150:
        raise ValueError("Expected a Paris district and 15–150 m²")
    band = next(i for i, (low, high) in enumerate(BANDS) if low <= area <= high)
    rate = snapshot["districts"][str(district)]["rates"][band]
    width = snapshot["latest"]["radius"]
    return area * rate, area * max(0, rate - width), area * (rate + width)
