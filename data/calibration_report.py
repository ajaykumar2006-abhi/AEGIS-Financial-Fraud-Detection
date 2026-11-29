"""Render AEGIS calibration evidence from the trained artifact.

Writes ``assets/calibration_reliability.png`` (a reliability diagram with the
validation and test partitions side by side) and prints the probability metrics
that are stored in ``models/model_metadata.json``.

Run from the AEGIS project folder: python data/calibration_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from model import load_artifact  # noqa: E402
from utils import probability_metrics, reliability_bins  # noqa: E402

WIDTH, HEIGHT = 1100, 520
MARGIN_LEFT, MARGIN_RIGHT, MARGIN_TOP, MARGIN_BOTTOM = 90, 40, 70, 80
BACKGROUND = "#08111F"
SURFACE = "#111C2E"
GRID = "#26374F"
TEXT = "#E6EEF8"
MUTED = "#8FA3BA"
CYAN = "#22D3EE"
EMERALD = "#10B981"


def _axes(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int) -> None:
    draw.rectangle([x0, y0, x1, y1], fill=SURFACE)
    for step in range(0, 11):
        x = x0 + (x1 - x0) * step / 10
        y = y1 - (y1 - y0) * step / 10
        draw.line([x, y0, x, y1], fill=GRID, width=1)
        draw.line([x0, y, x1, y], fill=GRID, width=1)


def _plot(draw: ImageDraw.ImageDraw, bins: list[dict], x0: int, y0: int, x1: int, y1: int, color: str) -> None:
    points = [
        (
            x0 + (x1 - x0) * row["mean_predicted"],
            y1 - (y1 - y0) * row["observed_rate"],
        )
        for row in bins
        if row["count"] >= 5 and row["mean_predicted"] is not None and row["observed_rate"] is not None
    ]
    if len(points) > 1:
        draw.line(points, fill=color, width=3)
    for x, y in points:
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=color)
    draw.line([x0, y1, x1, y0], fill=MUTED, width=1)


def main() -> None:
    artifact = load_artifact()
    evaluation = artifact["evaluation"]
    report = artifact["calibration_report"]
    partitions = [
        ("Validation (calibration data)", evaluation["y_validation"], evaluation["logistic_validation_scores"], CYAN),
        ("Test (untouched holdout)", evaluation["y_test"], evaluation["selected_test_scores"], EMERALD),
    ]

    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.load_default(size=22)
    label_font = ImageFont.load_default(size=14)
    small_font = ImageFont.load_default(size=12)

    draw.text((MARGIN_LEFT, 22), "AEGIS calibration reliability", font=title_font, fill=TEXT)
    draw.text(
        (MARGIN_LEFT, 48),
        f"Method: {report['selected_method']} · bins with at least five transactions · perfect calibration is the diagonal",
        font=small_font,
        fill=MUTED,
    )

    panel_width = (WIDTH - MARGIN_LEFT - MARGIN_RIGHT - 60) // 2
    summary = {}
    for index, (name, y_true, scores, color) in enumerate(partitions):
        x0 = MARGIN_LEFT + index * (panel_width + 60)
        x1 = x0 + panel_width
        y0, y1 = MARGIN_TOP + 30, HEIGHT - MARGIN_BOTTOM
        bins = reliability_bins(y_true, scores)
        _axes(draw, x0, y0, x1, y1)
        _plot(draw, bins, x0, y0, x1, y1, color)
        draw.text((x0, y0 - 24), name, font=label_font, fill=TEXT)
        metrics = probability_metrics(y_true, scores)
        summary[name] = metrics
        draw.text(
            (x0, y1 + 12),
            f"Brier {metrics['brier']:.4f}   Log loss {metrics['log_loss']:.4f}   ECE {metrics['ece']:.4f}",
            font=small_font,
            fill=MUTED,
        )
        draw.text((x0, y1 + 32), "Predicted probability", font=small_font, fill=MUTED)
        draw.text((x0 - 46, y0 - 4), "1.0", font=small_font, fill=MUTED)
        draw.text((x0 - 46, y1 - 6), "0.0", font=small_font, fill=MUTED)

    destination = PROJECT / "assets" / "calibration_reliability.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)
    print(f"Wrote {destination}")
    print(json.dumps({name: {k: round(v, 6) for k, v in m.items()} for name, m in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
