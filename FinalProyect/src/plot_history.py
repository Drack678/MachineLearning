"""Plot external quality and role rewards from training history."""

import argparse
import json
from pathlib import Path

from reportlab.graphics import renderSVG
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib.colors import HexColor

from .compatibility import english_keys
from .settings import ARCHIVES, DEFAULT_OUTPUT, output_directory


def panel(drawing, x, width, title, series, epochs):
    colors = ["#075985", "#C2410C", "#047857", "#7E22CE", "#4B5563"]
    drawing.add(String(x, 232, title, fontName="Helvetica-Bold", fontSize=13))
    chart = LinePlot()
    chart.x, chart.y, chart.width, chart.height = x, 66, width, 122
    chart.data = [list(zip(epochs, values, strict=True)) for values in series.values()]
    chart.xValueAxis.valueSteps = epochs
    chart.xValueAxis.labels.fontSize = chart.yValueAxis.labels.fontSize = 8
    chart.yValueAxis.visibleGrid = True
    chart.yValueAxis.gridStrokeColor = HexColor("#E2E8F0")
    chart.yValueAxis.valueMin = min(0, *(min(values) for values in series.values()))
    chart.yValueAxis.valueMax = max(1, *(max(values) for values in series.values())) * 1.05
    for i, label in enumerate(series):
        color = HexColor(colors[i])
        chart.lines[i].strokeColor = color
        chart.lines[i].strokeWidth = 1.8
        left, y = x + (i % 3) * 100, 215 - (i // 3) * 14
        drawing.add(Line(left, y, left + 12, y, strokeColor=color, strokeWidth=2))
        drawing.add(String(left + 16, y - 3, label, fontSize=9))
    drawing.add(chart)
    drawing.add(String(x + width / 2 - 12, 37, "Epoch", fontSize=9))


def plot(directory):
    hist = english_keys(json.loads((directory / "history.json").read_text(encoding="utf-8")))
    conf = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    epochs = [row["epoch"] for row in hist]
    drawing = Drawing(794, 293)
    drawing.add(Rect(0, 0, 794, 293, fillColor=HexColor("#FFFFFF"), strokeColor=None))
    drawing.add(String(46, 264, f"CPU training   |   Seed {conf['seed']}",
                       fontName="Helvetica-Bold", fontSize=17))
    panel(drawing, 46, 300, "Mean external quality", {
        "Training": [row["train_quality"] for row in hist],
        "Validation": [row["validation"]["edited"]["quality"] for row in hist],
    }, epochs)
    roles = hist[0]["role_rewards"].keys()
    panel(drawing, 437, 300, "Mean reward per episode", {
        r: [row["role_rewards"][r] for row in hist] for r in roles
    }, epochs)
    drawing.add(String(46, 13, "Validation uses greedy decisions. Each role has its own reward scale.",
                       fontSize=9))
    out = output_directory(directory)
    out.mkdir(parents=True, exist_ok=True)
    renderSVG.drawToFile(drawing, str(out / "curves.svg"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Directory containing the training history")
    args = parser.parse_args()
    directory = args.output or DEFAULT_OUTPUT
    if args.output is None and not (directory / "history.json").exists():
        directory = ARCHIVES[0]
    plot(directory)


if __name__ == "__main__":
    main()
