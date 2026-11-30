"""Publication figures from saved CineMatch benchmarks; no model evaluation.

Uses ReportLab's chart library for vector PDF/SVG. Render PDFs with pdftoppm
for PNG previews. All plotted observations are exported with their provenance.
"""
from pathlib import Path
import hashlib
import json

from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.charts.lineplots import LinePlot, ScatterPlot
from reportlab.graphics.shapes import Drawing, String, Line, Circle
from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.lib.colors import HexColor, Color, white

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/pdf/model-explanation-20261127"
OLD = ROOT / "experiments/comparisons/app-model-comparison-20261119-v1/test_results.json"
NEW = ROOT / "experiments/comparisons/app-model-ensemble-20261119-v1"
INK = HexColor("#202b36")
GRID = HexColor("#e2e6e9")
COLORS = {"conditional": HexColor("#246680"), "anton": HexColor("#b65b20"),
          "rating_count": HexColor("#8d98a4"), "rating_mean": HexColor("#bdc4cc")}


def text(d, x, y, value, size=8, anchor="start", bold=False, color=INK):
    d.add(String(x, y, value, fontName="Helvetica-Bold" if bold else "Helvetica",
                 fontSize=size, textAnchor=anchor, fillColor=color))


def axes(axis, grid=False):
    axis.strokeColor = HexColor("#85919b")
    axis.strokeWidth = .5
    axis.labels.fontName = "Helvetica"
    axis.labels.fontSize = 7
    axis.labels.fillColor = INK
    if "tickDown" in axis._attrMap:
        axis.tickDown = 3
    else:
        axis.tickLeft = 3
    axis.visibleGrid = grid
    if grid:
        axis.gridStrokeColor = GRID
        axis.gridStrokeWidth = .4


def save(d, name):
    renderPDF.drawToFile(d, str(OUT / f"{name}.pdf"))
    renderSVG.drawToFile(d, str(OUT / f"{name}.svg"))


def matched_figure(metrics):
    d = Drawing(504, 202)
    text(d, 5, 186, "(a) Recovery of recorded likes", 10, bold=True)
    text(d, 279, 186, "(b) Exposure and recorded dislikes", 10, bold=True)
    text(d, 5, 172, "Five positive opinions; 2,000 held-out users", 8)
    text(d, 279, 172, "Same users and 3,788-film catalogue", 8)
    methods = ["rating_mean", "anton", "rating_count", "conditional"]
    labels = ["Mean rating", "Similarity-based", "Popularity", "Conditional"]
    chart = HorizontalBarChart()
    chart.x, chart.y, chart.width, chart.height = 92, 38, 150, 122
    chart.data = [[metrics[k]["ndcg_at_5"] for k in methods]]
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 8
    chart.categoryAxis.labels.fillColor = INK
    chart.categoryAxis.labels.dx = -6
    chart.categoryAxis.visibleTicks = False
    chart.categoryAxis.strokeColor = None
    chart.valueAxis.valueMin, chart.valueAxis.valueMax = 0, .72
    chart.valueAxis.valueSteps = [0, .2, .4, .6]
    axes(chart.valueAxis, True)
    chart.barWidth, chart.groupSpacing = 15, 14
    chart.bars.strokeColor = None
    for i, key in enumerate(methods):
        chart.bars[(0, i)].fillColor = COLORS[key]
    chart.barLabelFormat = "%.4f"
    chart.barLabels.fontName = "Helvetica"
    chart.barLabels.fontSize = 8
    chart.barLabels.fillColor = INK
    chart.barLabels.boxAnchor = "w"
    chart.barLabels.dx = 4
    d.add(chart)
    text(d, 161, 10, "NDCG@5 (higher is better)", 8, "middle")

    scatter = ScatterPlot()
    scatter.xLabel = scatter.yLabel = ""
    scatter.lineLabelFormat = None
    scatter.outerBorderOn = False
    scatter.leftPadding = scatter.bottomPadding = 0
    scatter.x, scatter.y, scatter.width, scatter.height = 319, 38, 164, 122
    scatter.data = [[(metrics[k]["distinct_recommended_movies"],
                     100 * metrics[k]["explicit_low_rate_at_5"])] for k in methods]
    scatter.xValueAxis.valueMin, scatter.xValueAxis.valueMax = 0, 260
    scatter.xValueAxis.valueSteps = [0, 50, 100, 150, 200, 250]
    scatter.yValueAxis.valueMin, scatter.yValueAxis.valueMax = 0, 2.7
    scatter.yValueAxis.valueSteps = [0, .5, 1, 1.5, 2, 2.5]
    for axis in (scatter.xValueAxis, scatter.yValueAxis):
        axes(axis, True)
    for i, key in enumerate(methods):
        marker = makeMarker("FilledCircle")
        marker.size = 7
        marker.fillColor = COLORS[key]
        marker.strokeColor = INK
        marker.strokeWidth = .3
        scatter.lines[i].symbol = marker
        scatter.lines[i].strokeColor = COLORS[key]
    d.add(scatter)
    offsets = {"rating_mean": (7, -12, "start"), "anton": (-7, -12, "end"),
               "rating_count": (7, 5, "start"), "conditional": (7, -3, "start")}
    for key, label in zip(methods, labels):
        x = scatter.x + metrics[key]["distinct_recommended_movies"] / 260 * scatter.width
        y = scatter.y + 100 * metrics[key]["explicit_low_rate_at_5"] / 2.7 * scatter.height
        dx, dy, anchor = offsets[key]
        text(d, x + dx, y + dy, label, 7.5, anchor)
    text(d, 401, 10, "Distinct films recommended", 8, "middle")
    title = String(284, 99, "Known low-rating slots (%)", fontName="Helvetica", fontSize=8,
                   textAnchor="middle", fillColor=INK)
    # Use a rotated subgroup so vector text remains selectable.
    from reportlab.graphics.shapes import Group
    group = Group(String(0, 0, title.text, fontName=title.fontName, fontSize=title.fontSize,
                         textAnchor="middle", fillColor=INK))
    group.rotate(90)
    group.translate(99, -284)
    d.add(group)
    save(d, "matched_models")


def blend_figure(validation, final):
    d = Drawing(504, 190)
    text(d, 5, 175, "(a) Blend selection on validation", 10, bold=True)
    text(d, 5, 161, "1,000 users; fifteen positive opinions", 8)
    values = validation["metrics_by_anton_weight"]
    base = values["0.0"]["ndcg_at_5"]
    points = [(100 * float(w), m["ndcg_at_5"] - base)
              for w, m in values.items() if float(w) <= .5]
    points.sort()
    p = LinePlot()
    p.x, p.y, p.width, p.height = 48, 40, 192, 108
    p.data = [points]
    p.xValueAxis.valueMin, p.xValueAxis.valueMax = 0, 50
    p.xValueAxis.valueSteps = [0, 10, 20, 30, 40, 50]
    p.yValueAxis.valueMin, p.yValueAxis.valueMax = -.065, .004
    p.yValueAxis.valueSteps = [-.06, -.04, -.02, 0]
    for axis in (p.xValueAxis, p.yValueAxis):
        axes(axis, True)
    p.lines[0].strokeColor = COLORS["conditional"]
    p.lines[0].strokeWidth = 1.3
    marker = makeMarker("FilledCircle")
    marker.size = 4
    marker.fillColor = COLORS["conditional"]
    p.lines[0].symbol = marker
    d.add(p)
    x = p.x + 2.5 / 50 * p.width
    y = p.y + (values["0.025"]["ndcg_at_5"] - base + .065) / .069 * p.height
    d.add(Circle(x, y, 3.5, fillColor=COLORS["anton"], strokeColor=white, strokeWidth=.6))
    text(d, 79, 132, "2.5% selected", 7.5, color=COLORS["anton"])
    d.add(Line(x + 4, y - 3, 77, 133, strokeColor=COLORS["anton"], strokeWidth=.5))
    text(d, 144, 12, "Similarity-based model weight (%)", 8, "middle")
    from reportlab.graphics.shapes import Group
    group = Group(String(0, 0, "NDCG@5 change vs conditional", fontName="Helvetica", fontSize=8,
                         textAnchor="middle", fillColor=INK))
    group.rotate(90)
    group.translate(94, -10)
    d.add(group)

    text(d, 277, 175, "(b) Independent confirmation", 10, bold=True)
    text(d, 277, 161, "2,000 fresh users; fifteen positive opinions", 8)
    low, high = final["primary_comparison"]["confidence_interval"]
    delta = final["primary_comparison"]["difference"]
    interval = LinePlot()
    interval.x, interval.y, interval.width, interval.height = 302, 61, 181, 80
    interval.data = [[(low, 0), (high, 0)]]
    interval.xValueAxis.valueMin, interval.xValueAxis.valueMax = -.004, .001
    interval.xValueAxis.valueSteps = [-.004, -.003, -.002, -.001, 0, .001]
    interval.xValueAxis.labelTextFormat = "%.3f"
    interval.yValueAxis.valueMin, interval.yValueAxis.valueMax = -1, 1
    interval.yValueAxis.visible = False
    axes(interval.xValueAxis)
    interval.lines[0].strokeColor = COLORS["anton"]
    interval.lines[0].strokeWidth = 2
    d.add(interval)
    sx = lambda v: interval.x + (v + .004) / .005 * interval.width
    d.add(Line(sx(0), 72, sx(0), 140, strokeColor=HexColor("#89949e"),
               strokeWidth=.7, strokeDashArray=[3, 2]))
    for endpoint in (low, high):
        d.add(Line(sx(endpoint), 96, sx(endpoint), 106,
                   strokeColor=COLORS["anton"], strokeWidth=1))
    d.add(Circle(sx(delta), 101, 3.6, fillColor=COLORS["anton"], strokeColor=None))
    text(d, sx(delta), 121, f"{delta:+.5f}", 10, "middle", bold=True)
    text(d, 392, 84, "Paired 95% confidence interval", 7.5, "middle")
    text(d, sx(0), 145, "No change", 7, "middle")
    text(d, 304, 35, "Worse", 7.5)
    text(d, 481, 35, "Better", 7.5, "end")
    text(d, 392, 12, "NDCG@5 change vs conditional", 8, "middle")
    save(d, "blend_validation_confirmation")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    original = json.loads(OLD.read_text())["profiles"]["positive5"]
    validation = json.loads((NEW / "validation_results.json").read_text())
    final = json.loads((NEW / "test_results.json").read_text())
    matched_figure(original["metrics"])
    blend_figure(validation, final)
    paths = [OLD, NEW / "validation_results.json", NEW / "test_results.json"]
    provenance = {"purpose": "Figures from frozen saved outcomes; no new fitting or evaluation",
                  "sources": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                  "primary_five_positive": original["metrics"],
                  "blend_validation": validation["metrics_by_anton_weight"],
                  "blend_confirmation_difference": final["primary_comparison"],
                  "notes": "Different cohorts/policies; no cross-panel causal comparison of onboarding sizes"}
    (OUT / "figure_data.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
