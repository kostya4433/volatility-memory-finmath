"""Compare the published PDFs and README with the numerical study outputs."""
import json
from pathlib import Path
import re

import pandas as pd
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read_pages(path):
    with pdfium.PdfDocument(ROOT / path) as document:
        pages = []
        for page in document:
            text = " ".join(page.get_textpage().get_text_range().split())
            if not text or "??" in text or "\ufffd" in text:
                raise ValueError(f"{path}, page {len(pages) + 1}: missing text or unresolved reference")
            # Russian decimals use commas. Preserve punctuation between interval endpoints.
            text = re.sub(r"(?<=\d),(?=\d)", ".", text)
            pages.append(text.replace("−", "-").replace("–", "-").replace(";", ","))
        return pages


def check(text, location, *items):
    for item in items:
        if item not in text:
            raise ValueError(f"{location}: expected {item!r}")


def check_table(text, location, hypotheses, slides=False):
    for key in ("H1", "H2", "H3"):
        row = hypotheses[key]
        test = row[row["primary"]]
        precision = 3 if key == "H2" and not slides else 2
        effect, low, high = [f"{n:+.{precision}f}" for n in (test["effect"], *test["ci"])]
        # Keep each effect and its interval on the same row, in the right order.
        start = text.index(key + " ")
        fragment = text[start:].split("]", 1)[0] + "]"
        check(fragment, f"{location}, {key}", effect, f"[{low}, {high}]")


def main():
    summary = json.loads((RESULTS / "analysis.json").read_text(encoding="utf-8"))
    hypotheses = summary["hypotheses"]
    main_runs = pd.read_csv(RESULTS / "runs_main.csv")
    v = main_runs.pivot(index="seed", columns="arm", values="vol")
    u = main_runs.pivot(index="seed", columns="arm", values="turnover")
    grid = pd.read_csv(RESULTS / "runs_book.csv")
    baseline = grid[grid.book == 0.4].pivot(index="seed", columns="arm", values="vol")
    alternative = pd.read_csv(RESULTS / "branch.csv").D1_alternative
    gap = (v.SHORT - v.LONG).mean()
    increase = (u.SHORT.mean() / u.LONG.mean() - 1) * 100
    headline = [f"{v.SHORT.mean():.2f}%", f"{v.LONG.mean():.2f}%", f"{increase:.1f}%"]
    check((ROOT / "README.md").read_text(encoding="utf-8"), "README", *headline, f"{gap:.2f} percentage points")

    report = read_pages("report/report.pdf")
    check(report[0], "Abstract", *headline, f"{gap:+.2f} percentage points")
    calibration = json.loads((RESULTS / "calibration.json").read_text(encoding="utf-8"))
    parameters = next(p for p in report if "Parameters and calibration" in p)
    check(parameters, "Table 2", f"Common scale {calibration['scale']:.6f}",
          f"Annualised training volatility {calibration['target_vol']:.2f}%")
    tests = next(p for p in report if "Tests of the three hypotheses" in p)
    check_table(tests, "Report", hypotheses)
    # Sections 6.4 and 6.5 report ten exploratory tests on volatility.
    book, window = summary["book"], summary["window"]
    p_values = [cell["D1"]["t"]["p"] for cell in book["cells"].values()]
    p_values.extend((book["ols"]["p"], book["spearman"]["p"],
                     window["kruskal_vol"]["p"], window["spearman_vol"]["p"]))
    if len(p_values) != 10 or not all(0 <= p < 0.001 for p in p_values):
        raise ValueError("Check the sensitivity p-values and Bonferroni threshold in Section 6.3")
    scope = next(p for p in report if "Scope of the tests" in p)
    check(scope, "Sensitivity tests", "Bonferroni", f"{summary['alpha'] / len(p_values):.3f}")
    check(report[-1], "Appendix B", f"{gap:+.3f}", f"{alternative.mean():+.3f}")

    for language in ("en", "ru"):
        name = f"presentation/3_slides_{language}.pdf"
        slides = read_pages(name)
        check(slides[0], name, "github.com/kostya4433/volatility-memory-finmath")
        check(slides[4], f"{name}, slide 5", f"{(v.FIXED / v.NONE).mean():.2f}",
              f"{(baseline.FIXED / baseline.NONE).mean():.2f}")
        check_table(slides[7], f"{name}, slide 8", hypotheses, slides=True)
        check(slides[7], f"{name}, slide 8", f"{increase:.1f}%")
        check(slides[11], f"{name}, slide 12", f"{gap:+.2f}", f"{alternative.mean():+.2f}")
    print("Verified headline estimates, paired intervals and auction checks in the report and both decks.")


if __name__ == "__main__":
    main()
