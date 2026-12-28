"""Check the links between the finite calculator, TeX results and replay tables."""
from fractions import Fraction
from pathlib import Path

from exact import calc

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "proofs"
DATA = ROOT / "replication"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def tex_integer(name):
    return int((PAPER / (name + ".tex")).read_text(encoding="utf-8").split("%")[0])


def main():
    small = calc(2, 11, "1/12")
    check(small["lower"] == small["upper"] == Fraction(1, 9), "Proposition 10")
    large = calc(2**48, 65536, "1/4")
    value = Fraction(tex_integer("numerator"), tex_integer("denominator"))
    check(large["lower"] == large["upper"] == value, "Equation (47)")
    check(large["h"] == 105843869650722, "Integer optimum")
    open_case = calc(100, 16, "1/4")
    check(open_case["status"] == "bounds" and open_case["lower"] < open_case["upper"],
          "The unresolved case should return an interval")
    print("Calculator agrees with both exact examples and reports bounds for the open example.")

    sources = {
        "results.csv": "results.csv",
        "quota_curve.csv": "extension/math/tables/knots.csv",
        "uncached_results.csv": "extension/tables/summary.csv",
        "selected_switch.csv": "extension/tables/oracle.csv",
    }
    for name, source in sources.items():
        check((PAPER / name).read_bytes() == (DATA / source).read_bytes(),
              f"Manuscript extract {name} differs from {source}")
    print("All four manuscript extracts match the mathematical and packet result tables.")


if __name__ == "__main__":
    main()
