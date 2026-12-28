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
    edge = calc(2, 5, "1/2")
    check(edge["status"] == "exact_algebraic", "Theorem 14 (unit erasure)")
    check((8*edge["lower"]+11)**2 < 125 < (8*edge["upper"]+11)**2,
          "Theorem 14 radical")
    same = calc(7, 65536, "6/7")
    check(7*same["lower"] == 2*edge["lower"] and 7*same["upper"] == 2*edge["upper"],
          "Terminal value should be independent of the record alphabet after scaling")
    check(calc(3, 8, "83/102")["lower"] == Fraction(3, 544), "Rational terminal maximizer")
    check(calc(3, 5, "1/10")["lower"] == Fraction(7, 190), "Odd number of payloads")
    six = calc(2, 6, "1/6")
    check(six["status"] == "exact_algebraic" and
          (13-84*six["upper"])**2 < 57 < (13-84*six["lower"])**2,
          "Theorem 18 radical for six records")
    for q in range(5, 15):
        for u in ("1/100", "1/5", "3/8", "7/8"):
            check(calc(2, q, u)["status"] in ("exact", "exact_algebraic"),
                  f"Missing case for two payloads, q={q}, u={u}")
    medium = calc(100, 16, "1/4")
    check(medium["lower"] == medium["upper"] == Fraction(88, 775) and medium["h"] == 43,
          "Local integer certificate")
    record = calc(1000, 65536, "1/4")
    check(record["lower"] == record["upper"] == Fraction(1021207, 5476750)
          and record["h"] == 376, "Local test with a 16-bit record")
    short = calc(40, 16, "1/4")
    check(short["status"] == "bounds" and short["lower"] < short["upper"],
          "A smaller allowance can fall outside the sufficient test")
    for q, quota, answer in [(12, "2237/34224", "4875/45632"),
                              (13, "21/338", "37/338"), (14, "311/5880", "239/2450")]:
        low = calc(2, q, quota)
        check(low["lower"] == low["upper"] == Fraction(answer), f"Low quota at q={q}")
    open_case = calc(2, 15, "1/100")
    check(open_case["status"] == "bounds" and open_case["lower"] < open_case["upper"],
          "The unresolved case should return an interval")
    print("Checked rational and algebraic examples, two-payload coverage and an unresolved interval.")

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
