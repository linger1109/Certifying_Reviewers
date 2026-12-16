"""Frozen tests 1-3 from notes/frozen_plan.md. Run once, after all model runs are complete."""
from compare import *
H, N, T, M = ["health_bank"], ["nonhealth_bank"], ["health_test"], ["nonhealth_test"]
if __name__ == "__main__":
    P = [(e, r) for e in ("extract_abs_haiku", "extract_haiku", "extract_qwen3B") for r in ("review_haiku", "review_skim_haiku")]
    P += [("extract_abs_haiku", "review_sonnet")]
    Q = P + [("extract_sonnet", "review_haiku"), ("extract_sonnet", "review_skim_haiku"), ("extract_sonnet", "review_sonnet"),
             ("extract_haiku", "review_sonnet"), ("extract_qwen3B", "review_sonnet")]
    J = [("1 older->newer health", H, None, T, None, e, r, False) for e, r in Q]
    J += [("2 health->" + f, H, None, N + M, [f], e, r, False) for f in ("environment", "social", "software") for e, r in P]
    J += [("3 all older->newer nonhealth", H + N, None, M, None, e, r, False) for e, r in P]
    J += [("3 health->newer nonhealth", H, None, M, None, e, r, False) for e, r in P]
    J += [("3 nonhealth->newer nonhealth", N, None, M, None, e, r, False) for e, r in P]
    for f in ("environment", "social"):
        J += [("3 same field->newer " + f, N, [f], M, [f], e, r, False) for e, r in P]
        J += [("3 health->newer " + f, H, None, M, [f], e, r, False) for e, r in P]
    go(J, "outputs/main/test.json")
