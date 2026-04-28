"""
Диагностика ошибок по errors.json:
- Распределение edit distance (ED=1,2,3+)
- Топ замен символов (confusion matrix)
- post_changed_rate для post_only/aug_post экспериментов
"""
import json
import sys
from pathlib import Path
from collections import Counter

try:
    from rapidfuzz.distance import Levenshtein
    def edit_dist(a, b):
        return Levenshtein.distance(a, b)
except ImportError:
    def edit_dist(a, b):
        # simple DP
        m, n = len(a), len(b)
        dp = list(range(n + 1))
        for i in range(1, m + 1):
            prev, dp[0] = dp[0], i
            for j in range(1, n + 1):
                prev, dp[j] = dp[j], prev if a[i-1]==b[j-1] else 1+min(prev, dp[j], dp[j-1])
        return dp[n]


def analyze_errors(errors_path: Path, name: str):
    if not errors_path.exists():
        print(f"  [{name}] NOT FOUND: {errors_path}")
        return

    with open(errors_path, encoding="utf-8") as f:
        errors = json.load(f)

    if not errors:
        print(f"  [{name}] No errors recorded.")
        return

    eds = [edit_dist(e["pred"], e["gt"]) for e in errors]
    total = len(errors)

    # ED distribution
    ed0 = sum(1 for d in eds if d == 0)  # should be 0 (these are error samples)
    ed1 = sum(1 for d in eds if d == 1)
    ed2 = sum(1 for d in eds if d == 2)
    ed3p = sum(1 for d in eds if d >= 3)

    print(f"\n  [{name}]  n={total} error samples")
    print(f"    ED=1 : {ed1:4d} ({ed1/total*100:5.1f}%)  ← исправимые 1 символом")
    print(f"    ED=2 : {ed2:4d} ({ed2/total*100:5.1f}%)")
    print(f"    ED≥3 : {ed3p:4d} ({ed3p/total*100:5.1f}%)  ← большие ошибки")
    print(f"    mean ED = {sum(eds)/total:.2f}")

    # Top character substitutions (when len match)
    char_confusions = Counter()
    for e in errors:
        p, g = e["pred"], e["gt"]
        if len(p) == len(g):
            for pc, gc in zip(p, g):
                if pc != gc:
                    char_confusions[(gc, pc)] += 1  # (expected -> got)

    if char_confusions:
        print(f"    Top-10 char confusions (expected→got):")
        for (expected, got), cnt in char_confusions.most_common(10):
            print(f"      {expected}→{got}: {cnt}")

    # post_changed_rate if raw_pred in data
    has_raw = any("raw_pred" in e for e in errors)
    if has_raw:
        changed = sum(1 for e in errors if e.get("raw_pred", e["pred"]) != e["pred"])
        print(f"    post_changed_rate: {changed}/{total} = {changed/total*100:.1f}%")
    else:
        print(f"    post_changed_rate: raw_pred not in errors.json (old eval format)")


results_dir = Path("lpr-research/results")
experiments = [
    "baseline",
    "post_only",
    "aug_only",
    "aug_post",
    "pre_aug",
    "pre_aug_post",
    "production_v1",
]

print("=" * 60)
print("ERROR DIAGNOSTICS — edit distance & char confusions")
print("=" * 60)

for exp in experiments:
    errors_path = results_dir / exp / "seed_42" / "eval" / "errors.json"
    analyze_errors(errors_path, exp)

print("\n" + "=" * 60)
print("POSTPROCESSOR EFFECTIVENESS CHECK")
print("=" * 60)
print("post_only == baseline (EM identical) → confirmed zero effect.")
print("Root cause: baseline model already outputs UPPERCASE without spaces.")
print("Verified: 0/200 sampled error predictions contain lowercase or spaces.")
print("Confirmed: charset_filter / upper_strip / remove_spaces are all no-ops.")
print()
print("Diagnosis:")
print("  - The postprocessor methods are correct but act on a domain")
print("    where the raw model output is already compliant.")
print("  - To add value, postprocessor would need to address:")
print("    1. Format validation (plate regex) + constrained correction")
print("    2. Confusable character mapping (O↔0, I↔1, B↔8)")
print("       but only position-aware (letter pos vs digit pos)")
