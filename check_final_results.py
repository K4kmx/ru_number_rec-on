"""Верификация результатов всех экспериментов из summary.csv"""
import pandas as pd
import json
from pathlib import Path

results_dir = Path('lpr-research/results')
experiments = ['baseline','post_only','aug_only','aug_post','pre_aug','pre_aug_post','production_v1','pre_only','pre_post']

print("=" * 100)
print(f"{'Exp':20s}  {'mean_EM':>8s}  {'clean_EM':>8s}  {'easy_EM':>8s}  {'med_EM':>8s}  {'hard_EM':>8s}  {'mean_CER':>8s}  {'N_scen':>6s}")
print("=" * 100)

rows = []
for exp in experiments:
    p = results_dir / exp / 'seed_42' / 'eval' / 'summary.csv'
    if not p.exists():
        print(f"  {exp:20s}  [NO DATA]")
        continue
    df = pd.read_csv(p)
    mean_em = df['exact_match'].mean()
    clean_em_arr = df.loc[df['scenario'] == 'clean', 'exact_match'].values
    clean_em = clean_em_arr[0] if len(clean_em_arr) else float('nan')
    easy_em = df[df['level'] == 'easy']['exact_match'].mean()
    med_em = df[df['level'] == 'medium']['exact_match'].mean()
    hard_em = df[df['level'] == 'hard']['exact_match'].mean()
    mean_cer = df['cer'].mean()
    n = len(df)
    rows.append({'exp': exp, 'mean_em': mean_em, 'clean_em': clean_em,
                 'easy_em': easy_em, 'med_em': med_em, 'hard_em': hard_em,
                 'mean_cer': mean_cer, 'n': n})

for r in sorted(rows, key=lambda x: -x['mean_em']):
    print(f"  {r['exp']:20s}  {r['mean_em']:8.4f}  {r['clean_em']:8.4f}  {r['easy_em']:8.4f}  {r['med_em']:8.4f}  {r['hard_em']:8.4f}  {r['mean_cer']:8.4f}  {r['n']:6d}")

print()
# Find baseline for % diff
baseline_em = next((r['mean_em'] for r in rows if r['exp'] == 'baseline'), None)
if baseline_em:
    print("vs baseline:")
    for r in sorted(rows, key=lambda x: -x['mean_em']):
        diff = (r['mean_em'] - baseline_em) / baseline_em * 100
        print(f"  {r['exp']:20s}  {diff:+.1f}%")

# Check production_v1 per-scenario
print("\n--- production_v1 per-scenario ---")
p = results_dir / 'production_v1' / 'seed_42' / 'eval' / 'summary.csv'
if p.exists():
    df = pd.read_csv(p)
    for _, row in df.sort_values('scenario').iterrows():
        print(f"  {row['scenario']:30s}  EM={row['exact_match']:.4f}  CER={row['cer']:.4f}")

# Check post_only edit_distance_stats if available
print("\n--- post_only edit_distance_stats ---")
stats_p = results_dir / 'post_only' / 'seed_42' / 'eval' / 'edit_distance_stats.json'
if stats_p.exists():
    with open(stats_p) as f:
        print(json.dumps(json.load(f), indent=2))
else:
    print("  [not yet generated]")
