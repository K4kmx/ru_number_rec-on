import pandas as pd
import os

experiments = ['baseline','post_only','pre_only','pre_post','aug_only','pre_aug','aug_post','pre_aug_post','production_v1']
results = []
for exp in experiments:
    csv = f'lpr-research/results/{exp}/seed_42/eval/results.csv'
    if not os.path.exists(csv):
        results.append({'Experiment': exp, 'mean_EM': float('nan'), 'clean_EM': float('nan'),
                        'easy_EM': float('nan'), 'medium_EM': float('nan'), 'hard_EM': float('nan')})
        continue
    df = pd.read_csv(csv)
    clean_em  = df[df.scenario=='clean'].exact_match.values[0] if 'clean' in df.scenario.values else float('nan')
    hard_em   = df[df.level=='hard'].exact_match.mean()   if 'level' in df.columns else float('nan')
    medium_em = df[df.level=='medium'].exact_match.mean() if 'level' in df.columns else float('nan')
    easy_em   = df[df.level=='easy'].exact_match.mean()   if 'level' in df.columns else float('nan')
    results.append({'Experiment': exp, 'mean_EM': df.exact_match.mean(),
                    'clean_EM': clean_em, 'easy_EM': easy_em,
                    'medium_EM': medium_em, 'hard_EM': hard_em})

df_r = pd.DataFrame(results).sort_values('mean_EM', ascending=False, na_position='last')
print("="*90)
print(f"{'Experiment':15s}  {'mean_EM':8s}  {'clean_EM':9s}  {'easy_EM':8s}  {'medium_EM':10s}  {'hard_EM':8s}")
print("-"*90)
for _, r in df_r.iterrows():
    def fmt(v): return f'{v:.4f}' if not pd.isna(v) else ' N/A  '
    print(f"{r['Experiment']:15s}  {fmt(r['mean_EM'])}    {fmt(r['clean_EM'])}     {fmt(r['easy_EM'])}    {fmt(r['medium_EM'])}      {fmt(r['hard_EM'])}")

print("\nVs baseline improvement (mean_EM):")
base = df_r[df_r.Experiment=='baseline']
if len(base):
    base_em = base.mean_EM.values[0]
    for _, r in df_r.iterrows():
        if pd.isna(r['mean_EM']): continue
        delta = r['mean_EM'] - base_em
        print(f"  {r['Experiment']:15s}  {delta:+.4f}  ({delta/base_em*100:+.1f}%)")
