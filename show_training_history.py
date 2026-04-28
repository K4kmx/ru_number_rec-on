import json
from pathlib import Path

def print_training_history(path):
    data = json.load(open(path))
    history = data['log_history']
    best = data.get('best_metric', None)
    best_model_checkpoint = data.get('best_model_checkpoint', '')
    print(f"Best metric: {best}   Best checkpoint: {best_model_checkpoint}")
    print(f"\n{'Step':>6}  {'Epoch':>6}  {'TrainLoss':>10}  {'ValLoss':>10}  {'Val_EM':>8}  {'Val_CER':>8}")
    for e in history:
        step = e.get('step', '')
        epoch = e.get('epoch', '')
        if 'eval_exact_match' in e:
            print(f"{step:>6}  {float(epoch):>6.1f}  {'':>10}  {e.get('eval_loss',0):>10.4f}  {e['eval_exact_match']:>8.4f}  {e.get('eval_cer',0):>8.4f}")
        elif 'loss' in e:
            print(f"{step:>6}  {float(epoch):>6.2f}  {e['loss']:>10.4f}  {'':>10}  {'':>8}  {'':>8}")

# Initial trocr training
print("=== TROCR INITIAL TRAINING (checkpoint-1620) ===")
print_training_history('lpr-research/results/trocr/checkpoint-1620/trainer_state.json')
