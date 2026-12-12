import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Spear-Mace Combat Agent (CS 175 final project)
Sepehr Rezaee. Report: `FinalReport.pdf`. Repository: https://github.com/Sepehr-Rezaee/Spear-Mace-bot

Training and evaluation ran against a live Minecraft 1.21.11 server (Paper + Mineflayer, one step per 50 ms game tick), so it cannot run inside a notebook. This notebook uses the logged results and the trained policies to show:

1. The main results table (100 greedy test fights per learner, rule bot, my 30 recorded kills)
2. Training curves for masked PPO, flat PPO and masked PPO + BC
3. Kill-time distributions and significance tests against my fights
4. What an action mask looks like on a real tick from my replay
5. The three trained policies acting on my recorded game states, compared with what I did

It loads only small files from `results/` and `notebook_data/` and runs in a few seconds on a CPU. Requirements: numpy, pandas, matplotlib, scipy, torch.""")

code("""import json, csv, time
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from scipy import stats
from spearmace.model import load_checkpoint
from spearmace.spec import YAW_BINS_DEG, PITCH_MODES, OBS_FEATURES

T0 = time.time()
ROOT = Path('.')
RUNS = {'masked_night': 'Masked PPO', 'flat_night': 'Flat PPO', 'bc_ppo_night': 'Masked PPO + BC'}
COL = {'masked_night': '#B8352B', 'flat_night': '#8C8C8C', 'bc_ppo_night': '#2F5D8A'}
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110})""")

md("## 1. Main results")
code("""human = json.load(open(ROOT / 'results/human/human_fights.json'))
h_ttk = np.array([f['ttk_s'] for f in human if f['win']])
stats_ = json.load(open(ROOT / 'results/eval/night_eval_stats.json'))
rule = json.load(open(ROOT / 'results/eval/rule/summary.json'))
rows = [dict(player='Human (me)', fights=len(human), wins=len(h_ttk), mean_ttk=h_ttk.mean(), median=np.median(h_ttk), std=h_ttk.std(ddof=1),
             hits=np.mean([f['hits'] for f in human]), smashes=np.mean([f['smash_hits'] for f in human]),
             reach_swaps=np.mean([f['techniques']['reach_swap'] for f in human]), wind_charges=np.mean([f['wind_charges'] for f in human]))]
rows.append(dict(player='Rule bot', fights=rule['episodes'], wins=int(rule['win_rate'] * rule['episodes']), mean_ttk=rule['ttk_mean_s'], median=rule['ttk_median_s'],
                 std=rule['ttk_std_s'], hits=None, smashes=rule['smash_hits_per_ep'], reach_swaps=rule['techniques_per_ep']['reach_swap'], wind_charges=rule['wind_charges_per_ep']))
for r, name in RUNS.items():
    s = stats_[r]
    rows.append(dict(player=name, fights=s['n'], wins=s['wins'], mean_ttk=s['mean'], median=s['median'], std=json.load(open(ROOT / f'results/eval/{r}/summary.json'))['ttk_std_s'],
                     hits=s['hits'], smashes=s['smash'], reach_swaps=s['reach'], wind_charges=s['wc']))
pd.DataFrame(rows).set_index('player').round(2)""")

md("## 2. Training curves\nWin rate per PPO update (about 15 fights) smoothed over 7 updates, and the steps each learner needed to reach 90% wins.")
code("""def sm(a, k=5): return np.convolve(a, np.ones(k) / k, 'valid')
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
milestones = {}
for r, name in RUNS.items():
    u = pd.read_csv(ROOT / f'results/training/{r}/updates.csv')
    w = sm(u.win_rate.values, 7); g = u.global_step.values[6:]
    milestones[name] = int(g[np.argmax(w >= 0.9)])
    ax[0].plot(g / 1e3, w * 100, color=COL[r], label=name)
    t = u.mean_ttk_s.dropna()
    ax[1].plot(u.global_step[t.index][11:] / 1e6, sm(t.values, 12), color=COL[r], label=name)
ax[0].axhline(90, ls=':', c='k'); ax[0].set_xlim(0, 400); ax[0].set_xlabel('steps (thousands)'); ax[0].set_ylabel('win rate (%)'); ax[0].legend()
ax[1].axhline(h_ttk.mean(), ls='--', c='k', label='me, 10.8 s'); ax[1].axhline(rule['ttk_mean_s'], ls='--', c='#C9822B', label='rule bot, 5.5 s')
ax[1].set_xlabel('steps (millions)'); ax[1].set_ylabel('mean time to kill (s)'); ax[1].legend(fontsize=8); plt.tight_layout(); plt.show()
print('Steps to a 90% win rate:', milestones)
print(f"Masks speed-up over flat PPO: {milestones['Flat PPO'] / milestones['Masked PPO']:.2f}x")""")

md("## 3. Kill times compared with mine\nPer-fight kill times from the greedy test fights. The learners' means are slightly below mine, but the tests below show that difference is not significant; the clear differences are the spread and the rule bot.")
code("""kt = json.load(open(ROOT / 'notebook_data/eval_kill_times.json'))
groups = {'Human (me)': h_ttk, 'Rule bot': np.array(kt['rule'])} | {RUNS[r]: np.array(kt[r]) for r in RUNS}
plt.figure(figsize=(9, 3.2))
plt.boxplot(list(groups.values()), orientation='horizontal', showmeans=True)
plt.yticks(range(1, len(groups) + 1), groups.keys()); plt.xlabel('time to kill (s)'); plt.gca().invert_yaxis(); plt.tight_layout(); plt.show()
for name, v in groups.items():
    if name == 'Human (me)': continue
    print(f"{name:16s} mean {v.mean():5.2f} s  std {v.std(ddof=1):4.2f}  Welch p = {stats.ttest_ind(v, h_ttk, equal_var=False).pvalue:.3g}  Mann-Whitney p = {stats.mannwhitneyu(v, h_ttk).pvalue:.3g}")
print(f"Human (me)       mean {h_ttk.mean():5.2f} s  std {h_ttk.std(ddof=1):4.2f}  fastest 10%: {np.percentile(h_ttk, 10):.1f} s")""")

md("## 4. An action mask on a real tick\n`notebook_data/human_fights_bc.npz` holds the 4,039 ticks from my 19 fights used for behavior cloning: the 50-number state, the 11-head action I took and the 47-entry mask (per-head masks, then an attack-validity table for each slot choice).")
code("""D = np.load(ROOT / 'notebook_data/human_fights_bc.npz')
obs, acts, masks = torch.tensor(D['obs']), torch.tensor(D['actions']), torch.tensor(D['masks'])
HEADS = ['slot', 'attack', 'use', 'throw', 'item', 'jump', 'forward', 'strafe', 'sprint', 'yaw', 'pitch']
SLOTS = ['keep', 'spear', 'mace', 'wind_charge', 'shield']
NVEC = [5, 2, 2, 2, 4, 2, 3, 3, 2, 7, 5]
def show_mask(i):
    m, j = D['masks'][i], 0
    for name, n in zip(HEADS, NVEC):
        print(f'  {name:8s}', ''.join('1' if x else '.' for x in m[j:j + n])); j += n
    table = m[j:].reshape(5, 2)
    print('  attack allowed if slot =', [s for s, ok in zip(SLOTS, table[:, 1]) if ok])
# a tick where I swapped slots and attacked in the same tick (an attribute swap)
i = int(np.where((D['actions'][:, 0] > 0) & (D['actions'][:, 1] == 1))[0][0])
f = dict(zip(OBS_FEATURES, D['obs'][i].round(2)))
print(f"tick {i}: fall={f['fall/10'] * 10:.1f} blocks, reach={f['opp_reach/5'] * 5:.1f} blocks, meter={f['meter']:.2f}")
print('my action: slot ->', SLOTS[D['actions'][i, 0]], '+ attack')
show_mask(i)
print(f"\\nAcross all 4,039 ticks, the average share of each head\'s options that the mask removes:")
j = 0
for name, n in zip(HEADS, NVEC):
    print(f'  {name:8s} {1 - D["masks"][:, j:j + n].mean():.0%}'); j += n""")

md("## 5. The trained policies on my recorded states\nEach final policy picks its greedy action on every tick of my fights (with the real masks), so we can see where it would do what I did. Flat PPO is run with an all-true mask, exactly as it was trained, and we count how often its choice would have been invalid.")
code("""from spearmace.kit import Kit
from spearmace.spec import ActionSpec, action_is_valid
SPEC = ActionSpec(Kit.load(ROOT / 'configs/kit.json'))
assert SPEC.slot_options == SLOTS and SPEC.nvec == NVEC
res = {}
for r, name in RUNS.items():
    agent, meta = load_checkpoint(ROOT / f'results/training/{r}/final.pt')
    agent.eval()
    m = torch.ones_like(masks) if meta['mode'] == 'flat' else masks
    with torch.no_grad():
        a, _, _, v = agent.get_action_and_value(obs, m, deterministic=True)
    a = a.numpy()
    agree = {h: float((a[:, k] == D['actions'][:, k]).mean()) for k, h in enumerate(HEADS)}
    res[name] = agree | {'throw rate': a[:, 3].mean(), 'attack rate': a[:, 1].mean(),
                         'invalid choices': 1 - np.mean([action_is_valid(SPEC, a[t], D['masks'][t]) for t in range(len(a))])}
res['Human (me)'] = {h: 1.0 for h in HEADS} | {'throw rate': D['actions'][:, 3].mean(), 'attack rate': D['actions'][:, 1].mean(), 'invalid choices': 0.0}
df = pd.DataFrame(res).T[HEADS[:4] + ['yaw', 'pitch', 'throw rate', 'attack rate', 'invalid choices']]
df.round(3)""")
md("""**Reading the table.** Agreement is the share of my ticks where the policy picks the same option as I did for that head. These are *my* states, so they are partly out of distribution for policies that fight differently.

* **Masked PPO + BC** still matches my slot choice on 95% of ticks and my aim on about 90%: even after 1.75M steps of PPO, the BC start left a policy that acts much like me on my own states. It only drifts away in the states its own wind-charge style creates.
* **Masked PPO** (trained from scratch) wants to throw a wind charge on 91% of my ticks: the constant relaunching style from the report.
* **Flat PPO** chooses an action that the mask would have blocked on 89% of my ticks, and attacks on 95% of them. Without masks it never learned to stop mashing; it just learned which mashing happens to land.""")
code("print(f'Total run time: {time.time() - T0:.1f} s')")

nb['cells'] = C
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}, 'language_info': {'name': 'python'}}
nbf.write(nb, 'project.ipynb')
print('written')
