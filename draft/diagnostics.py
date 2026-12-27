import argparse
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

if __package__:
    from . import draft as heatmaps
    from . import draft1 as curves
else:
    import draft as heatmaps
    import draft1 as curves

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np


MODELS = ['sac', 'dac', 'dac_dynamic_beta', 'dac_dynamic_alpha', 'dac_dynamic_alpha_beta']
MODES = ['steady', 'drift_random', 'drift_fixed']
LABELS = ['SAC', 'DAC', 'DAC dynamic beta', 'DAC dynamic alpha', 'DAC dynamic alpha+beta']
COLORS = dict(zip(MODELS, plt.get_cmap('tab10').colors[:5]))
Y, X = np.indices((100, 100))
OUTER = (X < 2) | (X >= 98) | (Y < 2) | (Y >= 98)
ROOM = np.full((100, 100), -1, dtype=int)
for room in range(4):
    xmask = X < 48 if room % 2 == 0 else X >= 53
    ymask = Y < 48 if room < 2 else Y >= 53
    ROOM[xmask & ymask] = room


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def layouts(seed, drift):
    initial = ((15, 25), (75, 85))
    result = [(initial, initial)]
    if not drift:
        return result
    for phase in range(1, 5):
        rng = np.random.default_rng(np.random.SeedSequence([seed, phase, 1297]))
        axes = []
        for old_axis in result[-1]:
            axis = []
            for (lo, hi), (old, _) in zip(((3, 35), (56, 88)), old_axis):
                starts = np.arange(lo, hi + 1)
                start = int(rng.choice(starts[np.abs(starts - old) >= 15]))
                axis.append((start, start + 10))
            axes.append(tuple(axis))
        result.append(tuple(axes))
    return result


def masks(vertical, horizontal):
    wall = ((X >= 48) & (X < 53) & ~np.logical_or.reduce([(Y >= a) & (Y < b) for a, b in vertical]))
    wall |= ((Y >= 48) & (Y < 53) & ~np.logical_or.reduce([(X >= a) & (X < b) for a, b in horizontal]))
    padded = np.pad(wall, 2)
    adjacent = np.logical_or.reduce([padded[dy:dy+100, dx:dx+100]
                                     for dy in range(5) for dx in range(5)])
    return wall, adjacent | OUTER


def moments(values):
    a = np.asarray(values, dtype=float)
    return dict(mean=float(np.mean(a)), std=float(np.std(a, ddof=1)),
                median=float(np.median(a)), minimum=float(np.min(a)), maximum=float(np.max(a)))


def streak(a):
    boundaries = np.r_[0, np.flatnonzero(a[1:] != a[:-1]) + 1, len(a)]
    return int(np.diff(boundaries).max())


def mean_band(ax, x, values, model, label=None, log=False):
    a = np.asarray(values, dtype=float)
    mean, std = a.mean(axis=0), a.std(axis=0, ddof=1)
    ax.plot(x, mean, color=COLORS[model], label=label, lw=1.6)
    lower = np.maximum(mean-std, 1e-10) if log else mean-std
    ax.fill_between(x, lower, mean+std, color=COLORS[model], alpha=.12, linewidth=0)


def style(ax):
    ax.grid(alpha=.2)
    ax.set_axisbelow(True)


def plot_learning_details(out, rows):
    fig, axes = plt.subplots(5, 3, figsize=(17, 19), layout='constrained', sharex=True)
    for index, (model, label) in enumerate(zip(MODELS, LABELS)):
        selected = [r for r in rows if r['model'] == model and r['mode'] == 'steady' and int(r['step']) >= 2000]
        for column, metric in enumerate(('policy_entropy', 'mixture_entropy', 'temperature')):
            ax = axes[index, column]
            curves = [[float(r[metric]) for r in selected if int(r['seed']) == seed and r.get(metric) is not None and r.get(metric) != '']
                      for seed in range(42, 48)]
            if not all(len(values) == 149 for values in curves):
                ax.text(.5, .5, 'Not applicable', transform=ax.transAxes, ha='center')
            else:
                mean_band(ax, np.arange(2, 151), curves, model, 'Mean ± 1 SD (6 seeds)', log=metric == 'temperature')
                ax.set_yscale('log' if metric == 'temperature' else 'symlog',
                              **({} if metric == 'temperature' else {'linthresh': 2}))
                ax.legend(fontsize=7)
            if index == 0:
                ax.set_title(metric)
            if column == 0:
                ax.set_ylabel(label)
            style(ax)
    for ax in axes[-1]:
        ax.set_xlabel('Environment steps (thousands)')
    fig.suptitle('V3 refine — steady learning by model, mean ± sample SD\nEntropy: symlog with linear interval [-2,2]; temperature: log; independent y ranges', fontsize=13)
    fig.savefig(out/'steady_learning_by_model.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=curves.ROOT)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('--workers must be between 1 and 8')
    root = args.root
    cache = root / 'results/wandb_cache/maze_custom_v3_refine'
    manifest = curves.load_manifest()
    documents, _ = curves.load_histories(manifest, offline=args.offline)
    if not args.offline:
        local = threading.local()
        def fetch(spec):
            if not hasattr(local, 'api'):
                local.api = heatmaps.get_api()
            heatmaps.cache_diagnostic_artifact(manifest, spec, documents[spec['run_id']], local.api)
            return spec['run_id']
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(fetch, spec) for spec in manifest['runs']]
            for number, future in enumerate(as_completed(futures), 1):
                print(f'Artifacts [{number}/90]: {future.result()}', flush=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = root / 'reports/maze_custom_v3_refine/exploration_diagnostics' / stamp
    out.mkdir(parents=True, exist_ok=False)
    docs = [documents[spec['run_id']] for spec in manifest['runs']]
    assert len(docs) == 90 and len({d['wandb_id'] for d in docs}) == 90
    assert {d['run_id'] for d in docs} == {r['run_id'] for r in manifest['runs']}
    records, windows, goals, pairs, sources = [], [], [], [], []
    data = {}
    metric_rows = []
    for d in docs:
        identity = {k:d[k] for k in ['run_id', 'wandb_id', 'model', 'mode', 'seed']}
        folder = cache/'artifacts'/d['wandb_id']
        meta = json.loads((folder/'run.json').read_text(encoding='utf-8'))
        cfg = meta['config']
        assert d['protocol_revision'] == cfg['env']['protocol_revision'] == 1
        assert meta['wandb_run_id'] == d['wandb_id']
        assert cfg['wandb_cfg']['run_name'] == d['run_id']
        assert cfg['seed'] == d['seed'] and cfg['mode']['name'] == d['mode']
        assert cfg['variant']['name'] == d['model']
        assert cfg['env']['episode_length'] is None and cfg['training']['total_steps'] == 150000
        changed_source = []
        for filename, expected in meta['source_sha256'].items():
            path = root/'dac_aes'/filename
            source_bytes = path.read_bytes() if path.is_file() else b''
            if expected not in [hashlib.sha256(source_bytes).hexdigest(),
                                hashlib.sha256(source_bytes.replace(b'\r\n', b'\n')).hexdigest()]:
                changed_source.append(filename)
        cells = np.load(folder/'visited_cells.npy', allow_pickle=False)
        assert cells.shape == (150000,) and cells.dtype == np.dtype('<u2') and cells.max() < 10000
        a = cells.astype(int)
        logs = read_jsonl(folder/'coverage.jsonl')
        events = read_jsonl(folder/'events.jsonl')
        episodes = read_jsonl(folder/'episodes.jsonl')
        assert len(logs) == len(d['history']) == 150
        first = np.full(10000, 150001, dtype=int)
        np.minimum.at(first, a, np.arange(1, 150001))
        h = d['history']
        for i, (row, scalar) in enumerate(zip(logs, h), 1):
            assert row['step'] == scalar['step'] == 1000*i
            assert row['visited_cells'] == scalar['coverage'] == int(np.sum(first <= 1000*i))
            assert row['total_reward'] == scalar['reward']
            start = ((row['step']-1)//30000)*30000 if d['mode'] != 'steady' else 0
            assert row['phase_cells'] == scalar['phase_cells'] == len(np.unique(a[start:row['step']]))
            metric_rows.append({**identity, **row})
        hits = [e for e in events if e['event'] == 'target_hit']
        assert len(hits) == h[-1]['reward']
        schedules = layouts(d['seed'], d['mode'] != 'steady')
        changes = [e for e in events if e['event'] == 'door_change']
        assert len(changes) == (4 if d['mode'] != 'steady' else 0)
        for e in changes:
            vertical, horizontal = schedules[e['phase']]
            assert e['door_openings'] == {'vertical':[list(p) for p in vertical], 'horizontal':[list(p) for p in horizontal]}
            assert e['step'] == e['phase']*30000+1
        near = np.zeros(150000, dtype=bool)
        blocked_visits = 0
        blocked_cells = np.zeros(10000, dtype=bool)
        area = []
        for phase, schedule in enumerate(schedules):
            wall, near_mask = masks(*schedule)
            lo, hi = (phase*30000, (phase+1)*30000) if d['mode'] != 'steady' else (0,150000)
            part = a[lo:hi]
            near[lo:hi] = near_mask.ravel()[part]
            blocked_visits += int(wall.ravel()[part].sum())
            blocked_cells[np.unique(part[wall.ravel()[part]])] = True
            area.append(float(np.mean(near_mask[~wall])))
        x, y = a%100, a//100
        outer = OUTER.ravel()[a]
        rooms = ROOM.ravel()[a]
        counts = np.bincount(a, minlength=10000)
        row = {**identity, 'reward':h[-1]['reward'], 'coverage':int(np.count_nonzero(counts)),
               'outer_edge_2_fraction':float(outer.mean()), 'near_any_wall_2_fraction':float(near.mean()),
               'near_wall_free_area_fraction':float(np.mean(area)),
               'same_cell_fraction':float(np.mean(a[1:]==a[:-1])), 'longest_same_cell_steps':streak(a),
               'obstacle_labeled_steps':blocked_visits,'obstacle_labeled_unique_cells':int(blocked_cells.sum()),
               'door_projections':sum(e.get('door_projection') is not None for e in changes),
               'top10_cells_visit_fraction':float(np.sort(counts)[-10:].sum()/len(a)),
               'rooms_visited':len(set(rooms[rooms>=0].tolist()))}
        for step in [1000, 10000, 30000, 60000, 90000, 120000, 150000]:
            row[f'coverage_{step}'] = int(np.sum(first <= step))
        for room in range(4):
            member = rooms == room
            entered = np.flatnonzero(member)
            row[f'room_{room}_first_step'] = int(entered[0]+1) if len(entered) else None
            row[f'room_{room}_steps'] = int(member.sum())
            row[f'room_{room}_cells'] = int(np.count_nonzero(counts[ROOM.ravel()==room]))
        row['target_rooms_entered'] = int(row['room_1_steps']>0)+int(row['room_2_steps']>0)
        row['target_room_unique_cells'] = row['room_1_cells']+row['room_2_cells']
        for lo in range(0, 150000, 10000):
            hi=lo+10000; part=a[lo:hi]
            room_part=rooms[lo:hi]
            window={**identity,'start_step':lo,'stop_step':hi,'phase':lo//30000,
                    'new_global_cells':int(np.sum((first>lo)&(first<=hi))),
                    'window_unique_cells':len(np.unique(part)),
                    'outer_edge_2_fraction':float(outer[lo:hi].mean()),
                    'near_any_wall_2_fraction':float(near[lo:hi].mean()),
                    'same_cell_fraction':float(np.mean(part[1:]==part[:-1])),
                    'target_room_interior_fraction':float(np.mean((room_part==1)|(room_part==2)))}
            windows.append(window)
        for lo, hi, prefix in [(0,1000,'warmup'),(1000,10000,'early_learning'),(120000,150000,'late')]:
            row[prefix+'_same_cell_fraction']=float(np.mean(a[lo+1:hi]==a[lo:hi-1]))
            row[prefix+'_near_wall_fraction']=float(near[lo:hi].mean())
            row[prefix+'_outer_edge_fraction']=float(outer[lo:hi].mean())
            row[prefix+'_new_cells']=int(np.sum((first>lo)&(first<=hi)))
        for e in episodes:
            if e['event']!='start':continue
            end=next((f['step'] for f in episodes if f['event']=='end' and f['episode']==e['episode']),150000)
            if end==e['step']:continue
            part=a[e['step']:end];px,py=part%100,part//100
            for target, (tx,ty) in enumerate(e['target_cells']):
                dist=np.sqrt((px-tx)**2+(py-ty)**2)
                cheb=np.maximum(np.abs(px-tx),np.abs(py-ty))
                goals.append({**identity,'episode':e['episode'],'start_step':e['step'],'stop_step':end,
                              'target':target,'target_x':tx,'target_y':ty,
                              'min_visited_cell_center_distance':float(dist.min()),
                              'steps_within_2_cells_chebyshev':int(np.sum(cheb<=2)),
                              'steps_within_5_cells_chebyshev':int(np.sum(cheb<=5)),
                              'visited_target_cell':bool(np.any(cheb==0))})
        records.append(row)
        data[(d['model'],d['mode'],d['seed'])]={'cells':a,'history':h,'logs':logs,'near':near,'outer':outer,'row':row}
        sources.append({**identity,'recorded_source_sha256':meta['source_sha256'],
                        'source_files_different_from_local':changed_source,'artifact':json.loads((folder/'artifact_source.json').read_text()),
                        'files':{n:sha(folder/n) for n in ['run.json','visited_cells.npy','coverage.jsonl','events.jsonl','episodes.jsonl']}})

    for model in MODELS:
        for seed in range(42,48):
            f=data[(model,'drift_fixed',seed)]
            r=data[(model,'drift_random',seed)]
            diff=np.flatnonzero(f['cells']!=r['cells'])
            pairs.append({'model':model,'seed':seed,'identical_cell_history':not len(diff),
                          'first_different_step':int(diff[0]+1) if len(diff) else None,
                          'fixed_reward':f['row']['reward'],'random_reward':r['row']['reward']})

    group_rows=[]
    metrics=['coverage','outer_edge_2_fraction','near_any_wall_2_fraction','same_cell_fraction',
             'longest_same_cell_steps','top10_cells_visit_fraction','target_rooms_entered',
             'warmup_same_cell_fraction','early_learning_same_cell_fraction','late_same_cell_fraction',
             'warmup_near_wall_fraction','late_near_wall_fraction','late_new_cells',
             'coverage_1000','coverage_10000','coverage_30000','room_0_cells','room_1_cells','room_2_cells','room_3_cells']
    metrics.append('target_room_unique_cells')
    summary={}
    for mode in MODES:
        summary[mode]={}
        for model in MODELS:
            rr=[r for r in records if r['mode']==mode and r['model']==model]
            assert len(rr)==6
            group={'model':model,'mode':mode,'n':6,'positive_reward_seeds':sum(r['reward']>0 for r in rr),
                   'total_reward':sum(r['reward'] for r in rr),
                   'entered_both_target_rooms':sum(r['target_rooms_entered']==2 for r in rr),
                   'entered_at_least_one_target_room':sum(r['target_rooms_entered']>=1 for r in rr)}
            for key in metrics:
                for stat,value in moments([r[key] for r in rr]).items():group[key+'_'+stat]=value
            group_rows.append(group);summary[mode][model]=group

    write_csv(out/'runs.csv', records)
    write_csv(out/'windows_10k.csv', windows)
    write_csv(out/'targets.csv', goals)
    write_csv(out/'groups.csv', group_rows)
    write_csv(out/'drift_mode_pairs.csv', pairs)
    write_csv(out/'learning_metrics.csv', metric_rows)
    plot_learning_details(out, metric_rows)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')

    plt.rcParams.update({'font.size':10,'axes.titlesize':11,'savefig.dpi':170})
    fig, axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for model,label in zip(MODELS,LABELS):
        dd=[data[(model,'steady',s)] for s in range(42,48)]
        mean_band(axes[0,0],np.arange(1,151),[[r['coverage'] for r in d['history']] for d in dd],model,label)
        ww=[[r for r in windows if r['model']==model and r['mode']=='steady' and r['seed']==s] for s in range(42,48)]
        for ax,key,scale in [(axes[0,1],'new_global_cells',1),(axes[1,0],'near_any_wall_2_fraction',100),(axes[1,1],'same_cell_fraction',100)]:
            mean_band(ax,np.arange(5,150,10),[[r[key]*scale for r in w] for w in ww],model)
    axes[0,0].set(title='Cumulative unique cells',ylabel='Cells')
    axes[0,0].legend(fontsize=9)
    axes[0,1].set(title='New global cells per 10k steps',ylabel='Cells / 10k steps')
    axes[1,0].set(title='Within 2 grid cells of an outer boundary or internal wall',ylabel='Steps (%)',ylim=(0,101))
    axes[1,1].set(title='Consecutive observations in the same 1x1 cell',ylabel='Transitions (%)',ylim=(0,101))
    for ax in axes.flat:style(ax);ax.set_xlabel('Environment steps (thousands)')
    fig.suptitle('Custom v3 refine (SAlpha) — steady: all 6 seeds per model, mean ± 1 SD\nSame-cell observations and wall proximity are proxies, not collision counts',fontsize=13)
    fig.savefig(out/'steady_behavior.png');plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for model,label in zip(MODELS,LABELS):
        dd=[data[(model,'steady',s)]['logs'][1:] for s in range(42,48)]
        for ax,key,log in [(axes[0,0],'policy_entropy',False),(axes[0,1],'mixture_entropy',False),(axes[1,0],'temperature',True),(axes[1,1],'alpha_mean',False)]:
            if all(key in r for logs in dd for r in logs):
                mean_band(ax,np.arange(2,151),[[r[key] for r in logs] for logs in dd],model,label,log)
    axes[0,0].axhline(-2,c='gray',ls='--',lw=1,label='SAC policy-entropy target')
    axes[0,1].axhline(-2,c='gray',ls='--',lw=1,label='Dynamic-beta mixture-entropy target')
    axes[0,0].set(title='SAlpha policy mixed-measure entropy (replay minibatch)',ylabel='H(policy)')
    axes[0,1].set(title='DAC mixture-entropy estimator (replay minibatch)',ylabel='H(mixture)')
    axes[1,0].set(title='Entropy coefficient beta / SAC temperature',ylabel='Coefficient',yscale='log')
    beta_values=[r['temperature'] for model in MODELS for s in range(42,48)
                 for r in data[(model,'steady',s)]['logs'][1:]]
    axes[1,0].set_ylim(min(beta_values)*.5,max(beta_values)*2)
    axes[1,1].axhline(.5,c='gray',ls='--',lw=1,label='Fixed DAC mixing alpha')
    axes[1,1].set(title='Learned DAC mixture weight',ylabel='Mean alpha',ylim=(.45,1.01))
    for ax in axes.flat:style(ax);ax.set_xlabel('Environment steps (thousands)');ax.legend(fontsize=8)
    fig.suptitle('Custom v3 refine (SAlpha) — steady: learning metrics, all 6 seeds per model, mean ± 1 SD\nValues are sampled training minibatch estimates; they are not action measurements at the current state',fontsize=12)
    fig.savefig(out/'steady_learning.png');plt.close(fig)

    wall,_=masks(*layouts(42,False)[0])
    fig,axes=plt.subplots(2,5,figsize=(19,8),layout='constrained')
    for col,(model,label) in enumerate(zip(MODELS,LABELS)):
        counts=np.asarray([np.bincount(data[(model,'steady',s)]['cells'],minlength=10000).reshape(100,100) for s in range(42,48)])
        prob=counts.mean(axis=0)/150000
        im=axes[0,col].imshow(np.ma.masked_where(prob==0,prob),origin='lower',extent=(0,100,0,100),cmap='inferno',norm=LogNorm(1e-6,.1))
        support=(counts>0).sum(axis=0)
        im2=axes[1,col].imshow(np.ma.masked_where(wall&(support==0),support),origin='lower',extent=(0,100,0,100),cmap='viridis',vmin=0,vmax=6)
        axes[0,col].set_title(label)
        for ax in axes[:,col]:
            ax.set_facecolor('#cccccc');ax.scatter([75.5,25.5],[25.5,75.5],c='cyan',marker='x',s=35,lw=1.6)
            ax.scatter([.5],[.5],c='lime',marker='o',s=15);ax.set_xticks([0,50,100]);ax.set_yticks([0,50,100])
        axes[1,col].set_xlabel('x')
    axes[0,0].set_ylabel('y — mean step probability')
    axes[1,0].set_ylabel('y — number of seeds visiting cell')
    fig.colorbar(im,ax=axes[0,:].tolist(),shrink=.8,label='Mean probability per cell (log scale)')
    fig.colorbar(im2,ax=axes[1,:].tolist(),shrink=.8,label='Seeds visiting a cell (0–6)',ticks=range(7))
    fig.suptitle('Custom v3 refine (SAlpha) — steady: all 6 seeds, including reward-positive runs\nCyan crosses: target cells; green dot: start; gray: walls / unvisited cells (top)',fontsize=13)
    fig.savefig(out/'steady_spatial.png');plt.close(fig)

    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    phase_rows=[]
    for ridx,mode in enumerate(['drift_random','drift_fixed']):
        for model,label in zip(MODELS,LABELS):
            dd=[data[(model,mode,s)] for s in range(42,48)]
            nov=[];unique=[];nearby=[]
            for seed,d in zip(range(42,48),dd):
                prev=0;nv=[];uv=[];bv=[]
                for phase in range(5):
                    lo,hi=phase*30000,(phase+1)*30000
                    coverage=d['history'][hi//1000-1]['coverage']
                    nv.append(coverage-prev);prev=coverage
                    uv.append(len(np.unique(d['cells'][lo:hi])));bv.append(d['near'][lo:hi].mean()*100)
                    phase_rows.append({'model':model,'mode':mode,'seed':seed,'phase':phase,'new_global_cells':nv[-1],
                                       'phase_unique_cells':uv[-1],'near_wall_percent':bv[-1]})
                nov.append(nv);unique.append(uv);nearby.append(bv)
            for ax,values in zip(axes[ridx], [nov,unique,nearby]):mean_band(ax,np.arange(1,6),values,model,label)
        for c,(title,ylabel) in enumerate([('New global cells','Cells'),('Cells visited within the phase','Cells'),('Near walls / outer boundary','Steps (%)')]):
            axes[ridx,c].set(title=mode+' — '+title,ylabel=ylabel,xlabel='30k-step door phase',xticks=range(1,6));style(axes[ridx,c])
        axes[ridx,2].set_ylim(0,101)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Custom v3 refine (SAlpha) — drift modes: mean ± 1 SD over 6 seeds\nWithin-phase coverage includes revisits to cells seen in previous phases',fontsize=13)
    fig.savefig(out/'drift_phases.png');plt.close(fig)
    write_csv(out/'phases.csv',phase_rows)

    provenance={'protocol':'maze_custom_v3_refine','protocol_revision':1,'n_runs':90,'n_seeds_per_group':6,
                'data_source':'Run-owned W&B artifacts cached locally; no training or simulation rollouts',
                'validation':['All 13.5M post-action cell IDs valid','All 13,500 scalar checkpoints match exact prefixes',
                              'Per-phase coverage matches cell histories','Every event target hit matches cumulative reward',
                              'Source hashes checked against local files; differences listed per run without claiming identical implementations','All door schedules match logged events'],
                'definitions':{'near_wall':'Cell within Chebyshev distance 2 of any obstacle cell, or x/y cell index <2 or >=98',
                               'same_cell':'Adjacent recorded post-action observations have equal 1x1 cell IDs; not exact zero displacement',
                               'target_distance':'Euclidean distance between visited cell center and target cell center; approximate continuous distance',
                               'room_interiors':'x/y indices <48 or >=53; wall/door bands excluded',
                               'uncertainty':'Arithmetic mean ± sample SD (ddof=1) over 6 independent seeds; drift modes have paired seeds'},
                'warnings':['Exact actions and collision flags were not stored, so collision counts and historical action saturation are unavailable',
                            'Training entropy is evaluated on replay minibatches, not necessarily the current behavior state',
                            'Cell IDs and wall proximity are grid-resolution proxies; they do not identify exact collisions or zero displacement',
                            'Reward-positive runs reset; target locations may then change in drift_random',
                            'Drift modes are not independent samples when targets are never hit',
                            'This report does not compare different environments or establish causes by intervention'],
                'sources':sources}
    provenance['analysis_sha256']=sha(Path(__file__))
    (out/'report.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    print('OUTPUT',out, flush=True)
    for mode in MODES:
        print(mode)
        for model in MODELS:
            g=summary[mode][model]
            print(model,'coverage',round(g['coverage_mean'],1),'SD',round(g['coverage_std'],1),
                  'edge%',round(100*g['outer_edge_2_fraction_mean'],1),'wall%',round(100*g['near_any_wall_2_fraction_mean'],1),
                  'same%',round(100*g['same_cell_fraction_mean'],1),'late_new',round(g['late_new_cells_mean'],1),
                  'both_rooms',g['entered_both_target_rooms'],'any_room',g['entered_at_least_one_target_room'])
    print('identical_drift_pairs',sum(r['identical_cell_history'] for r in pairs),'/30')


if __name__=='__main__':
    main()
