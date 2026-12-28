"""Render the study report entirely from the replay artifacts."""
from run_experiment import POLICIES, ADAPT, WIDE, DEEP, NULL, SINGLE, STATIC, PRIORS, ACCS


def ci(stat):
    lo, hi = stat['ci95']
    return f"{stat['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}]"


def pct(stat):
    return f"{100*stat['mean']:.5f}"


def write_report(out, s, gpu, checks):
    rows = []
    def line(*items):
        rows.append(' '.join(map(str,items)))
    def table(labels):
        line()
        line('| '+' | '.join(labels)+' |')
        line('|'+'---|'*len(labels))
    def row(*items):
        line('| '+' | '.join(map(str,items))+' |')
    def verdict(x):
        return 'PASS' if x else 'FAIL'
    def cells():
        for mode, cond in s['results'].items():
            for prior, accuracies in cond.items():
                yield mode, prior, accuracies
    measured = s['results']['measured']
    ratio = s['ratios'][-1]
    m = measured['uniform']['0.85']
    line('# R2-P3 · Speculative trees under delayed conditioning')
    line()
    line('**'+('PASS' if s['passed'] else 'KILL')+' on the '+s['mode']+' split.**',
         f'On the A800, batching four branches cost {ratio:.12f} single steps.',
         'With the uniform prior, Wide beat Deep on early completion by',
         f"{m['reversal_pp']['E_wide_minus_deep']['completion']['mean']:.3f} pp.",
         'Deep beat Wide on late completion by',
         f"{m['reversal_pp']['L_deep_minus_wide']['completion']['mean']:.3f} pp.",
         'The late DINO difference (Deep minus Wide) was',
         f"{m['reversal_pp']['L_deep_minus_wide']['F_dino']['mean']:+.6f} pp.")
    line()
    line('The static policy already scored',
         pct(m['pooled'][STATIC]['F_dino'])+'% and',
         pct(measured['skewed']['0.85']['pooled'][STATIC]['F_dino'])+'% DINO under measured batching',
         'for uniform and skewed actions. Even perfect predictions at the 100% ceiling could not add the required five points.',
         'At 85% forecast accuracy the adaptive policy beat the single-path and null baselines under both priors.',
         'Its gains over static were',
         f"{m['adaptive_minus_pp'][STATIC]['F_dino']['mean']:+.6f} pp and",
         f"{measured['skewed']['0.85']['adaptive_minus_pp'][STATIC]['F_dino']['mean']:+.6f} pp, respectively.")
    line()
    line('The task is delayed-conditioning sequential generative inference with frozen SD1.5.',
         'The packet identifies a text prompt. No physical control, environment dynamics,',
         'network traces or robotic outcomes were measured.')
    line()
    line('## Registered decision')
    table(['Gate','Requirement','Result'])
    for (key, passed),desc in zip(s['gates'].items(),[
        'Six-slot analytical and DP error below 1e-9',
        'Early Wide and late Deep each lead by ≥5 pp on completion and DINO',
        'At accuracy 0.75 or 0.85, DINO gains ≥5 pp over static and ≥3 pp over each correction baseline, lower CIs >0',
        'Both the reversal and the utility advantage hold with measured batching']):
        row(key,desc,verdict(passed))
    line()
    line('Overall gates require both priors and both execution models at a common realistic accuracy.',
         'The measured-survival gate examines the measured model separately.',
         'The per-cell tests below also show what happens without that conjunction.')
    line()
    line('## A · Six-slot check')
    line()
    line('The two packet times follow slots four and five. If the packet is absent after slot four,',
         'one additional branch step maximizes coverage at depth two. The true branch then gets the remaining slots.')
    table(['Depths after slot four','Early','Late'])
    for key,(e,l) in checks['toy']['rows'].items():
        row(key,f'{100*e:g}%',f'{100*l:g}%')
    line()
    line('The two leading values are 0.25 + 0.75p and 0.50 + 0.25p for early probability p.',
         f"The crossover is {checks['toy']['p_early_crossover']}. Maximum error over the table, crossover and",
         f"101 DP comparisons was {checks['toy']['error']:.4g}.")
    line()
    line('## B · GPU 1 latency')
    table(['Operation','Median ms','p90 ms','Step ratio'])
    for i, step in gpu['step'].items():
        row(f'DDIM B={i}, CFG batch {2*int(i)}',f"{step['median_ms']:.7f}",
            f"{step['p90_ms']:.7f}", f"{s['ratios'][int(i)-1]:.12f}")
    for k,label in [('text_bank','Tokenize and encode four prompts plus null'),
                    ('text_online_cfg','Online single prompt plus null'),
                    ('text_cached_gather','Cached lookup alone'),('init_noise_pair','Initial and edit noise'),
                    ('renoise','Re-noise'),('decode','VAE decode'),('dino_eval_only','DINO evaluation only')]:
        row(label,f"{gpu[k]['median_ms']:.7f}",f"{gpu[k]['p90_ms']:.7f}",'—')
    line()
    line(f"{gpu['gpu']}, fp16, one warm model, 20 warmups and 100 synchronized wall-clock samples per operation.",
         f"The GPU measurement window was {gpu['gpu_elapsed_s']:.3f} s ({gpu['gpu_elapsed_s']/60:.4f} GPU-min).",
         'Raw nanoseconds and model versions are in [gpu_latency_profile.json](gpu_latency_profile.json).')
    line()
    line(f"Every policy has D = {s['deadline_ms']:.7f} ms, comprising {s['setup_ms']:.7f} ms of prompt-bank and noise setup,",
         f"12 × {s['c_ms'][0]:.7f} ms, {s['renoise_ms']:.7f} ms of edit headroom and one {s['decode_ms']:.7f} ms decode.",
         'The bank is rebuilt once per episode for all methods. Context gathering and writing the next latent and clean estimate',
         'are included in every step. A re-noising call consumes its measured time only when used.',
         'The clock includes packet waiting and any in-flight batch. No early release before the packet.')
    line()
    line('These are deterministic replays of measured median service times. Tail jitter, CPU policy dispatch, cold loading,',
         'offline planning, evaluation-only DINO and archival disk I/O are outside the online service model.',
         'The reported wall times do not establish live deadline reliability. The counterfactual library used B=8 for UNet',
         'and B=4 for decoding across episodes. Each policy pays the corresponding B=1…4 service cost and one B=1 decode.',
         'Common cached outputs remove batch-specific fp16 variation from comparisons.')
    line()
    line('## C · Design and metrics')
    line()
    line('Each of 48 independent noise states supplies four paired references. Actions in prior order are a London bus,',
         'an underwater turtle, a kitten portrait and a mountain landscape. Exact prompts are in the profile.',
         f"The mean within-episode off-diagonal DINO cosine was {s['different_action_DINO_cosine']['mean']:.6f}.",
         'Action probabilities are uniform or (0.40, 0.25, 0.20, 0.15) in both regimes.')
    line()
    line('DDIM uses eight deterministic steps, CFG 7.5 and the local scheduler noise schedule at',
         ', '.join(map(str,gpu['timesteps']))+'. Latents are 4 × 64 × 64 and RGB images are 512 × 512.',
         'The full target is the final scheduler output. A partial path uses the Tweedie estimate from its last paid step.',
         'The latent and image scores are cosines clipped to [0,1] against the same episode and true action.',
         'Image features are normalized DINOv2-with-registers Base CLS vectors after bicubic resize to 256,',
         '224 center crop and ImageNet normalization. Exact references score one by identity.',
         'Completion requires all eight steps under the true action. A repaired path can score well without completing.')
    line()
    line('Mean faithful-prefix scores, pooled equally across actions and episodes')
    table(['Paid steps']+[str(k) for k in range(1,9)])
    for i, metric in enumerate(['Latent','DINO']):
        row(metric,*[f'{pair[i]:.6f}' for pair in s['depth_means']])
    line()
    line('The two equiprobable regimes put equal mass on slots (6,7) or (9,10) after setup.',
         'Packet times from the common clock origin are',
         ', '.join(f'{t:.7f}' for t in s['arrival_ms'])+' ms.',
         'With symmetric accuracy q, an early forecast gives probabilities (q/2, q/2, (1−q)/2, (1−q)/2).',
         'A late forecast swaps those pairs. Even at q=1 the slot stays unknown.',
         'All actions, slots and forecast outcomes are integrated exactly for each episode.')
    line()
    line('### Scheduling and information')
    line()
    line('The DP state contains four depths, elapsed half-nanosecond ticks and packet status.',
         'Before arrival, each feasible batch advances a subset of distinct actions by one, or the scheduler waits',
         'to the next possible arrival. Sequential execution allows only singletons. A nonpreemptible batch can cross a packet time.',
         'On receipt, only the true branch continues to its endpoint or the deadline. Otherwise the scheduler optimizes again',
         'under the surviving arrival distribution. The recurrence sums the reward for arrivals crossed and the unnormalized',
         'future value for later arrivals. The DP fixes the no-packet plans before any slot is replayed.',
         'See [schedules.json](schedules.json) and [sanity_check.json](sanity_check.json).')
    line()
    line('Both primary DPs maximize expected DINO utility over this action space, using action-specific prefix curves.',
         'Static uses the equal regime mixture. Adaptive uses the forecast posterior.',
         'The separate completion-only optima below isolate the effect of changing the objective.',
         'Wide batches the shallowest branches that fit before each possible observation, breaking ties by prior order.',
         'Deep completes the most probable branch first. Wait starts a fresh path on receipt.')
    line()
    line('The null baseline chooses a fixed cap of 1–7 empty-prompt steps using average utility across arrivals and actions.',
         'Single-path speculates action 0 until receipt or depth eight. On a miss it selects among direct switches from any',
         'cached nonterminal prefix, SDEdit-style perturbation of the latest clean estimate at each of eight scheduler noise',
         'levels, and restart from the initial latent. Each repair uses the remaining paid steps up to the endpoint.',
         'The edit noise is shared across alternatives within an episode. This is a finite-grid comparison, with no claim',
         'of reproducing another implementation. Wasted steps count discarded branch work and rolled-back prefixes.',
         'Retained null or wrong-prompt work still counts toward executed steps and wall time.')
    line()
    if s['mode']=='dev':
        line('Four-fold cross-fitting by episode index modulo four estimates every prefix curve, null cap and repair choice',
             'on 36 other episodes. At arrival the repair rule may condition on the observed slot and action.',
             'No choice sees its own reference. The confirm split was never loaded or evaluated.')
    else:
        line('Decisions use the saved development calibration. The confirmation outcomes are used for scoring only.')
    line()
    line('### Reversal, percentage-point differences')
    table(['Cost','Prior','Early Wide − Deep completion','Early DINO [95% CI]',
           'Late Deep − Wide completion','Late DINO [95% CI]','Gate 2'])
    for mode,prior,accs in cells():
        test = accs['0.85']
        e,l = test['reversal_pp'].values()
        row(mode,prior,f"{e['completion']['mean']:+.5f}",ci(e['F_dino']),
            f"{l['completion']['mean']:+.5f}",ci(l['F_dino']),verdict(test['gate2']))
    line()
    line('Late packets expose the difference between endpoints and useful previews.',
         'Wide can miss every late eight-step endpoint while returning several high-fidelity partial paths.',
         'Deep completes the top action and leaves the other actions with poorer previews.')
    line()
    line('### All policies at 0.85 accuracy')
    line()
    line('Completion, latent and DINO are percentages. Time and waste are equal-regime means.')
    for mode, prior, accs in cells():
        line()
        line(f'**{mode.capitalize()} · {prior}**')
        table(['Policy','E complete','L complete','E DINO','L DINO','Latent','DINO','ms','Waste'])
        a = accs['0.85']
        for name in POLICIES:
            e,l,b = (a[r][name] for r in ('E','L','pooled'))
            row(name,pct(e['completion']),pct(l['completion']),pct(e['F_dino']),pct(l['F_dino']),
                pct(b['F_lat']),pct(b['F_dino']),f"{b['wall_ms']['mean']:.4f}",f"{b['wasted_steps']['mean']:.4f}")
    line()
    line('### Pooled adaptive DINO gains in pp')
    line()
    line('Brackets are two-sided 95% percentile intervals from 2,000 paired bootstrap draws of the 48 episode IDs.',
         'The same draws preserve all within-episode dependence. Intervals condition on the fitted rules and measured profile.',
         'They exclude timing uncertainty and refitting. The unit CSV has 8,064 rows, with forecasts and actions integrated,',
         'so repeated settings do not increase the independent sample size.')
    table(['Cost','Prior','q','vs static','vs single path','vs null','Gate 3'])
    for mode,prior,accs in cells():
        for q, a in accs.items():
            row(mode,prior,q,*[ci(a['adaptive_minus_pp'][name]['F_dino']) for name in (STATIC,SINGLE,NULL)],
                verdict(a['gate3']) if float(q)<1 else 'Upper bound')
    line()
    line('### Repair and objective checks')
    table(['Prior','Direct only DINO %','Re-noise only DINO %','Selected DINO %','Null DINO %'])
    for prior,accs in measured.items():
        b = accs['0.85']['pooled']
        row(prior,*[pct(b[key]['F_dino']) for key in ('direct','edit',SINGLE,NULL)])
    line()
    c = s['correction_counts']
    line(f"Across fold × arrival × wrong-action decisions, {c.get('switch',0)} selected direct switching,",
         f"{c.get('edit',0)} selected re-noising and {c.get('true',0)} selected a fresh start.",
         'These counts describe selected rules, without probability weighting.',
         'Each direct-only or re-noise-only score includes the same top-1 hits as the selected policy.',
         'The selected policy also allows restarting on a miss.')
    line()
    line('With exact completion as the sole DP objective, pooled completion percentages are')
    table(['Cost','Prior','Static','Adaptive 0.75','Adaptive 0.85','Adaptive 1.0'])
    for mode,priors in s['completion_optimal'].items():
        for prior,values in priors.items():
            row(mode,prior,f"{100*values['0.85']['static']:.4f}",
                *[f"{100*values[str(q)]['adaptive']:.4f}" for q in ACCS])
    line()
    line('### Failure examples at measured cost and q = 0.85')
    table(['Prior','Comparison','Episode','First DINO %','Second DINO %','Gap pp'])
    for prior,accs in measured.items():
        for k in ('late','static'):
            case = accs['0.85']['worst_paired_examples'][k]
            x,y = case['first_dino'], case['second_dino']
            row(prior,case['first']+' − '+case['second'],gpu['seeds'][case['index']],
                f'{100*x:.6f}',f'{100*y:.6f}',f'{100*(x-y):+.6f}')
    line()
    line('These are minimum paired differences, averaged over the late regime for Deep versus Wide',
         'and over both regimes for the adaptive versus static comparison.')
    line()
    line('## D · Batch and repair sensitivity')
    line()
    line('For q = 0.85 the hypothetical cost family is c(B)/c(1) = 1 + (B−1)(ρ−1)/3.',
         'The exact sweep covers ρ from 1 to 4. Between waits the clock advances by an integer number of calls',
         'plus an integer number of additional branches times (ρ−1)/3. The sweep solves the DP at every candidate',
         'arrival or deadline equality and inside every open interval. Rational bounds and isolated points appear in',
         '[phase_boundary.csv](phase_boundary.csv). The full measured cost vector is evaluated separately.',
         'A single ratio cannot specify all real batch latencies.')
    line()
    line('Let R be the pooled utility of perfect top-1 hits and restarts on misses. Efficiency e recovers a fraction',
         'of the remaining gap, giving R + e(1−R). For tree score U the tie is (U−R)/(1−R), and the 3 pp limit',
         'is (U−R−0.03)/(1−R). This sensitivity parameter describes hypothetical repair quality.',
         'The A800 point uses actual chosen repair scores. All thresholds here compare means.')
    table(['Prior','A800 tie e','A800 e for 3 pp','Actual e','Max tree − static pp in sweep','Any mean gate 3 region'])
    for prior,d in s['phase_boundary'].items():
        row(prior,*[f'{d[k]:.7f}' for k in ('measured_tie_e','measured_max_e_for_3pp',
            'measured_correction_e','largest_adaptive_static_pp')],str(d['any_mean_gate3_region']))
    line()
    line('![The hypothetical DINO tie threshold declines as batching gets more expensive. The adaptive gain over static remains below five points.](phase_diagram.png)')
    line()
    line('Curves show interval interiors. The CSV gives exact values at isolated boundaries.',
         'The forecast gain stays below five points across the entire sweep, even where the tree outperforms correction.')
    line()
    line('## Reproduction')
    line()
    line('The development run used these commands in the experiment directory. The GPU worker ran once.',
         'CPU replay and validation use the saved scores and trajectory cache.')
    line()
    line('```bash')
    line('export CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR="$PWD"')
    line('PY=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python')
    line('timeout -k 3s 855s "$PY" -B -u measure.py dev > measurement.log 2>&1')
    line('"$PY" -B run_experiment.py --mode dev --reuse')
    line('"$PY" -B validate.py')
    line('```')
    line()
    line('In a fresh experiment directory the single entry point is `"$PY" -B run_experiment.py --mode dev`.',
         'It refuses to overwrite the GPU profile. Confirmation has a separate directory and requires both',
         'an explicit mode and environment guard. The loader appends an existing local fallback for MarkupSafe.',
         'The trajectory tensor and normalized reference embeddings live in `cache/trajectories.pt`.',
         'Endpoint scores are in [fidelity_cache.csv](fidelity_cache.csv).',
         'See [per_unit_results.csv](per_unit_results.csv) and [summary.json](summary.json) for full precision.')
    (out/'REPORT.md').write_text('\n'.join(rows)+'\n')
