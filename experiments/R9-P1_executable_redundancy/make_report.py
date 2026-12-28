"""Render report tables from the verified artifact set."""
import guard
import json
import csv
from pathlib import Path
from common import OUT, ARMS, REGIMES


def load(name):
    return json.loads((OUT/(name+'.json')).read_text())


def rows(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


lines = []
def prose(s):
    lines.extend([s.strip(),''])


def table(header, body):
    def render(row):
        return '| '+' | '.join(map(str,row))+' |'
    lines.extend([render(header),render(['---']*len(header))])
    lines.extend(render(row) for row in body)
    lines.append('')


def fmt(x):
    return f'{x:.4f}'


def band(v,lo,hi):
    return f'{v:+.3f} [{lo:+.3f}, {hi:+.3f}]'


a = load('stage_a_summary')
b = load('stage_b_summary')
c = load('stage_c_bfcl_summary')
verdict = load('gate_verdict')
assert load('verification')['verification']=='PASS'
ci = {(r['regime'],int(r['b']),r['metric'],r['contrast']):r for r in rows('stage_b_intervals')}


def interval(r='Sparse',bits=4,metric='acc',pair='E-S'):
    row = ci[r,bits,metric,pair]
    return band(*(float(row[k]) for k in ('estimate','lower','upper')))


prose("""# R9-P1 · Executable consequences as redundancy

**KILL. Five of seven gates passed.** In Sparse at 4 bits the outcome tag recovered 93.13% of outcomes, versus 64.05% for canonical syntax and 63.47% for GF(16) parity. A structured checksum of successful transfers recovered **96.65%** at the same cost. It also won at 2 bits. The central claim of superiority over both classical baselines fails.

This is evidence that state-dependent equivalence matters. It does not establish that arbitrary outcome hashing is the best use of scarce bits. The winning checksum ranks initially occupied edges first, then sums ranks over successful transfers. For a small set of plausible successful moves this can keep alternatives distinct where a random hash collides. The checksum itself uses execution. The comparison therefore tests how to encode execution information.

## Decision from Stage B only

Effects are percentage points with simultaneous 95% intervals. LB and UB denote their lower and upper endpoints. All gates were required.""")
tests = [
    ('Sparse 4, E−S','LB ≥ 5',interval()),
    ('Sparse 4, E−C and E−P','both LBs ≥ 2',interval(pair='E-C')+' and '+interval(pair='E-P')),
    ('Sparse minus Dense 4, E−S','LB ≥ 3',interval('Sparse-Dense')),
    ('Trace 4, E−S','inside [−1, 1]',interval('Trace')),
    ('Sparse 4, wrong state E−C','UB ≤ 0.5',interval(metric='wrong',pair='E-C')),
    ('P, all regimes at 8 and 12','exact program and outcome','100.0000% at both rates'),
    ('Sparse 2, E−S','LB > 0',interval(bits=2))]
table(['Gate','Comparison','Requirement','Observed','Verdict'],
      [[k,*v,verdict['gates'][k]] for k,v in zip(verdict['gates'],tests)])

prose(r"""## A · Analytical check

For two equally likely classes, each with $k$ equiprobable programs, let $M=2^b$. With an independent uniform tag per class, only a collision can cause error. Collision probability $1/M$ and conditional error $1/2$ give $A_E=1-1/(2M)$. For syntax, occupancies in one bucket are independent $X,Y\sim\mathrm{Binomial}(k,1/M)$. MAP discards the smaller mass, giving $A_S=1-M\mathbb{E}[\min(X,Y)]/(2k)$. The code evaluates the exact rational expectation by both a double sum and a squared survival sum.

More generally, fix all other classes and one bucket. The maximum class mass is convex in the remaining class's bucket mass. For class total $w$, any partition into syntax groups gives mass in $[0,w]$ of mean $w/M$. The chord between 0 and $w$ upper bounds its expected maximum. A single class tag attains this bound. Replacing each class in turn proves weak dominance in expectation under independent uniform hashes and class-preserving syntax groups. This proof does not cover optimized checksums or the Trace canonicalizer.""")
table(['b','k','Outcome %','Syntax %','Gain pp'],
      [[r['b'],r['k'],fmt(100*r['outcome']),fmt(100*r['syntax']),f"{r['gain_pp']:.6f}"] for r in a['miniature']])
prose(f"""For each class with unconditional masses (0.498, 0.001, 0.001), all 4⁶ syntax tables give only **{a['skew_gain_pp']:.9f} pp** gain at 2 bits. Counting programs alone ignores how little probability the alternatives carry.

GF(16) uses the polynomial x⁴+x+1 and distinct coefficients 1 through 8. Subtract the six known contributions by XOR. The two lost symbols have coefficient matrix with rows (1,1) and (aᵢ,aⱼ). The determinant aᵢ XOR aⱼ is nonzero. Explicit inversion recovered **{a['mds_passed']:,}/7,168** for all 28 position pairs and 256 values per pair. Verification separately enumerated the syndrome images.

## B · Frozen ring experiment

Each of 1,024 calibration and 4,096 DEV sessions per regime has an independent uniform eight-nibble program and uniform unordered erasure pair. NumPy PCG64 uses seed lists [912027, split, regime], with split 1/2 for calibration/DEV and regime 1/2/3 for Sparse/Dense/Trace. Both endpoints share the initial counters. Sparse and Trace start with independent Bernoulli(0.25) counters. Dense starts with eight at each site. Move one unit clockwise if available, otherwise do nothing. Outcome includes final counters and success count. Trace appends the original sequence.

Every decoder executes all 256 completions, filters on the tag of the sampled truth, and counts survivors per outcome under a uniform prior. The truth scores 1/t when among t maximizing outcomes and zero otherwise. Wrong state is the tied MAP probability of a terminal vector different from the true vector. It includes missed changes. Equal terminal vectors imply equal successful edge counts because their difference would be a constant circulation and a nonzero circulation requires at least 16 moves. Consequently B1.5 mirrors the E−C accuracy deficit here. Trace can have a wrong program with the right state.

### Accuracy by session, in percent""")
table(['Regime','Tag','Total',*ARMS,'C winner'],
      [[r['regime'],r['b'],r['forward'],*[fmt(r['accuracy'][m]) for m in ARMS],r['winner']] for r in b['cells']])
prose('### Paired differences in pp')
table(['Regime','Tag','E−S','E−P','E−C','S−S_raw'],
      [[r['regime'],r['b'],*[interval(r['regime'],r['b'],pair=p) for p in ('E-S','E-P','E-C','S-S_raw')]]
       for r in b['cells']])
prose('### Wrong terminal state, in percent')
table(['Regime','Tag',*ARMS],
      [[r['regime'],r['b'],*[fmt(r['wrong'][m]) for m in ARMS]] for r in b['cells']])
prose(f"""### Interpretation and simultaneous inference

Static canonicalization preserves the order of every pair with modular difference 0 or ±1. All other pairs access disjoint counters, so swapping adjacent independent instructions preserves state and successful transfers for every initial state. Repeatedly choosing the smallest available instruction in this dependency graph yields the lexicographically least linear extension. A randomized check passed 1,000/1,000 cases. Trace deliberately rewards exact order, so commutation can erase relevant information there, especially at high rates. In Dense every move succeeds, even eight requests on one edge. Consequently *all* permutations with the same histogram have identical terminal outcomes for these initial conditions. The static canonicalizer still uses only unconditional commutations.

E, S and S_raw use separate public simple tabulation domains over bytes of the full outcome, canonical sequence and raw sequence. SHA-256 of R9-P1/public-table/i for i = 0…15 supplies keys. SHAKE-256 expands domain and key into independent-position lookup tables. XOR the entries and take low b bits. This family gives pairwise uniform collisions under random tables, with possible higher-order dependencies. It differs from the fully independent idealization in A. The 16 realizations are averaged within session. P and C are deterministic and reused. No encoder takes hole positions as input.

The paired bootstrap resampled sessions with replacement independently within each regime 19,999 times using seed 912999. All rates, arms and metrics share each draw within regime. The 364 statistics comprise five means and ten pair differences for each of two metrics in twelve cells plus four Sparse minus Dense E−S contrasts. Divide each centered replicate by its bootstrap SD (ddof 1), take the maximum absolute value, then the 95th percentile. The multiplier was **{b['critical']:.6f}**. Numerically constant statistics get zero width. Intervals condition on the frozen calibration choices and public tables. [Full family](results/stage_b_intervals.csv) · [Session shard index](results/stage_b_per_session.csv) · [Freeze record](results/stage_b_freeze.json)

### Bit and compute ledger

All arms use 32 payload bits, plus 2/4/8/12 tag bits, for **34/36/40/44** forward bits. Metadata and feedback are zero. The fixed slot erasures, initial state, rate, code and tables are public. No session-specific code selection. P transmits the low bits of s₀ at 2 bits, s₀ at 4, adds s₁ at 8 and s₂ at 12. Here sⱼ is the GF sum of symbol times coefficient to power j. All 3,145,728 DEV completions have unique syndromes within their frames at both high rates, checked via the shared low byte.

E and the active C encoders need one eight-step sender execution, S a dependency sort, P and raw syntax no execution. The vectorized simulator reuses the clean candidate's computation for the sender and shares one receiver pass across tags. Calibration and DEV respectively execute 786,432 and 3,145,728 candidate programs, plus separate validation. CPU wall seconds here were {load('time_cal')['seconds']:.2f} for calibration, {load('time_dev')['seconds']:.2f} for DEV, {load('time_stats')['seconds']:.2f} for inference and {c['seconds']:.2f} for BFCL. These timings cover batched research code, with no claim about deployment latency.""")
prose("""## C · BFCL external diagnostic

Only the isolated DEV manifest and JSONL were opened as benchmark inputs. The file matched the manifest SHA-256 and all 120 session IDs. The 120 rows have 115 configuration hashes. All 31 GorillaFileSystem subsequences replayed without invalid operations. Concatenating filesystem calls in turn order and requiring length ≥3 left 27 sessions from 27 clusters. Sessions 4, 8, 21 and 47 had fewer than three such calls. All 145 single and 379 double erasures were tested with 623,192 successful candidate executions.

The in-memory emulator loads all root entries, starts in the first top-level directory and includes the working directory in state. It treats sort as a read, echo as overwrite, successful mutations as a common acknowledgement, and directory listings as sorted. Its 19 operations have local tests. The isolated records contain calls and initial states, without reference tool outputs. Exact compatibility with the upstream implementation is unverified.

Canonical calls bind positional and keyword arguments in signature order and insert defaults. At each hole, the receiver tries surviving calls, listing/navigation/search/size commands, local file reads and line or word variants, file and directory edits, pairwise diffs, moves and copies to directories or visible fresh names. The second gap uses the simulated prefix. Invalid paths and operations are discarded. No erased text or target is added to the vocabulary. Novel strings, especially echo contents, can be absent. Empty tag matches score zero. All masks remain in the denominator.

One canonical call occupies a fixed 512-byte slot including a two-byte length. Forward cost is 4,096L+b bits, zero additional metadata and feedback. S and E use keyed BLAKE2b tables on canonical sequences and terminal state with final return respectively, with 16 public keys. P is the low b bits of a linear CRC-8 projection (polynomial 0x07, zero initialization) of the XOR of call slots. This is systematic parity for variable call contents, without the ring's two-symbol recovery guarantee. MAP uses a uniform working prior over valid repairs. The true program need not be supported to recover its outcome.

### Multiplicity and coverage

For N valid sequences in K outcome groups of sizes nᵢ, raw multiplicity is N/K. Effective multiplicity is exp(Σ nᵢ log(nᵢ)/N), the conditional program perplexity under that prior. Each frame is summarized before averaging masks within session, sessions within configuration and configurations equally. Coverage means a valid candidate matches the reference sequence or outcome. True multi means two or more distinct candidates match the actual outcome. Strict scores require identical returns at every step.""")
cells = c['by_erasure']
table(['Lost','N','K','N/K','Effective','Sequence %','Outcome %','True multi %','Strict N/K','Strict true multi %'],
      [[d,*[fmt(x[k]) for k in ('valid','outcomes','ratio','effective')],
        *[fmt(100*x[k]) for k in ('support','outcome_support','true_multi')],
        fmt(x['all_returns']),fmt(100*x['strict_true_multi'])] for d,x in cells.items()])
prose("""### Outcome recovery on real traces

Accuracies are percentages. Paired differences in pp use separate exploratory 95% percentile intervals from 19,999 paired cluster draws with seed 912003. The strict sensitivity columns use every return.""")
table(['Lost','Tag','E','S','P','E−S','E−P','Strict E','Strict S','Strict P'],
      [[d,w,*[fmt(100*x[m+w]) for m in 'ESP'],
        *[band(*x['paired_pp']['E-'+m+'_'+w]) for m in 'SP'],
        *[fmt(100*x['strict_'+m+w]) for m in 'ESP']]
       for d,x in cells.items() for w in ('2','4','8')])
prose("""**Real traces admit multiple repairs in this sandbox.** Ignoring earlier reads strongly inflates multiplicity. Even with every return retained, more than one valid sequence matches the true trace in a substantial fraction of cases. These are generated alternatives around real calls. Their frequencies do not measure how often human users choose equivalent commands. Candidate coverage, the working prior, the return convention and the small number of configurations limit generalization. C was not tested on BFCL. No BFCL result enters the gates.

[Frame counts and scores](results/stage_c_frames.csv) · [Session means](results/stage_c_per_session.csv) · [Summary](results/stage_c_bfcl_summary.json)

## Appendix · Complete calibration pool

All 27 codes were evaluated at every width on 1,024 calibration sessions per regime. Highest mean wins, with first listed winning exact ties. The runner prints the unrounded table and saves the keys, codebook, encoder digest, calibration digest and winners before generating DEV. The same selection applies to every session in a cell. No C candidate uses a universal hash of the outcome.

The numbered candidate indices below start at zero. All scalar checksums take the low b bits. Let i range from 0 to 15, n be the number of successes, a the XOR of successful instruction IDs and q the low four bits of s₀.

* C_parity_gf16 is P. The four weighted modular sums use positional weights 1…8, (1,3,5,7,11,13,17,19), powers of 5 starting at 1, and (3,1,4,1,5,9,2,6).
* C_canon_parity takes the dot product of symbol counts with i, i²+3i+1, (i+1)³, 5ⁱ or floor((13i²+7i)/2).
* C_nsuccess_mod packs n, a, q in low-to-high nibble order. C_active_parity packs a, n, q. Its shift variant substitutes a XOR n for a.
* Active ranks are 1…16, occupied first, then empty, increasing by index within each group. C_active_rank sums successful ranks. The xor variant XORs ranks and packs n above five bits. The mask variant XORs one-hot rank bits and XORs n shifted left eight.
* C_direct_delta_pack takes a dot product of terminal minus initial counts with i, (i+1)², 5ⁱ, 3ⁱ, floor((11i²+3i)/2) or (i+1)³+i, adding (2j+1)n for variant j. C_active_sum sums weights i+1, 3ⁱ, (i+1)² or floor((13i²+7i)/2) over successful moves.
* C_direct_delta_frequent indexes the 2ᵇ−1 most frequent calibration deltas starting at 1 and sends zero otherwise. Training counts every equiprobable completion of every calibration frame equally. Tied frequencies use first occurrence. This in-sample dictionary may overfit calibration.

### Calibration accuracy in percent""")
pool = rows('stage_b_calibration_pool')
for r in REGIMES:
    prose('#### '+r)
    table(['Candidate','2','4','8','12','Selected bits'],
          [[x['candidate'],*[fmt(100*float(x['b'+w])) for w in ('2','4','8','12')],x['wins'] or '—']
           for x in pool if x['regime']==r])
prose("""## Reproduction and verification

Run `./run_all.sh` here with the specified frozen Python 3.10 CPU runtime. The driver fixes CUDA visibility to empty and CPU thread settings to eight, with local caches. Each entry imports the Python audit guard before numerical or data imports. [Guard log](results/holdout_guard_log.json) records zero denials. It covers audited Python events in these processes.

[Verification](results/verification.json) independently rebuilt all 364 intervals and seven decisions from 49,152 saved session-rate rows, checked bit counts, finite scores, source reproduction, calibration winners, canonical forms and MDS uniqueness, replayed nine full frames with a separate scalar decoder, and reaggregated all BFCL masks. Engineering checks passed. The experiment failed its joint criterion.""")
Path('REPORT.md').write_text('\n'.join(lines))
