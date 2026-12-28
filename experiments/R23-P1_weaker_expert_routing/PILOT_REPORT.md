# R23-EXP-P1-PILOT · Blind-4

**KILL_STOP-SCIENTIFIC at S2**

Frozen order fails d0 > d1 > 0 on development
Development reversal boundary below 0.005


~~~sh
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 TMPDIR=$SEMCOM_CACHE_DIR/tmp PYTHONDONTWRITEBYTECODE=1 $SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python -B run_r23_p1_pilot.py
~~~

CPU only. Total charge including reserves is 68.5973 s. The last cumulative entry in cpu_charge.jsonl includes serialization and reserves. Thread pool details are in pilot_summary.json. Zero confirmation holdouts opened.

## S1 · Cohort

The audit uses 500-row windows aligned to file start, discards the tail and keeps constant nonzero labels. One fully missing channel excludes the window at all sites. Other NaNs use the channel mean within the window. Each site supplies 13 channels × 8 statistics.

|Subject|Windows|Activities|Role|
|---|---:|---:|---|
|101|487|12|LOSO|
|102|513|12|LOSO|
|103|337|8|LOSO|
|104|452|10|LOSO|
|105|531|12|eligible|
|106|486|11|eligible|
|107|453|11|eligible|
|108|511|12|eligible|
|109|11|1|excluded|

## S2 · Sensor ordering

The 64-unit ReLU MLP trained for 40 Adam epochs with seed 2304. Each training window appeared once under each mask. Standardization used training windows only. Utilities average recall over each subject’s represented activities and then weight subjects equally. The ordering maximizes the smaller signed positive-correlation margin among ordered discovery triples. If none qualifies, only the diagnostic analysis uses the unconstrained maximizer.

All values are fractions. permutation_margins.csv contains every order and subject. per_subject_mask_utilities.csv lists masks in hand, chest, ankle order.

### universal_MLP · OFFICIAL

A, B, C = hand, ankle, chest. Eligible discovery order exists = True. Development scoring = OFFICIAL.

|Split|d0|d1|d1/d0|Boundary|ΔX|ΔY|ΔX+|ΔY+|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|discovery|0.13050224|0.04466948|0.34228898|0.00411633|0.02592514|-0.00840797|0.01305022|-0.00325800|
|development|0.06657203|0.08239774|1.23772321|-0.00982235|0.00428335|0.01061363|0.00665720|0.00966409|

### independent_RF · POST_KILL_DIAGNOSTIC_ONLY

A, B, C = chest, ankle, hand. Eligible discovery order exists = False. Development scoring = POST_KILL_DIAGNOSTIC_ONLY.

|Split|d0|d1|d1/d0|Boundary|ΔX|ΔY|ΔX+|ΔY+|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|discovery|0.00094189|-0.09233595|-98.03227690|0.01856138|0.01408587|-0.02322527|0.00009419|-0.01762860|
|development|0.02125790|0.04306057|2.02562671|-0.00648632|-0.00114461|0.00757646|0.00212579|0.00626830|

One independent 48-tree forest per mask provides a diagnostic comparison. At the primary frozen order on development, forest d0 = -0.02646002, d1 = 0.07131513, boundary = -0.01690903. Two model families cannot establish an intrinsic sensor limit.

## S3 · POST_KILL_DIAGNOSTIC_ONLY

Maximum invariant error 1.14e-13. Maximum analytical versus enumerated error 1.77e-16. Predicted direction on 1/4 eligible subjects. Count histograms and H,L joints are compared within each matched pair.
Failed checks include no strict subject majority, X signed margin below 0.005, Y signed margin below 0.005, Y+ signed margin below 0.005.

|Subject|ΔX|ΔY|ΔX+|ΔY+|Crossover|
|---|---:|---:|---:|---:|---|
|105|-0.06477546|0.04499551|-0.02361135|0.02852986|False|
|106|0.01270221|0.00935741|0.01144791|0.00985913|False|
|107|0.05147961|-0.01343356|0.02713717|-0.00369659|True|
|108|0.01772702|0.00153517|0.01165508|0.00396395|False|
|109|-0.04545455|-0.04545455|-0.04545455|-0.04545455|False|

## S4 · POST_KILL_DIAGNOSTIC_ONLY

The controller sees only the last W completed H,L,C reception masks. It compares discovery utilities and uses the discovery mixture optimum during warm-up. The exact expectation uses a two-dimensional random walk over counts of 100 minus 010 and 101 minus 011. An adjoint walk integrates mixed histories at all seven switches. It averages both initial regimes and includes the first W static epochs. All policies use the same 100 independent traces, seeds 23000–23099, eight alternating 512-epoch blocks per trace. Intervals use the Student t quantile with 99 degrees of freedom. Paired differences use the same trace seeds. These intervals quantify channel variability only.

Static upper bounds optimize exact development utility over the equal mixture. Aware bounds optimize separately per regime with privileged regime knowledge. The feasible static comparison includes both A/B routes and all nine CC-fixed A/B half codes, including whole A/B repetition. Sending C on H or L requires additional sharing. The nine whole assignments with C fixed and unrestricted 27 and 216 sets are also reported. Regime-aware redundancy is an oracle bound. It includes the A/B oracle.

Assignments list H, L, C in order. A whole packet is two same-source halves. Each coded symbol represents a distinct evaluation of a degree-one polynomial over GF(256) for each byte pair. Any two recover that source. AB-AB-CC recovers A and B together only when both H and L arrive.

### Deadline and bytes

Assume the current epoch is the deadline. Link losses erase the whole frame. Permuting symbols inside a frame cannot change recovery, and mixing across epochs misses the deadline. The enumeration covers all within-epoch allocations in the specified code family. Each frame has 104 float32 values or two 208-byte symbols and an assumed 8-byte header (4-byte epoch, 1-byte link, 1-byte pair code, two 1-byte symbol IDs). Three frames cost 1,272 bytes sent and 763.2 bytes received in expectation per epoch. A separate central encoder collecting one framed packet per distinct source adds 424 bytes per source, hence 2,544 total for three sources, before extra delay. These are modeled costs. The designated half-code subset assumes A and B can each put a symbol on H and L.

|W|Policy|Exact|Trace mean|95% CI|Paired causal advantage [95% CI]|
|---:|---|---:|---:|---:|---|
|64|AB/best_static|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00314519 [-0.00322019, -0.00307018]|
|64|AB/aware|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00314519 [-0.00322019, -0.00307018]|
|64|duplication9/best_static|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00314519 [-0.00322019, -0.00307018]|
|64|duplication9/aware|0.67246293|0.67230259|0.67148317, 0.67312201|-0.00630201 [-0.00640661, -0.00619742]|
|64|whole27/best_static|0.67701355|0.67684115|0.67601733, 0.67766497|-0.01084057 [-0.01094933, -0.01073181]|
|64|whole27/aware|0.67771839|0.67752336|0.67670621, 0.67834051|-0.01152279 [-0.01165658, -0.01138899]|
|64|half9/best_static|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00314519 [-0.00322019, -0.00307018]|
|64|half9/aware|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00314519 [-0.00322019, -0.00307018]|
|64|half216/best_static|0.67701355|0.67684115|0.67601733, 0.67766497|-0.01084057 [-0.01094933, -0.01073181]|
|64|half216/aware|0.67771839|0.67752336|0.67670621, 0.67834051|-0.01152279 [-0.01165658, -0.01138899]|
|64|marginal|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00314519 [-0.00322019, -0.00307018]|
|64|weaker|0.66109752|0.66090308|0.66009727, 0.66170889|0.00509749 [0.00494106, 0.00525393]|
|64|oracle|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00314519 [-0.00322019, -0.00307018]|
|64|discovery_static|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00314519 [-0.00322019, -0.00307018]|
|64|causal|0.66611729|0.66600058|0.66518375, 0.66681741|0.00000000 [0.00000000, 0.00000000]|
|16|AB/best_static|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00326188 [-0.00334120, -0.00318255]|
|16|AB/aware|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00326188 [-0.00334120, -0.00318255]|
|16|duplication9/best_static|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00326188 [-0.00334120, -0.00318255]|
|16|duplication9/aware|0.67246293|0.67230259|0.67148317, 0.67312201|-0.00641870 [-0.00651499, -0.00632242]|
|16|whole27/best_static|0.67701355|0.67684115|0.67601733, 0.67766497|-0.01095726 [-0.01105907, -0.01085545]|
|16|whole27/aware|0.67771839|0.67752336|0.67670621, 0.67834051|-0.01163948 [-0.01175123, -0.01152772]|
|16|half9/best_static|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00326188 [-0.00334120, -0.00318255]|
|16|half9/aware|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00326188 [-0.00334120, -0.00318255]|
|16|half216/best_static|0.67701355|0.67684115|0.67601733, 0.67766497|-0.01095726 [-0.01105907, -0.01085545]|
|16|half216/aware|0.67771839|0.67752336|0.67670621, 0.67834051|-0.01163948 [-0.01175123, -0.01152772]|
|16|marginal|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00326188 [-0.00334120, -0.00318255]|
|16|weaker|0.66109752|0.66090308|0.66009727, 0.66170889|0.00498080 [0.00484565, 0.00511596]|
|16|oracle|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00326188 [-0.00334120, -0.00318255]|
|16|discovery_static|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00326188 [-0.00334120, -0.00318255]|
|16|causal|0.66604671|0.66588389|0.66506608, 0.66670169|0.00000000 [0.00000000, 0.00000000]|
|128|AB/best_static|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00309068 [-0.00316729, -0.00301407]|
|128|AB/aware|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00309068 [-0.00316729, -0.00301407]|
|128|duplication9/best_static|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00309068 [-0.00316729, -0.00301407]|
|128|duplication9/aware|0.67246293|0.67230259|0.67148317, 0.67312201|-0.00624751 [-0.00636488, -0.00613014]|
|128|whole27/best_static|0.67701355|0.67684115|0.67601733, 0.67766497|-0.01078607 [-0.01090641, -0.01066572]|
|128|whole27/aware|0.67771839|0.67752336|0.67670621, 0.67834051|-0.01146828 [-0.01161568, -0.01132088]|
|128|half9/best_static|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00309068 [-0.00316729, -0.00301407]|
|128|half9/aware|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00309068 [-0.00316729, -0.00301407]|
|128|half216/best_static|0.67701355|0.67684115|0.67601733, 0.67766497|-0.01078607 [-0.01090641, -0.01066572]|
|128|half216/aware|0.67771839|0.67752336|0.67670621, 0.67834051|-0.01146828 [-0.01161568, -0.01132088]|
|128|marginal|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00309068 [-0.00316729, -0.00301407]|
|128|weaker|0.66109752|0.66090308|0.66009727, 0.66170889|0.00515200 [0.00497874, 0.00532526]|
|128|oracle|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00309068 [-0.00316729, -0.00301407]|
|128|discovery_static|0.66925816|0.66914576|0.66832438, 0.66996715|-0.00309068 [-0.00316729, -0.00301407]|
|128|causal|0.66616165|0.66605508|0.66524085, 0.66686931|0.00000000 [0.00000000, 0.00000000]|

**AB** has static optimum whole/A-B-C and regime optima whole/A-B-C and whole/A-B-C.

**duplication9** has static optimum whole/A-B-C and regime optima whole/A-B-C and whole/A-C-C.

**whole27** has static optimum whole/A-C-B and regime optima whole/C-A-B and whole/A-C-B.

**half9** has static optimum half/AA-BB-CC and regime optima half/AA-BB-CC and half/AA-BB-CC.

**half216** has static optimum half/AA-CC-BB and regime optima half/CC-AA-BB and half/AA-CC-BB.

W=64 (POST_KILL_DIAGNOSTIC_ONLY) gives exact oracle gain 0.00000000, causal gain -0.00314087, retention undefined and feasible advantage -0.00314087.

W=16 (POST_KILL_DIAGNOSTIC_ONLY) gives exact oracle gain 0.00000000, causal gain -0.00321145, retention undefined and feasible advantage -0.00321145.

W=128 (POST_KILL_DIAGNOSTIC_ONLY) gives exact oracle gain 0.00000000, causal gain -0.00309652, retention undefined and feasible advantage -0.00309652.

All individual controller scores, including assignment-level intervals and paired differences, are in pilot_summary.json and causal_traces_summary.csv.

## S5 · POST_KILL_DIAGNOSTIC_ONLY

W=64 remains primary. Each omission reoptimizes the feasible static comparator while holding the discovery policy fixed.

|Omitted|Exact advantage|Paired mean|95% CI|
|---|---:|---:|---|
|105|-0.00565461|-0.00577481|-0.00597459, -0.00557504|
|106|-0.00306636|-0.00306404|-0.00313295, -0.00299513|
|107|-0.00424801|-0.00421220|-0.00431635, -0.00410805|
|108|-0.00365609|-0.00364859|-0.00372910, -0.00356808|
