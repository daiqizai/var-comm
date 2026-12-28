# When does an exact record cost a decision?

**A sharp alphabet threshold and worst-case loss for one-shot communication with a mandatory payload**

Working paper · 27 December 2026 · experiments 84–97

## Abstract

A single word must recover a mandatory message X exactly. It should reproduce a sender's decision D and may also declare a feature Z without error. How much is lost if a row that ever delivers a record can use at most K distinct decisions when it erases the record? With a lower bound on record probability, the restriction costs nothing for any distribution if the feature alphabet has size at most 2K+2 or if the output budget has at most K words beyond the mandatory minimum. Both thresholds are sharp simultaneously. We exhibit a full-support family and derive its exact initial tradeoff for both classes, even with randomization across codebooks. With K=1, two rows, five feature values and four words, a quarter of inputs can deliver a record at perfect agreement. The best restricted agreement is 23/24. We also determine the largest possible agreement loss at the first separating alphabet. For two equiprobable rows, four words and five record values, it is 1/18 with three actions and 1/[2(1+√6)²] with two actions. These are maxima over source laws, decisions and feasible minimum quotas. We give an exact computation for general finite sources and a separate formula for a prescribed declaration set.

In a wearable trace replay, fitted eight-byte codes at matched record volume avoid 1.391 and 1.237 additional decision mismatches per 1,000 queries on two sources. Auxiliary measurement estimation improves on the subset receiving unique records. Most early records become redundant after retries. The final incremental coverage is about one record per 2,000 queries. A reverse transfer failure and a strong imputation control limit the empirical claim.

## 1. Why distinguish a record from a decision?

Consider a receiver with an existing application contract. A response must still provide its original fields. A controller needs the decision that a shared model would produce at the sender. A later reader could use an exact intermediate feature for a different question. Sending just the action makes the second service unavailable. Sending a record when possible leaves a design question on the remaining inputs. Must they all fall back to the same action?

Joint objectives for reconstruction, perception and classification have been analyzed in [IEEE JSAC, 2025](https://ieeexplore.ieee.org/abstract/document/10960410). A [separate JSAC analysis of composite sources](https://ieeexplore.ieee.org/abstract/document/10960320/) studies the performance loss of classifying before compressing under subsource-dependent fidelity criteria. [Universal representations for lossy compression](https://ieeexplore.ieee.org/document/11080131/) address the reuse of a fixed encoder across different perception and distortion constraints. [Zero-error coding for computing with designed side information](https://www.mdpi.com/1099-4300/26/4/338) studies functional recovery under asymmetric information. We focus on the number of different actions allowed after an explicit erasure, with a hard word count and pointwise recovery of legacy data. The comparison class and feasibility conditions below are essential. These connections do not establish a priority claim.

**Closest comparisons and scope.** [Yang et al.](https://doi.org/10.1109/TCOMM.2024.3507636) give nonasymptotic and second-order results for reconstructing both a visible and a correlated hidden source under separate distortion criteria. Here the action is deterministic at the encoder. The separate chest measurement serves only as a later test of feature reuse. [Kong et al.](https://doi.org/10.1109/TIT.2026.3708323) study partial recovery under variable numbers of packet errors over multiple paths. In the present model an erasure is a truthful decoder output concerning Z inside an intact word. Recent preprints study [designed semantic sources](https://arxiv.org/abs/2606.11280) and [one-shot bounds including erasure decoding](https://arxiv.org/abs/2608.15169). The distinction we investigate is a codebook constraint. An inputwise legality test can ban an incorrect declaration. If it permits either fallback decision separately for each of two inputs, it also permits a different decision on each. A cap of one can forbid the latter assignment once a third input has a declaration. More general optimization frameworks may still represent this coupled constraint. The contribution claimed here is the explicit threshold and extremal loss for these code classes.

## 2. Model

Fix a context known at both ends. Write m for the number of possible mandatory messages, q for the number of record values and N for the number of available words. A deterministic sender maps (x,z) to a word. Its decoder returns x, a decision and either z or an erasure. Recovery of x and truthfulness of every declaration are required on the entire alphabet, including zero-mass inputs. An error in the decision is allowed. The reference D=d(x,z) is deterministic. Its agreement with ground truth is a separate question.

Let U be the probability of a declaration, L the probability of disagreement with D, and A=1−L. We minimize L subject to U≥u. A row is the set of inputs with the same x. Rows use disjoint words. Each declared pair requires a singleton word and can reproduce its decision. On a row with any declaration, a **K-restricted code** has at most K distinct erasure decisions, K≥1. On a row without a declaration the number is unrestricted. Call K=1 a row switch. A joint code has no such cap. A compressor with multiple decision-bearing erasure cells is already joint in this comparison.

The parties may choose a complete codebook using shared randomness independent of the input. Each realized codebook must fit the word budget and its own row restrictions. A fixed decoder with randomized selection among its valid outputs can be resolved into deterministic encoders. The formulation grants no uncharged input-dependent signal of the chosen branch.

## 3. The sharp threshold under a minimum delivery constraint

**Theorem 1.** If q≤2K+2 or N−m≤K, the optimal agreement curves coincide for every distribution and every feasible u. Conversely, for every K≥1 and q≥2K+3 there is a full-support distribution with m=K+1, N=2m and a strict gap. Define g=1/[2(q−1)]. On this family, throughout 0≤u≤qg/m, the exact minimum losses are

    L_joint(u) = max(0, u − 1/(2m))
    L_K(u)     = max(0, u − 2g/m) / (q−2).

At u=1/(2m) the gap is (q−3)/[2m(q−1)(q−2)]. The thresholds concern the existence of a separating distribution. Particular sources beyond the thresholds can still have zero gap.

**Necessity.** A violating row needs one declaration and at least K+1 erasure words. Other rows need at least one word each. Hence it requires N−m≥K+1. If q≤2K+2, at most 2K+1 inputs remain after one declaration. With at least K+1 erasure cells, some such cell is a singleton. Change that word into a truthful declaration with the correct decision. This can only increase U and A. Repeat until no violation remains. The operation works for each realized codebook. This proof uses the freedom to deliver extra records. It need not preserve the identity or exact probability of declarations.

**Witness.** Choose X uniformly. The K ordinary rows have uniform Z and decision 0. In the remaining row, value 0 has conditional mass 1/2 and each other value has mass g. For each i from 1 through K, the pair of values 2i−1 and 2i has decision i. All other values have decision 0. After setting aside the heavy value, each of the K+1 actions still has at least two light values.

**Converse.** Normalize all joint probabilities in units of g/m and write V=mU/g and E=mL/g. On the special row let s count declarations and r count distinct correctable actions on erasures. We can relabel any irrelevant erasure output and merge duplicates without harm. Put t=K+1−r. If ordinary rows use c words beyond their K compulsory words, the budget gives

    s + c ≤ 1 + t.

In these units the ordinary rows deliver at most 2c. Indeed, a uniform row with e extra words delivers at most e/q in conditional probability unless all values are declared. In that last case e≥q−1. In either case delivery is at most e/(q−1).

If the heavy value is erased, V≤s+2c≤2+2t−s. The t unrepresented actions lose at least 2t−s mass units, so V≤2+E. If the heavy value is declared, V≤(q−1)+(s−1)+2c≤q+2t−s. The unrepresented actions now lose at least 2t+1−s light units. Hence V≤q−1+E. In a restricted code the latter case also gives t≥1, whence E≥2t+1−s≥t≥1. This strengthens the bound to V≤2+(q−2)E for that class. Averaging preserves both linear inequalities.

**Attainment.** Spend one word on each ordinary row and K+2 words on the special row. The following three allocations suffice.

| Allocation on the special row | V | E | Allowed class |
|---|---:|---:|---|
| Declare one entire light pair. Give every remaining action an erasure word | 2 | 0 | Both |
| Declare only the heavy value. Give all K+1 actions an erasure word | q−1 | 0 | Joint |
| Declare the heavy value and one member of a light pair. Keep all actions except that pair's action on erasures | q | 1 | Both |

Mix the first and third points for the restricted class and the second and third for the joint class. A minimum below a zero-loss endpoint is satisfied by that endpoint. This attains the bounds and proves the theorem. ∎

**The smallest row-switch example.** With K=1 use integer masses (8,8,8,8,8) on the constant row and (20,5,5,5,5) on the other, divided by 80. The second row has actions (0,1,1,0,0), equivalent by permutation to (0,0,0,1,1). Use one word for the first row and three for the second. The joint code declares the heavy value and distinguishes the two remaining pairs. The restricted optimum at u=1/4 randomizes with probability 2/3 on the third allocation. It misses one input of mass 1/16 on that allocation, hence L=1/24. At a lower bound of 1/8 the advantage disappears. Both can reach 5/16 delivery at L=1/16.

## 3A. How large can the gap be at the threshold?

The previous result gives the first possible alphabet. We now optimize the loss over source laws at that alphabet. Allowing several decisions even when a feature is erased amounts to keeping a small tag that distinguishes the possible actions at the receiver. A receiver that sees only a single null symbol and the mandatory fields on every erasure implements K=1 on its declaring rows. The restriction need not apply if the receiver can inspect other metadata.

**Theorem 1A (sharp worst-case loss).** Fix q=2K+3, put n=q−1 and suppose N≥m. Order the row probabilities from largest to smallest. Let h=min(m, floor((N−m)/(K+1))) and let ρ be the total probability of the first h rows. Write Δ(u)=L_K(u)−L_joint(u) for the difference of the two minimum losses at a common feasible lower quota u, with input-independent shared randomization.

1. For any decision alphabet,

       0 ≤ Δ(u) ≤ ρ / (1+√n)².

   For uniform X and N=m+h(K+1) the bound is attained for every integer h from 1 to m when at least K+2 actions are available. For N=m+K+1 it is attained for any fixed marginal law of X. Attainment means there exist a conditional source law, a decision rule and a quota attaining the bound.
2. For at most K+1 actions, the upper bound improves to

       Δ(u) ≤ ρ / (1+√(n+2))².

   With exactly K+1 actions and N=m+K+1 it is attained for any fixed marginal law of X. With at most K actions the gap is identically zero.
3. If both codebooks must be deterministic, a bound valid without shared randomness is ρ/q. It is sharp for uniform X, N=m+K+1 and at least K+2 possible actions. This statement concerns deterministic optima under the same minimum quota.

The maxima above need not occur at the same quota or with the same action set. No extremal statement is made here for larger q.

### 3A.1 Upper bounds by editing a codebook

Start with any deterministic joint code. Relabel its declarations with their correct decisions and merge erasure words returning the same action in a row. Replace a singleton erasure by a declaration whenever needed. A remaining violation must consist of **exactly one declaration and K+1 erasure pairs**. Any other violating pattern would have a singleton or require more than q inputs. It consumes at least K+1 words beyond the compulsory row word. Hence the total mass of violating rows is at most ρ.

On a positive-mass violating row use conditional probabilities. Let p be the declaration mass, e the least mass among paired inputs, and w the mass of its partner. View the original decoded actions as targets during the edit. Charging every changed action as a new error upper bounds the increase over the original true error, even when that original decision was wrong.

- One replacement erases all inputs but keeps each old action using the same K+2 words. There is no cap on a nondeclaring row. Its delivery is zero and it loses no additional actions.
- A second replacement declares the old singleton and the partner of mass w. Keep the other K pairs as erasure words and send the lightest input to one of those words. Delivery is p+w and additional loss is at most e.

Use the second replacement with probability p/(p+w), taking the first if p=0. This preserves expected delivery and increases conditional loss by at most

    p e / (p+w) ≤ p e / (p+e) ≤ p(1−p) / (1+(n−1)p) ≤ 1/(1+√n)².

The middle inequality uses ne≤1−p. The last follows by clearing denominators and squaring 1−(1+√n)p. A zero denominator with p=0 costs zero. Each choice uses the original row's word budget. Sampling all edits before the input produces a distribution of legal full codebooks. Averaging over the original shared draw and the row probabilities proves part 1.

**Fewer actions.** A violating row must use all K+1 distinct erasure actions. With only K+1 possible actions the old singleton shares an action with one pair. Choose a different pair, of mass b. Declare this pair in place of the old singleton. Assign the old singleton to the pair sharing its action. The resulting code uses two declarations and K erasure actions, keeps every old decision and has delivery b≥2e.

If b≥p this suffices. Otherwise use this replacement as the lower endpoint and the p+w replacement as the upper one. Writing d=p−b, the increase in conditional loss is at most de/(d+e). Since d+(n+2)e≤1, the previous calculation with n+2 in place of n yields part 2.

**No shared randomness.** If the original singleton is at least as heavy as the smallest paired input, always take the p+w replacement and pay at most e. If the original singleton is strictly lightest, declare a whole pair instead, and send the singleton to one of the remaining erasure words. This preserves or exceeds the original delivery and risks only the singleton's mass. In either case the cost is at most the smallest of q masses, hence at most 1/q. This proves the bound in part 3.

### 3A.2 Attainment with K+2 actions

Set a=√n and use light-symbol units of conditional mass 1/(n+a). On each of the first h rows one value of weight a has an action of its own. The other n values form K+1 pairs of unit weight per input, with one distinct action per pair. Each remaining row is uniform and has a constant action. The joint code uses K+2 words on each special row and one on each ordinary row. Declaring the heavy value and distinguishing all pairs gives zero loss at u=ρ/(1+a).

For the converse first take X uniform and N=m+h(K+1). On a special row write V and E for conditional delivery and error in light units. Let s be the number declared, r the number of distinct erasure actions, t=K+2−r and δ=s−t. This δ counts words beyond the allocation of K+2 after merging duplicates. Every restricted row satisfies

    V − (1+a)E ≤ (2+a)δ.                                        (4)

If the heavy value is erased, V=s and E≥2t−s since every action has weight at least two. The left side minus the right side is at most −at. If the heavy value is declared, t≥2, V=a+s−1 and E≥2t−s−1. The difference is at most a(2−t). For an ordinary row with c extra words, the uniform-row inequality gives V≤(n+a)c/n≤(2+a)c. Total excess words are nonpositive. Summing (4) yields U≤(1+a)L. Therefore a switch matching the quota must lose at least ρ/(1+a)², as required. This linear inequality survives randomization.

For N=m+K+1 there is just one special row, chosen with maximum marginal probability. Its δ is nonpositive. Every ordinary row has no greater probability, so its positive excess term can be weighted at the special row's probability. The bound survives this change of marginal. This establishes the asserted equality for h=1.

### 3A.3 Attainment with K+1 actions

Take a=√(n+2) and use conditional mass units of 1/(n+2+a). On the maximum-probability row the heavy value has weight 2+a, and each light value has weight one. The n light values form K+1 pairs with distinct decisions. One pair shares its decision with the heavy value. Keep all other rows uniform with a constant decision. Use N=m+K+1. The joint optimum is perfect at u=ρ(2+a)/(n+2+a).

On the special row set t=K+1−r, where r counts distinct erasure actions. At most c=t+1−s words are available beyond the mandatory ordinary-row words. If t≥1, the following inequality holds in the new light units

    V − (1+a)E ≤ 2 − (2+a)c.                                     (5)

If the heavy value is erased, V=s and E≥2t−s. If it is declared, V=s+1+a and E≥2t−s+1. In both cases subtracting the right side gives at most a(1−t). Ordinary rows contribute at most (n+2+a)c/n≤(2+a)c before weighting. If t=0, the row has no declarations, c=1, and the single spare word can declare at most one value of a uniform ordinary row. This is at most (n+2+a)/(n+1)≤2 light units. Weighting ordinary gains by at most ρ gives

    U − (1+a)L ≤ 2ρ/(n+2+a).

At the stated quota the lower bound is ρ/(1+a)². The upper-bound edit attains it. We only claim this construction for one special row. With more spare words a different allocation can matter.

### 3A.4 Deterministic witness and numerical scale

For part 3 take X uniform, the special row's heavy singleton and all its paired inputs equiprobable, each of the K+2 actions distinct across groups. Ordinary rows are uniform with constant action. Set N=m+K+1 and u=1/(mq). A zero-loss nondeclaring special row needs K+2 words already. For zero loss with declarations and at most K erasure actions, at least two entire action groups must be declared. At most one group is a singleton, so this needs at least one more word than K+2. An ordinary row cannot declare anything while the special row is lossless. Thus any deterministic restricted code delivering at least one input must miss at least one of the mq equally likely inputs. The local edit meets that lower bound. ∎

| Two equiprobable rows, five record values and four words | Required delivery in witness | Agreement gap |
|---|---:|---:|
| Original two-action example, shared draws | 25% | 4.16667 points |
| Worst two-action source, shared draws | 26.32993% | 4.20204 points |
| Worst source with three available actions, shared draws | 16.66667% | 5.55556 points |
| Worst deterministic example, three available actions | 10% | 10 points |

The decision alphabet changes the best zero-loss fallback. This explains the difference between the second and third rows. In the third row the conditional weights are (2,1,1,1,1) out of six on the special row, with actions (0,1,1,2,2). The restricted scheme mixes an action-only version and a version declaring the heavy value and one light input. Its optimal agreement is 17/18. The 23/24 result of Section 3 remains exact for its own two-action source.

**Checks for Section 3A.** Independent integer and quadratic-irrational comparisons tested 92,780 general and 25,420 action-limited count patterns for K through 40. Direct group choices produced 1,326 additional summaries for K through six. For K=1 both local edits passed all 32,767 nonzero ordered tuples with five masses in {0,…,7}. Both randomized frontiers were compared on 320 random tables and 3,520 budgets. The unrestricted-action sharp witnesses were checked at 32 configurations. For the action-limited construction, eight of 33 comparisons use exact square roots, 24 use rational approximations from below, and one recovers the earlier rational witness. The proof supplies the irrational optimum. The deterministic five-value case was also enumerated without convexifying. The companion scripts are in `sharp97`.

## 4. Exact solution for an arbitrary finite distribution

**Theorem 2.** For the two service coordinates (U,A), the following dynamic program gives the entire optimum for a lower bound on delivery under shared randomization.

1. Within each row group inputs by their decision. Sort the joint masses of a group in descending order. Let P(j) be its prefix sum of length j, and M its full mass.
2. For a group of size n choose j from 0 through n declarations and b in {0,1} erasure words for that decision, requiring b=0 when j=n. The service pair is (P(j),P(j)) if b=0 and (P(j),M) if b=1.
3. Combine groups by adding pairs. Index states by total declarations s and distinct erasure actions r. Retain r≥1 unless every input is declared. For the restricted class require r≤K whenever s>0. The row cost is s+r.
4. Combine rows by total word cost. At each identical state retain the nondominated upper convex envelope of the achievable service pairs. At the end merge all costs at most N and take this envelope again. The best A for U≥u is the best ordinate to the right of u, including interpolation at u. Beyond the largest U the request is infeasible.

**Proof.** An erasure action that is available can serve all undeclared inputs with that decision. Assign all other missed inputs to any available erasure word. Distinct rows have independent alphabets after allocating their costs. For fixed j and b, exchanging a lighter declared input for a heavier undeclared input in the same decision group weakly improves both coordinates. This proves the prefix reduction. A dominated or convexly dominated pair at an identical state can be replaced by a mixture with that same state. Each deterministic continuation remains feasible for every component. Addition commutes with this mixing. Conversely all retained choices can be realized by disjoint words and every interpolated point uses a shared draw of complete deterministic codes. ∎

The computation is exact for small explicit tables. Hull sizes are data dependent. This algorithm does not enumerate a 48-bit physical alphabet. A linear price on U gives a simpler scalar version with the same states. The constrained optimum may need two codebooks.

**Independent checks.** For 300 random and tied integer tables with q from 1 to 7, a second procedure enumerated 548,522 row-level choices of declarations and partitions of remaining inputs. It selected the best action within each part, kept every integral delivery total during allocation and reconstructed the envelope by exact slopes. All 2,547 budgets matched. The two curves differed on 249 budgets. A separate implementation checked 30 families with K=1,…,6, at 210 breakpoints and midpoints, and 300 boundary cases. The K=1 construction also passed for 48 combinations of m and q with half the rows rounded down constant and the rest active. These are checks of the proofs, not statistical tests.

## 5. When the record identities are prescribed

A stronger service promise fixes the entire declaration set S in every codebook. Let S_x denote its subset in row x and set

    B = N − sum_x ( |S_x| + 1{|S_x| < q} ).

Negative B means infeasibility. In each row, group the undeclared inputs by decision and take their joint masses. Cover the largest group with the compulsory erasure word where needed. Let A0 be the sum of these maxima and the mass of S. Collect all remaining group masses from rows with no declarations into a decreasing list H. Collect those from partially declared rows into a decreasing list C. Pad each with zeros.

**Proposition 3.** The optimal row switch has agreement A0 plus the first B terms of H. Joint coding takes the first B terms of the pooled lists instead. Its advantage is

    sum_{i=1}^B max(0, C_i − H_{B+1−i}).

It is strictly positive exactly when B>0 and C_1>H_B. For a K cap, keep up to the next K−1 largest group masses from each partially declared row eligible alongside all of H before selecting the best B. A fully declared row needs no default.

**Proof.** Each declared pair needs a private word. One default per unfinished row is necessary. Further distinct erasure decisions in that row have unit cost and can each correct their entire group. Sorting is therefore optimal. Replacing the smallest selected H terms by the largest C terms gives the displayed expression. As all codebooks have the same S, shared randomization cannot improve either linear maximum. ∎

Independent enumeration over 500 problems and 7,647 budgets, including 2,641 infeasible ones, found 2,108 strict gaps and no discrepancies. For fixed S and fixed d the optimal agreement in either class changes by at most the total variation distance δ between source laws, so the gap changes by at most 2δ.

**Stability when only volume is matched.** More generally, suppose a reference law satisfies U−rL≤b for every restricted code with r>0. A particular joint code is correct on every input and delivers u0 under the reference law. Under any new law within total variation δ, a restricted mixture matching or exceeding that joint code's new delivery must have

    L_new ≥ max(0, (u0−b)/r − (1+2/r)δ).

Indeed, the joint delivery can fall by δ and the restricted delivery can rise by δ, so its reference delivery must be at least u0−2δ. Loss can fall by at most another δ. This statement keeps the action map and alphabet fixed.

For an illustration at large width, take m divisible by four, half constant uniform rows and half active rows, each row equally likely. For even q≥6 use the same heavy mass and g, but set D=1 on the upper q/2 values of active rows. Write h=q/2, r=2(q−1)/(q−2) and λ=(1+r)g. For a row switch, U−rL≤λ/2. To see this, denote conditional delivery and loss by v and l, and words beyond the first by e. On constant rows v≤e/(q−1)≤λe. On active rows v−rl≤λ(e−1). With no declarations this follows from e≥1 or l≥hg when e=0. With 1≤j<q declarations, e≥j, v≤1/2+(j−1)g and l≥max(0,h−j)g. Use r(h−1)g=1/2. For j=q use λ(q−2)≥1. Averaging proves the bound.

The joint code declares the heavy value on active rows and uses two erasure actions there. It has u0=1/4 and zero loss. To attain the restricted bound keep one word per constant row. On active rows use e=2, or split them equally between e=1 and e=3. At e=1 send only the decision. At e=2 or 3 declare the heavy value and e−1 light values below h, defaulting to action 1. Choose the split scheme with probability 4g. This meets u0 exactly. At q=65,536 and m=2^48 the reference gap is 12.49924 percentage points. Even at δ=0.05 the matched-volume lower bound is 2.49931 points. The wearable laws below have no established proximity to this construction.

## 6. An implementable eight-byte example

A one-byte request elicits two eight-byte fragments. At time t the application asks for an action at t−1 s using information through t. Let O,A,B,P,Z be 16-bit feature prefixes ending 6, 4, 2, 0 and 1 seconds before t, respectively. The receiver has O in a synchronized cache. The current fragment must recover X=(A,B,P), a seven-bit echo and the first current residual byte R0. The other fragment normally carries Z and the remaining residuals. When its ordered role is already known, a role bit can serve as a flag. A wrapper restores the legacy application fields. Cold operation preserves the ordinary form. Identifying a fragment out of order or detecting a stale cache would require an additional mechanism.

**Wire map.** Conditional on side information, the flag and 48 bits give 2m addresses, m=2^48. Flag 1 carries X literally. Flag 0 uses the first 3m/4 addresses for invertible ranks of (X,Z). Those declarations reproduce D as well. The remaining m/4 addresses form disjoint intervals for nondefault action ranks. Inside each interval an invertible rank of X is used. A sender tries the declaration first, then chooses the full reader's preferred feasible action including the default. Every used interval identifies the inverse rule without a separate message. The echo and R0 are unchanged.

For the joint rank, 16 additive bit-position costs condition on O. Bounded suffix counts support lexicographic inversion within costs, following the principle of [enumerative source coding](https://doi.org/10.1109/TIT.1973.1054929). To decide if a row supports any declaration, minimize the cost of its Z bit at every position, breaking ties toward zero, then rank that candidate. We checked the minimum against all 65,536 choices on 30 rows in each of eight folds and checked smaller alphabets exhaustively. The row switch can use arbitrary fitted alternative-action intervals where the row supports no record. On supported rows its undeclared inputs all receive a single prediction obtained by regressing the log probabilities of the full model on old fields. Other defaults are included in sensitivity analyses.

**Address allocation.** For each alternative's rank in the old classifier, learn a separate conditional distribution of each (A,B,P) bit triple given its O bit. Use development events on which that rank is needed and allowed, shrinking counts toward the fold-wide prior with 64 pseudo-observations. Round negative log probabilities to quarter bits, subtract minima and clip to [0,64]. Divide the available action range into 256 blocks. The development gain for allocating b blocks to rank j is the weighted number of events requiring j whose X rank fits. Distinct desired ranks define disjoint events. The recurrence

    F(j,b) = max over 0 ≤ a ≤ b of F(j−1,b−a) + gain(j,a)

allocates the integer budget exactly for this fitted objective. Zero-length intervals are allowed. We train the switch and joint versions separately. Packet checks exercise inverse maps and boundaries. Numerical consistency of the deployed classifiers and end-to-end radio behavior remain untested.

## 7. Data, time and denominators

[UCI MHEALTH](https://archive.ics.uci.edu/dataset/319/mhealth%2Bdataset) has ten participants and was used in prior investigations. The protocol for [UCI PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2%2Bphysical%2Bactivity%2Bmonitoring) was written before obtaining that archive and seeing the first chest-task result. We use all nine Protocol participants. We use five and three outer folds respectively, indexed by participant ID modulo fold count. Each person is tested once. There was no external registration. Later experiments and the theory were developed over multiple rounds of inspection. PAMAP2 is a new source for the originally specified measurement task. It is not a fully untouched confirmation of every later method.

| Source | People | Time steps | At least 6 s of history | Record encodable | Also has measured target |
|---|---:|---:|---:|---:|---:|
| MHEALTH | 10 | 121,560 | 121,260 | 81,197 | 81,197 |
| PAMAP2 | 9 | 143,456 | 141,212 | 101,004 | 98,247 |

These are source-window counts before link weighting. Every 200 ms, take a causal 400 ms window of ankle and arm acceleration, 20 or 40 samples per axis. The features are six means and two population standard deviations of vector norms. Development percentiles yield two high Gray-coded bits per feature and six residual bit planes. PAMAP2 uses the ±16 g channels. Forward filling is limited to ten rows per source sensor within timestamp segments. The remaining 785 invalid rows interrupt the history. The chest target is never filled. Of the 143,456 ticks, 3,624 lack a valid chest window. Participant 109 contributes only 422 ticks and is retained.

The old decision reader sees the 72 bits in O,A,B,P,R0 plus 12 byte-level Hamming distances. The full reader adds Z and eight distances. Both use standardized logistic regression with C=0.01 fitted on labeled development examples. The top full prediction defines D. The encoders and selection rules never inspect chest measurements. An unannotated activity still contributes to the communication denominator but earns no true-label score.

**Link integration.** We replay ten [shared TSCH trials](https://doi.org/10.5281/zenodo.24248281) independently of each source. The 97-query calendar has 64 six-second and 32 twelve-second gaps. There are 2,615 overlapping evaluation starts. We weight starts within a trial and then trials equally. Link calibration and evaluation are time-separated on the same links. Per-trial opportunity weights are cumulative sums of six differences at segment ages of 30j steps, j=1,…,6. We assume reliable requests, ordered slots, integrity or erasure and invariant delivery outcomes under payload changes. All retries remain charged. Attempt indices are virtual deadlines, with no measured latency or energy saving.

Only a valid-cache event in which the current fragment alone has arrived can produce incremental service. All rates of events use 1,000 total source ticks, including history too short for the code and ticks with no activity annotation. Records are counted only while the companion fragment is missing. The principal schedule fixes placement and cache behavior calibrated for the first decision and up to four attempts for cache admission. Earlier experiments separately calibrated placement for a fourth-attempt decision. Those results are kept in the tables and cannot be combined into a trajectory with the first-attempt policy.

Uncertainty intervals are pointwise 2.5th and 97.5th percentiles of 10,000 paired resamples of test participants with their full weighted losses. Fits stay fixed. The global matched mixture is reoptimized in its primary resampling analysis. Overlap of training folds, small participant counts and repeated model exploration limit inference. There is no multiplicity correction.

## 8. Results on the fixed schedule

### 8.1 Same records and same volume

| Per 1,000 total queries at attempt one | MHEALTH | PAMAP2 |
|---|---:|---:|
| Eligible current-only events | 68.549 | 67.645 |
| Extra exact records | 45.901 | 48.384 |
| Mismatches, original joint allocation | 1.204 | 0.587 |
| Mismatches, optimized joint | 0.893 | 0.345 |
| Mismatches, identically declaring switch | 2.284 | 1.582 |
| Avoided mismatches versus that switch | 1.391 [1.225, 1.538] | 1.237 [1.050, 1.422] |
| More true actions correct versus that switch | 0.077 [0.040, 0.124] | 0.119 [0.067, 0.178] |
| More true actions correct versus dedicated binary choice | 0.012 [−0.011, 0.037] | 0.013 [−0.024, 0.042] |
| Optimized action-only mismatches, zero extra records | 0.287 | 0.103 |

The dedicated bit chooses between the old reader's two leading actions. The optimized action-only code can use multiple action intervals and wins on agreement if the record service is removed. A post-hoc lookup table indexed by the exact old context would incur an empirical forced mismatch of just 0 and 0.000479 per 1,000 for the fitted declaration sets, because most keys do not recur. The fitted difference is evidence about generalization and code design, with no empirical converse against all row switches.

We also gave the switch 42 pure options per source, varying the record-address share in eighths, the erasure reader and prior allocation variants. It could mix using test aggregates to minimize mismatches while meeting or exceeding the joint record count. The global optimum used the 6/8 share and the ridge default. The advantage was 1.391 [1.224, 1.538] and 1.237 [1.049, 1.422]. Allowing a different mixture per fold subject only to an aggregate quota gave 1.377 and 1.237. Requiring the final count and pooled auxiliary loss reduction as additional constraints preserved these point estimates. That last diagnostic trains common readers on all available development records for comparability across selections. The comparison is optimal within this menu. Its aggregate, test-dependent mixture is a stress test.

### 8.2 Coverage at two deadlines

| Extra exact records per 1,000 | MHEALTH | PAMAP2 |
|---|---:|---:|
| Attempt 1 | 45.901 | 48.384 |
| Attempt 2 | 9.560 | 10.077 |
| Attempt 3 | 2.027 | 2.137 |
| Attempt 4 | 0.4955 | 0.5223 |
| Present at both 1 and 4 and still incremental | 0.4467 | 0.4709 |
| First appear after attempt 1 and remain incremental | 0.0488 | 0.0514 |
| Attempt 4 with valid chest target | 0.4955 | 0.5080 |

About 99.0% of the initial extra records subsequently receive their ordinary copy. Some eligible events first arise later. Recalibrating for attempt four yields 0.5378 and 0.5669 records, a different policy. The early decision margin likewise shrinks to 0.0150 and 0.0134 at the fourth attempt. The decision benefit and record delivery mostly concern different inputs. Both codes already reproduce D on identical declarations.

### 8.3 Does the record answer a different question?

The held-out sensor measures S, the population standard deviation of chest acceleration magnitude over the 400 ms window ending at t−1. We predict log(1+S), clipped below at zero. Both readers receive all old inputs, the observed D and the fact of successful declaration. The treatment also sees the actual Z and its distances. We fit only on eligible, observed development records, with the original development predictions of D. The main reader is standardized ridge regression with penalty 100. A sensitivity reader uses 64 extremely randomized trees of depth at most 18, minimum leaf 20 and seed 8401.

| Fourth attempt, observed incremental records | MHEALTH | PAMAP2 |
|---|---:|---:|
| Relative reduction in log-target MSE, ridge | 12.00% [9.68, 14.13] | 8.69% [7.08, 10.55] |
| Relative reduction, trees | 16.47% [13.75, 18.66] | 15.04% [10.49, 19.30] |
| People improving with ridge | 10/10 | 9/9 |
| Total squared error saved per 1,000 queries, ridge | 0.003738 | 0.003009 |

The relative statistic is one minus the ratio of summed weighted squared errors on the same records. Other events are assigned zero incremental gain. There is no estimated percentage reduction for all queries. Chest measurements serve as independent sensor observations. They do not establish a clinical outcome.

**A temporal check.** In the separately calibrated four-attempt experiment, keep only records with all seven target windows observed. The same 81,197 and 89,962 underlying source records enter every comparison before link weighting. The relative ridge reductions are

| Target time relative to query (s) | −2 | −1.6 | −1.2 | −1 | −0.8 | −0.4 | 0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MHEALTH (%) | 5.78 | 6.92 | 8.82 | 12.00 | 10.51 | 8.24 | 6.28 |
| PAMAP2 (%) | 3.01 | 4.69 | 6.74 | 9.19 | 7.56 | 6.00 | 3.57 |

At the retained time, the absolute MSE reduction exceeds the mean of the two endpoints by 0.003943 [0.002935, 0.004941] and 0.004042 [0.003084, 0.005227]. Granting both readers the activity label or an explicit unknown category still gives 11.08% and 11.07% at t−1. The change from 8.69% to 9.19% on PAMAP2 comes from the stricter common cohort. Overlapping windows make adjacent estimates dependent.

### 8.4 Transfer failure and a stronger baseline

For transfer of the auxiliary reader, map D to eight common activity groups. Fit all transformations and chest predictions on the other source's out-of-fold records. The communication and action systems continue to use within-source training. In a later sensitivity test, both arms also receive a prediction of the 24 added features from the old inputs and D. We cross-fit that proxy by participant in three development groups using ridge with penalty 100. For held-out data we fit it on all development people. With this proxy shared, only the second arm sees actual Z and distances in addition. Neither frozen transfer experiment uses target-source chest measurements for training.

| Training → testing | Original ridge | Original trees | Both have proxy, ridge | Both have proxy, trees |
|---|---:|---:|---:|---:|
| MHEALTH → MHEALTH | 12.00% | 16.47% | 12.26% [9.93, 14.47] | 16.53% [13.59, 18.62] |
| PAMAP2 → PAMAP2 | 8.69% | 15.04% | 8.79% [6.92, 10.86] | 12.80% [10.35, 15.49] |
| MHEALTH → PAMAP2 | 8.50% | 11.38% | 8.37% [7.09, 9.92] | 8.31% [5.77, 11.16] |
| PAMAP2 → MHEALTH | 8.53% | −15.02% | 7.82% [6.04, 9.43] | −9.31% [−15.66, −2.30] |

The original reverse tree transfer increases MSE from 0.07279 to 0.08372. The relative reduction is −15.02% [−28.85, −2.28]. In the difference of mean squared errors, squared mean residual improves by 0.00143 and centered residual variance worsens by 0.01236. This is a descriptive decomposition. Removing a constant offset does not cure the failure.

**Exploratory calibration.** After seeing this failure we allowed target-development chest measurements to fit an intercept, an affine transformation or a convex blend of two calibrated readers. In the reverse direction the relative changes are −17.28%, −4.17% and +16.68% versus their respective single-reader controls. The blend has a second predictor. Giving the comparator a second forest trained on old inputs plus the predicted feature vector changes the comparison markedly. In the forward direction the actual-record blend has a reduction of −4.28% [−9.25, 1.53] against this comparator. In reverse it gives +1.07% [−0.40, 2.57]. Neither interval rules out zero. Alternative seeds, shuffled features and an old-only ridge second reader are included in the released tables. Calibration does not establish a portable remedy. These comparisons replace actual features with predicted ones in the second reader. The preceding sensitivity test supplies the same proxy to both arms before adding actual features.

## 9. Scope and reproducibility

The model predicts exactly when a cap on erasure actions can matter for a minimum volume. Its sharp threshold does not require a learned classifier or a radio channel. The wearable replay tests a specific implementation in a regime with sporadic partial reception. It supports early agreement at matched delivery and conditional reuse for a separate measurement. The small persistent coverage, sparse key collisions, model-dependent transfer and inconclusive truth gains over a dedicated bit are material limitations.

A prospective test should freeze both the codec and the imputation control on a new participant cohort. It should log slot identification, synchronization failures, decoder work, payload-dependent packet outcomes and actual deadlines. A deployment claim would require selecting a useful deadline and measuring how often the extra feature remains unique at that deadline.

The companion archive contains per-round protocols, derived sensor inputs, link evidence, source files, tables and a standard-library verifier. Earlier numerical materials in this release are under the receiver_memory_84_96 subdirectory. The proofs are checked in `exact89/exact.py`, `free94/frontier.py` and `hier96/cap.py`. The single-policy trajectory is in `cut90`, the mixture stress test in `quota91` and the matched imputation test in `proxy95`. Source provenance, licenses and raw extraction instructions are included in `SOURCES.md`.
