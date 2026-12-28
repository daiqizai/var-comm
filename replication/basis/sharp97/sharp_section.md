## 3A. How large can the gap be at the threshold?

The previous result gives the first possible alphabet. We now optimize the loss over source laws at that alphabet. Allowing several decisions even when a feature is erased amounts to keeping a small tag that distinguishes the possible actions at the receiver. A legacy application which stores just one null symbol per row and discards the tag implements K=1 on its declaring rows.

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
