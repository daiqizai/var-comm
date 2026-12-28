## Why the analytical result holds

This section concerns independent uniform historical bits and independent Bernoulli changes with probability p ≤ 1/2. Conditional on all four current descriptors, D still has its original law. Demands are independent of the source. There is one response, no timing side channel and at most one binary symmetric feedback use with crossover ε = .03. Condition on any public or private coins, even revealing them to the converse decoder.

### Counting with arbitrary archive encoders

At fixed side information and a fixed feedback branch, each possible response determines one estimate for each demand. If two are right, their estimates agree wherever they overlap and recover the union. There are at most K = 2ᵇ guesses of that union across all responses. The best list of K strings of length m takes the largest probabilities first. Let t be the first weight whose cumulative multiplicity reaches K. Then

S(m,b,p) = Σ_{w<t} C(m,w) pʷ (1−p)^(m−w) + [K−Σ_{w<t} C(m,w)] pᵗ (1−p)^(m−t).

The implementation sums exact integer numerators before conversion to floating point. Projection cannot decrease the attainable list mass. In particular each intersection costs at most S₃ = S(3n,2n+1,p), and the two opposite-pair intersections cost at most S₄ = S(4n,2n+1,p).

For a realized set of correct demands, count its largest weight once, bounded by the maximum marginal demand weight. Each remaining demand is charged to its pair with that largest one, at the smaller weight. Summing over all six pairs yields .45 + (.45 + 5 × .05) S₃. Replacing the opposite-pair terms gives .45 + .50 S₄ + .20 S₃. Also each orientation has two success indicators summing to at most one plus their product, so .5 + .5 S₄ is another upper bound. Truncate at one. These are exact evaluations of bounds, not equality claims for the operational optimum.

### Achievable probabilities and limits

A b-row random binary syndrome matrix on one region collides on any two distinct inputs with probability 2⁻ᵇ. From HX and surviving Y compute HD = HX ⊕ HY. Try errors in decreasing probability order with deterministic ties. A rank-j string succeeds with probability at least max(0, 1−(j−1)/2ᵇ) by a union bound. Average this over probabilities to obtain L(n,b). Some fixed matrix attains at least L. Reuse it on independent regions so pair success is at least L². This is a code existence argument. The visual experiment uses actual fixed matrices.

For b/n above h = H₂(p), the information density per bit converges in probability to h by the law of large numbers. With probability tending to one the string has rank ≤ 2^(n(h+δ)), giving vanishing collision error for sufficiently small positive δ. Below h any list of size 2ᵇ covers at most the probability of information density below h−δ plus 2^(b−n(h−δ)). Both vanish. Apply this to unions as well. The extra reliable bit does not change these strict limits.

* **h < 1/2.** Send floor(n/2) checks for each region. Decode just the requested two using their own current views. This approaches one, the trivial converse, without feedback. Adaptive can ignore its bit and tie.
* **1/2 < h < 2/3.** Opposite-pair intersections vanish. Blind success is at most .5 in the limit. Send floor(2n/3) checks apiece for {1,2,3} to cover R0 and C0, attaining .5 asymptotically. Adaptive also uses {2,3,4} for R1 and C1. Only the two demanded regions are decoded. Correct feedback gives the finite lower bound (1−ε)L(n,floor(2n/3))² and limit .97. For a converse, give fusion the actual branch as well as all Y. Except on an event of probability ≤ 4 S₄ (two orientations × two branches), each branch can satisfy at most one row and one column demand. For each orientation the two branch slots either cover both demands once, contributing at most 1−ε conditional on that orientation, or repeat one for at most 1/2. Thus .97 + 4 S₄ suffices.
* **h > 2/3.** All distinct-demand intersections vanish. Blind can serve the most probable pair raw and achieves the limiting upper bound .45. For two branches, except with probability ≤ 12 S₃, each can serve at most one demand. Two different targets give at most (1−ε) times the sum of the two largest weights. Repeating one gives at most .45. Sending raw R0 or R1 realizes at least .9(1−ε) = .873. Swap orientations when columns dominate.

The branch argument holds even if fusion chooses its request bit from its observations, since for fixed X,Y each demand induces one preferred branch and the noisy channel bounds its probability. For noiseless feedback replace ε by zero. For general r replace .45 by max(r,1−r)/2 and .9 by max(r,1−r). No boundary claim at equality. Finite curves use conservative floors and can favor specialization even inside the middle regime. The tabulated 1/2 and 2/3 thresholds concern this source law only.
