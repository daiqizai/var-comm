# Fixed-slot inverse for the eight-byte packet

The C++17 header receiver.hpp is self-contained. Its interface takes an eight-byte current packet, expected seven-bit echo, fitted model and workspace. There is no previous sensor prefix. See example.cpp for a minimal two-action example with tied costs.

```bash
g++ -O3 -std=c++17 -Wall -Wextra -Werror example.cpp -o example
./example
bash validate.sh
```

The first test uses only the C++ standard library. The optional Python tests use NumPy, Python 3.10 or later, Bash and GNU g++. The script builds in a fresh directory. To check the trained streams and benchmark them as well, first run the enclosing extension's rerun.sh with an output path. Pass that path as the only argument to validate.sh. On a build with nonexecutable network storage, use an executable working filesystem. Keep assertions enabled for all tests.

## Contract

* Channel inputs are whole packets or erasures. The caller knows which slot holds the current fragment. Models, feature quantization, class order and the echo convention are agreed in advance. The echo check does not establish integrity. An incorrect model or role can silently produce incorrect fields.
* Call fallback::valid on a model when loading it. The caller owns the cost vectors and cumulative ends for the model's lifetime and must provide arrays of the lengths documented in the header. A different workspace is required for each simultaneous receive call. Call fallback::receive only with a valid model. On a false return, discard the entire output.
* A result includes all eight original mandatory bytes and an action indicator. Minus one means that both bytes of the auxiliary record are valid. Zero requests the default decision. A positive value selects the zero-based position in the receiver's ranking. Computing the decision label needs the receiver models. The switch also determines whether a row could have declared a record. See extension/tools/transmit.py in the full replication package for these operations. The header implements packet inversion through the action index.
* The fixed role bit becomes a literal flag. If set, all eight bytes are preserved. Otherwise bytes 1 through 6 give a big-endian address. Its interval identifies the record or a positive decision index. Subtracting the lower interval endpoint yields the ordinal to invert. Echo and residual byte are copied separately.

## Memory argument

A position with costs c for the possible tokens has polynomial P whose coefficient at k counts tokens with cost k after subtracting the local minimum. The constant term is positive. A suffix polynomial is a product of its position polynomials. Its coefficients count completions at each aggregate cost. The first 15-factor suffix fits in 961 unsigned 64-bit counts because the largest cost is 64 and the number of sequences is at most 16^15. For the full 16 factors the implementation compares and subtracts one first-token contribution at a time. Even a tie spanning 16^16 input tuples needs no 65-bit accumulator. Once the total cost is known, lexicographic inversion selects a token by subtracting preceding completion counts.

For the next position recover the shorter suffix from the current one by exact polynomial division. Visit coefficients in increasing order so previously recovered quotient coefficients are available. Nonnegative coefficients and a positive constant term ensure each subtraction is bounded by its starting value. This permits a single reusable count array. Its 7,688 bytes plus 256 declaration costs, 128 costs per alternative and eight bytes per interval end total at most 10,400 bytes in the evaluated 19-action model. This is a count of the model arrays and dedicated workspace. Ordinary stack space, layout metadata, buffers, model inference and application storage are additional.

## Evidence

The independent Python-integer reference constructs full arbitrary-precision suffix tables. It checks 600 packets with tied, mixed and extreme costs and 1,689 extra packets on learned models including populated interval endpoints, middle addresses and literal tests. All six runs per fold were decoded over 485,760 candidate windows. The deterministic audit covers 2,914,560 inversions, including repeated windows. The separately saved timing run used the local-target joint design only. It selected 2,048 test candidates per fold without replacement, one warm-up and five measured repetitions. Each timed region contains the call to receive and clock overhead. Reference comparisons, model loading, classifiers, transport and radio are outside it. Clock values are observational and no embedded device was tested.

This header is an experimental implementation developed with AI assistance. It is accompanied by numerical checks and the study's software and data disclosure in the full replication archive. Validate the model and the application framing in any new integration.
