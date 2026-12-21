"""Enumerate the quotient by renaming references and test the real header and feedback paths."""
from collections import Counter, deque
from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace
import binascii, math, random, struct
import torch
from frozen import dump, load, rgb2ycbcr, endpoint
from s2_plh_codec_r2 import Header, S2PLHCodec, TransceiverSession, InvalidTermination, Desync, same


@dataclass(frozen=True)
class Token:
    identity: int
    seq: int

    def tag(self, salt, bits=16):
        # Synthetic distinct buffers. Same CRC polynomial and salt suffix as RefFrame.
        return binascii.crc_hqx(struct.pack('>QB', self.identity, salt), 65535) & ((1 << bits) - 1)


EMPTY = (None, None, None, None, 0)


def canon(state):
    labels = {}

    def rename(x):
        if x is None:
            return None
        return Token(labels.setdefault(x, len(labels)), x.seq)

    return (*map(rename, state[:4]), state[4])


def step(state, event, idx, stats=None):
    session = TransceiverSession(SimpleNamespace(tag_bits=16))
    tx, prev, rx, old, nacks = state
    session.tx, session.tx_prev, session.nacks = tx, prev, nacks
    first, detail, flip1, flip2 = event
    salt = session.salt(idx)
    h = Header(int(tx is None), 0, 1, 0, 32, 0 if tx is None else tx.seq,
               0 if tx is None else tx.tag(salt), salt)
    h = Header.read(h.pack() + bytes(4))
    parent = None
    if first and tx is not None:
        for v in (rx, old):
            if v is None:
                continue
            if stats is None:
                match = tx == v  # collision-free quotient
            else:
                stats['wrong_same_sequence_probes'] += int(tx != v and tx.seq == v.seq)
                match = h.matches(v)
            if match:
                parent = v
                break
    accepted = first and (tx is None or parent is not None)
    if stats is not None:
        stats['unsafe_accepts'] += int(accepted and tx != parent)
        stats['prev_selected'] += int(accepted and parent is not None and parent != rx)
        stats['guard'] += int(first and not accepted)
        stats['erasures'] += int(not first)
        stats['accepts'] += int(accepted)
        stats['idr_sent'] += int(tx is None)
        stats['feedback1_flip'] += int(flip1)
        stats['feedback2_flip'] += int(flip2)
    assert not accepted or tx == parent
    seq = 0 if tx is None else 1 - tx.seq
    base, full = Token(2 * idx, seq), Token(2 * idx + 1, seq)
    sent = first ^ flip1
    received = sent and detail
    if accepted:
        old, rx = parent, full if received else base
    session.feedback(accepted ^ flip1, full if sent and (received ^ flip2) else base)
    return (session.tx, session.tx_prev, rx, old, session.nacks)


def recovery(state):
    """Zero denotes next transmission is IDR. Return -1 on a successful inter rollback."""
    for k in range(4):
        if state[0] is None:
            return k
        nxt = step(state, (True, True, False, False), 20 + k)
        if nxt[4] == 0 and nxt[0] is not None:
            assert nxt[0] == nxt[2]
            return -1
        state = nxt
    raise AssertionError('no recovery')


def exhaustive():
    reached, queue = {EMPTY}, deque([EMPTY])
    count = 0
    report = Counter()
    while queue:
        state = queue.popleft()
        if state[2] and state[3]:
            assert state[2].seq != state[3].seq
        report[recovery(state)] += 1
        for event in product([False, True], repeat=4):
            nxt = canon(step(state, event, 10))
            count += 1
            if nxt not in reached:
                reached.add(nxt)
                queue.append(nxt)
    return dict(states=len(reached), transitions=count, recovery_counts=dict(report))


def simulate():
    rng = random.Random(38173)
    state = EMPTY
    stats, delay, after = Counter(), Counter(), Counter()
    streak = 0
    for idx in range(100000):
        first, detail = rng.random() >= .12, rng.random() >= .32
        flip1 = rng.random() < (.018 if first else .061)
        flip2 = rng.random() < (.032 if first and detail else .093)
        old = state
        state = step(state, (first, detail, flip1, flip2), idx, stats)
        if state[0] is not None and state[0] != state[2]:
            delay[recovery(canon(state))] += 1
        if old[0] is not None:
            if state[0] is None:
                after[streak + 1] += 1
            streak = state[4]
        else:
            streak = 0
    n = stats['wrong_same_sequence_probes']
    expected = n * 108000 / 100000 / 65536
    return dict(
        seed=38173, transitions=100000, counts=stats, inputs=
        'Independent first/detail loss .12/.32. Flip probabilities for positive vs negative delivery indications are .018/.061 and .032/.093, including unused indications.',
        clean_suffix_from_divergent_states=delay, consecutive_nacks_at_forced_idr=after,
        residual_risk=dict(
            fps=30, frames_per_hour=108000, wrong_probes_per_frame=n / 100000,
            expected_per_hour=expected, union_bound=min(1., expected),
            iid_probability_at_least_one=-math.expm1(108000 * n / 100000 * math.log1p(-1 / 65536)),
            worst_exposure_expected_per_hour=108000 / 65536, assumptions=
            'Uniform CRC syndrome for each wrong same-sequence hypothesis. At most one per inter packet by alternating RX sequence bits. Independence needed for iid probability. CRC is linear. Appending an identical salt cannot decorrelate retries or repair a collision. No adversarial bound.'
        ))


@torch.inference_mode()
def witnesses():
    # Real rANS streams, including clean erasure and two distinct ambiguity mechanisms.
    nets = endpoint('cuda')
    results = []
    for name, rgb in load('cal'):
        x = rgb2ycbcr(rgb)
        for bits in (0, 16):
            c = S2PLHCodec(nets=nets, tag_bits=bits, canonical_prior=False, use_lca=False)
            _, i = c.encode(x[:1], None, 32)
            packets, p = c.encode(x[1:2], i, 32, 1)
            base = c.decode(packets[0], None, i)
            for why, parent, active, previous in [('clean_drop', base, base, i),
                                                  ('detail_false_ack', p, base, i),
                                                  ('rollback', i, p, i)]:
                pk, v = c.encode(x[2:3], parent, 32, 1)
                h = Header.read(pk[0], tag_bits=bits)
                candidate = next((r for r in (active, previous) if h.matches(r)), None)
                if candidate is None:
                    status = 'guard'
                else:
                    try:
                        child = c.decode(*pk, candidate)
                        status = 'exact' if same(v, child) else 'silent'
                    except InvalidTermination:
                        status = 'InvalidTermination'
                results.append(dict(clip=name, bits=bits, case=why, status=status))
        if len(results) >= 30:
            break
    return results


if __name__ == '__main__':
    data = dict(
        invariant=
        'Given collision-free tags and identical canonical transitions, every accepted child uses the intended parent. The two RX slots always differ in sequence when both populated.',
        proof=
        'Induct from empty rings. IDR removes previous RX and sets sequence zero. Accepted inter saves its matched parent and toggles its bit. Erasure and guard preserve RX. Feedback affects only TX. Enumerate all equality partitions reached after each four-Boolean event, preserving sequence and NACK count, using fresh distinct full/base tokens.',
        delay_key=
        '-1 means a clean inter succeeds without IDR. Otherwise count failed probes before IDR is scheduled, 0 if already due. Three consecutive observed NACKs force IDR on the next slot. Ongoing false ACKs or repeated IDR loss preclude a universal delivery bound.',
        exhaustive=exhaustive(), simulation=simulate(), zero_bit=
        'Clean detail loss alone is safe with correct feedback. A false detail ACK picks the wrong same-sequence child. Rollback can leave the parent in the previous slot. The zero-bit R1 selector ignores even the sequence bit and always tries active. A wrong prior can terminate invalidly or silently drift.',
        real_rans=witnesses())
    dump('protocol_proof_r2.json', data)
