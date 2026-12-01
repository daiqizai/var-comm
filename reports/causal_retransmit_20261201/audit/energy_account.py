"""Independent, exact ledger for the registered single-radio TDD schedule."""
from pathlib import Path
import json


def schedule():
    # (occupied symbol periods, total complex-symbol energy), per round.
    adaptive = {
        "first_forward": (8 * 384, 8 * 384),
        "turn_to_reverse": (16, 0),
        "reverse_requested_address": (32, 32),
        "turn_to_forward": (16, 0),
        "forward_returned_address": (32, 32),
        "forward_repair": (384, 384),
    }
    fixed = {
        "first_forward": (8 * 384, 8 * 384),
        "forward_repair": (480, 448),
    }
    ledger = {}
    for name, rows in (("adaptive", adaptive), ("fixed", fixed)):
        # Original payload is normalized once per image. The entries for first
        # forward denote one fourth of its total energy; actual groups may vary.
        reverse_energy = 4 * sum(e for k, (_, e) in rows.items() if k.startswith('reverse_'))
        total_symbols = 4 * sum(n for n, _ in rows.values())
        total_energy = 4 * sum(e for _, e in rows.values())
        ledger[name] = dict(time_and_energy_by_segment_per_round=rows, rounds=4,
                            occupied_symbol_periods=total_symbols,
                            total_expected_energy=total_energy,
                            forward_energy=total_energy - reverse_energy,
                            reverse_energy=reverse_energy,
                            avg_bidirectional_power_per_period=total_energy / total_symbols)

    assert ledger['adaptive']['occupied_symbol_periods'] == ledger['fixed']['occupied_symbol_periods'] == 14208
    assert ledger['adaptive']['total_expected_energy'] == ledger['fixed']['total_expected_energy'] == 14080
    assert ledger['adaptive']['reverse_energy'] == 128 and ledger['fixed']['reverse_energy'] == 0
    assert 4 * (fixed['forward_repair'][0] - adaptive['forward_repair'][0]) == 384
    return ledger


if __name__ == '__main__':
    out = Path(__file__).resolve().parent / 'energy_account.json'
    out.write_text(json.dumps(schedule(), indent=2) + '\n', encoding='utf-8')
