"""Capacity census before paired trials. Costs include the calibration and frame."""
import math
import json
import time
from inputs import arguments, tiles, bins, BUDGETS
from spatial import mask_forms, pyramid, splitting, write_tree
from wire import probability


def census(args):
    start = time.process_time()
    rows = []
    for tile, field in tiles(args):
        z = bins(field, (field.min(), field.max()))
        pyr = pyramid(z)
        full = len(write_tree(pyr, splitting(pyr, z.size)))+10
        for protocol, hs in [('A', [3]), ('B', list(range(7)))]:
            forms = [len(d)+10 for d in mask_forms(z, hs)]
            k = math.ceil(min(*forms, full)/60)
            rows.append(dict(tile=tile, side=len(z), protocol=protocol, zlib=forms[0],
                             png=forms[1], binary_tree=forms[2], full_tree=full, k=k,
                             p_full={str(n*64): probability(n, k) for n in BUDGETS}))
    report = {}
    for row in rows:
        for budget, value in row['p_full'].items():
            key = f"{row['protocol']}_{row['side']}_{budget}"
            report.setdefault(key, []).append(value)
    means = {key: sum(v)/len(v) for key, v in report.items()}
    doc = dict(census=rows, iid_full=means, cpu_seconds=time.process_time()-start)
    (args.raw/'screen.json').write_text(json.dumps(doc, indent=1))
    print(means, doc['cpu_seconds'])


if __name__ == '__main__':
    census(arguments())
