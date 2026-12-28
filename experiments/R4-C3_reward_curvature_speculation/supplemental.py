from attacks import overhead
from reconstruction import check_outputs
from oracle import oracle
from data import *
start=time.monotonic()
extra=overhead()
print(extra,flush=True)
audit=check_outputs()
print(audit,flush=True)
upper=oracle()
save('supplemental',dict(overhead_pp=extra,terminal_audit=audit,clairvoyant=upper,seconds=time.monotonic()-start))
