"""No reviewer digest is pinned for this development challenge."""
import hashlib,hmac,json,os
from pathlib import Path
PINNED_SHA256=None
def authorize(path):
    if not path or not PINNED_SHA256:
        raise PermissionError('An independently pinned external SHA-256 authorization is required.')
    artifact=Path(path)
    if not artifact.is_absolute() or artifact.is_symlink() or artifact.resolve().is_relative_to(Path.cwd()):
        raise PermissionError('authorization must be external')
    raw=artifact.read_bytes()
    if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(),PINNED_SHA256):
        raise PermissionError('unrecognized authorization')
    permit=json.loads(raw)
    lock=Path('dev_lock.json').read_bytes()
    if permit!={'mode':'confirm','experiment':'R4-C3','dev_lock_sha256':hashlib.sha256(lock).hexdigest()}:
        raise PermissionError('scope or lock mismatch')
    manifest=json.loads(lock)
    for family in ['source','results','renderer','inputs']:
        for p,digest in manifest[family].items():
            if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=digest:
                raise PermissionError('manifest changed')
    if set(json.loads(Path('summary.json').read_bytes())['gates'].values())!={'PASS'}:
        raise PermissionError('development gates did not clear')
    raise PermissionError('no sealed evaluator released for this development build')
