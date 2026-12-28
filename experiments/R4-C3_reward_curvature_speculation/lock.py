from data import *
import platform
def lock():
    files=sorted([*ROOT.glob('*.py'),ROOT/'run.sh',ROOT/'planner.cpp',ROOT/'protocol.json'])
    inputs=[*dev,*[Path(f) for f in sorted(allowed) if f not in map(str,dev)]]
    models=[CK/'sd15_fp16',CK/'dinov2_wreg_base']
    weights=sorted(p for model in models for p in model.rglob('*') if '.cache' not in p.parts and p.is_file())
    outputs=[*ROOT.glob('*.csv'),*[ROOT/(n+'.json') for n in ('deadlines','gpu_start','gpu_end','calibration','summary','timing_summary','sanity_check','analysis_runtime','fresh_start','fresh_end','supplemental')],ROOT/'REPORT.md',ROOT/'live.log',ROOT/'fresh.log',ROOT/'pre_depth_check/calibration.json']
    def manifest(f):
        return {os.path.relpath(s):digest(s) for s in f}
    save('dev_lock',dict(mode='dev',source=manifest(files),inputs=manifest(inputs),
          renderer=manifest(weights),results=manifest(outputs),runtime=dict(
          python=sys.version,numpy=np.__version__,**read('gpu_start'),
          compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0]),
          auth_digest=None,status='sealed',audit='append-only run entries, unhashed to allow closure'))
