import guard
import subprocess
import sys

if __name__=='__main__':
    # Child processes release the CUDA context during CPU-only fitting/scoring.
    steps = ['prepare.py','pvq.py','evaluate.py','analysis_bc.py','report.py']
    start = steps.index(sys.argv[1]) if len(sys.argv)>1 else 0
    for script in steps[start:]:
        subprocess.run([sys.executable,'-B',script],check=True)
