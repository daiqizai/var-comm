"""CPU development or explicitly authorized, locked, single-shot evaluation."""
from seal import *
import argparse
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--mode',required=True,choices=['dev','confirm'])
    a.add_argument('--authorization',type=Path)
    args=a.parse_args()
    if args.mode=='confirm':
        from authorization import confirm
        confirm(args.authorization)
        return
    assert not args.authorization
    install('audit_access.json')
    from experiment import dev
    dev()
if __name__=='__main__':main()
