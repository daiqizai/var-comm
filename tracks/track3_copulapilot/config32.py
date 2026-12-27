"""Constants and output locations for the 32-channel protocol."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
CACHE = ROOT/'cache'/'k32'
CKPT = ROOT/'checkpoints'/'k32'
OUTPUT = ROOT.parents[1]/'results'/'track3_copulapilot.json'
DB = (1, 4, 7, 10, 13)
K = 32
TEST = ('coco','imagenet','kodak','kodak512')
U='Uncorrected'
O='Oracle_CSI'
M4='Classical_M4_Moment'
Y='Cycle_ReEncode_Consistency'
M='MarginalPilot'
C='CopulaPilot_DepOnly'
F='CopulaPilot_Full'
D='Supervised_4Way_PhaseCls'
MC='MarginalPilot_ContRefine'
FC='CopulaPilot_Full_ContRefine'
