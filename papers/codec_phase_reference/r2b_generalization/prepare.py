import torch
from common_protocol import load_coco
print(torch.__version__,torch.cuda.get_device_properties(0))
x=load_coco("train2017",4000,256,42,uint8=True)
torch.save(x,'train.pt')
print(x.shape)
