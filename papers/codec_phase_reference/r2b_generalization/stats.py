from base import *
t=time.time()
m=Model('vae')
print('vae',m.mu.flatten(),m.std.flatten(),time.time()-t)
