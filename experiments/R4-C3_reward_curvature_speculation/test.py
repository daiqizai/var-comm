from symbolic import Machine
for j in range(2):
 m=Machine(j,'cpu')
 c=m.curves()
 print([sum(r[3] for r in c if r[2]==k) for k in range(m.N+1)])
 print([r for r in c if r[2]==m.N and not r[3]][:5])
