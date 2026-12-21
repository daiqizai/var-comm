// Layered normalized min-sum, one lifted graph. Return information errors.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
int errors(float *ll, int z, int rows, int *start, int *idx, uint8_t *truth, int n) {
    int edges=start[rows];
    float *msg=calloc(edges*z,sizeof(float));
    for(int it=0;it<24;it++) {
        for(int r=0;r<rows;r++) {
            int a=start[r],b=start[r+1];
            for(int j=0;j<z;j++) {
                float u=INFINITY,v=INFINITY;
                int parity=0;
                for(int e=a;e<b;e++) {
                    int i=e*z+j;
                    float t=ll[idx[i]]-msg[i], f=fabsf(t);
                    ll[idx[i]]=t;
                    parity^=t<0;
                    v=fminf(v,fmaxf(f,u));
                    u=fminf(u,f);
                }
                for(int e=a;e<b;e++) {
                    int i=e*z+j;
                    float t=ll[idx[i]];
                    msg[i]=(parity^(t<0)?-.75f:.75f)*(fabsf(t)==u?v:u);
                    ll[idx[i]]=t+msg[i];
                }
            }
        }
        int fail=0;
        for(int r=0;r<rows&&!fail;r++)for(int j=0;j<z&&!fail;j++)
            for(int e=start[r];e<start[r+1];e++)fail^=ll[idx[e*z+j]]<0;
        if(!fail)break;
    }
    free(msg);
    for(int i=0;i<n;i++) if((ll[i]<0)!=truth[i]) return 1;
    return 0;
}
