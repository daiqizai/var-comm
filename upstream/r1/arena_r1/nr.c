#include <stdint.h>
#include <math.h>
#include <string.h>
int crc24(uint8_t *bits,int n,int poly){
    int r=0;
    for(int i=0;i<n;i++) r=((r<<1)&0xffffff)^(((r>>23)^bits[i])?(poly&0xffffff):0);
    return r;
}
void parity(uint8_t *w,int z,int k,int rows,int *start,int *pos,int shift){
    for(int e=0;e<start[4];e++) if(pos[e*z]<k*z)
        for(int j=0;j<z;j++) w[k*z+(j+shift)%z]^=w[pos[e*z+j]];
    for(int r=0;r<rows;r++) if(r!=3){
        int dst=(k+r+(r<3))*z;
        for(int e=start[r];e<start[r+1];e++) if(pos[e*z]<dst)
            for(int j=0;j<z;j++) w[dst+j]^=w[pos[e*z+j]];
    }
}
// Layered normalized min-sum. Each circulant is a permutation of z disjoint variables.
int nms(float *x,int rows,int cols,int z,int *start,int *pos,int iters,uint8_t *w){
    float msg[start[rows]*z],lo[z],hi[z];
    int sign[z];
    memset(msg,0,sizeof msg);
    for(int it=1;it<=iters;it++){
        for(int r=0;r<rows;r++){
            for(int j=0;j<z;j++){lo[j]=hi[j]=1e20f;sign[j]=0;}
            for(int e=start[r];e<start[r+1];e++){
                int a=e*z;
                for(int j=0;j<z;j++){
                    float v=x[pos[a+j]]-msg[a+j],b=fabsf(v);
                    msg[a+j]=v;
                    sign[j]^=(v<0);
                    hi[j]=fminf(hi[j],fmaxf(lo[j],b));
                    lo[j]=fminf(lo[j],b);
                }
            }
            for(int e=start[r];e<start[r+1];e++){
                int a=e*z;
                for(int j=0;j<z;j++){
                    float v=msg[a+j];
                    float m=(sign[j]^(v<0)?-.75f:.75f)*(fabsf(v)==lo[j]?hi[j]:lo[j]);
                    msg[a+j]=m;
                    x[pos[a+j]]=v+m;
                }
            }
        }
        for(int i=0;i<cols*z;i++)w[i]=x[i]<0;
        int bad=0;
        for(int r=0;r<rows && !bad;r++){
            uint8_t syn[z]; memset(syn,0,z);
            for(int e=start[r];e<start[r+1];e++)
                for(int j=0;j<z;j++) syn[j]^=w[pos[e*z+j]];
            for(int j=0;j<z;j++) bad|=syn[j];
        }
        if(!bad)return it;
    }
    return iters;
}
