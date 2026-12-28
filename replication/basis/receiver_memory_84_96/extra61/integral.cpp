#include <algorithm>
#include <cstdint>
#include <cassert>
using std::max; using std::min;
static int flipmask(int m,int flip){return flip?((m&2)>>1)+2*(m&1):m;}
extern "C" void exposure(int rows,int n,int flip,const uint8_t*E,const uint8_t*L,const double*nodes,double*out){
 for(int j=0;j<rows;j++){
  const double *s=nodes+j*24;
  const int t=s[0],l=s[1];const double coef=s[2];
  const double *params=s+3;
  // Compare the final edge reward starting l short gaps back vs l-1.
  double sums[4][3]={};
  for(int sample=0;sample<n;sample++){
    const int e=E[t*n+sample];if(!e)continue;
    const int f=flipmask(e,flip);
    for(int start=0;start<2;start++){
      if(l==start)continue;
      double x=0.,g=0.,u=0.;int b=0;
      for(int a=start;a<l;a++){
        const int mask=L[(t-l+a)*n+sample],r=flipmask(mask,flip);
        const double *q=params+3*a;double p=q[0];
        assert(p>0.);
        double m=max(q[1],min(q[2],x));
        x=r==3?1.:r==0?0.:min(1.,(r==1?m:1.-m)/p);
        u=mask&2?1.:mask==1?min(1.,(1.-p)/p):0.;
        g=b?double(mask&1):u;
        b=bool(mask&(b?1:2));
      }
      const double *q=params+3*l;
      double p=q[0],factor=start?-1.:1.;
      const double h[4]={double(b),g,u,x};
      const double y[4]={double(b),b?1.:min(g,1.-p),u*(1-p),min(x,max(q[1],min(q[2],x)))};
      for(int k=0;k<4;k++){
          int mask=k==3?f:e;
          double raw=(mask&2?y[k]:0.)+(mask&1?h[k]-y[k]:0.);
          double missing=h[k]-raw;
          assert(raw>=-1e-9&&missing>=-1e-9);
          sums[k][0]+=factor*raw;
          sums[k][1]+=factor*missing;
          sums[k][2]+=factor*(mask==3?h[k]:0.);
      }
    }
  }
  for(int mode=0;mode<4;mode++)for(int k=0;k<3;k++)
    out[((l-1)*4+mode)*3+k]+=coef*sums[mode][k]/n;
 }
}
