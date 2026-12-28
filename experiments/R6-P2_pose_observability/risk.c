// Only for the policy VQ search. H + D is SPD. trace of the translation
// block of the inverse equals the squared norm of the trailing 3x3 of L^-1.
#include <math.h>
static inline double loss(const double *a, const double *b) {
    double l[6][6];
    for(int i=0;i<6;i++) {
        for(int j=0;j<=i;j++) {
            double z=a[6*i+j]+b[6*i+j];
            for(int k=0;k<j;k++) z-=l[i][k]*l[j][k];
            l[i][j]=(i==j)?1/sqrt(z):z*l[j][j];
        }
    }
    double x=l[3][3], y=l[4][4], z=l[5][5];
    double p=-y*l[4][3]*x, q=-z*l[5][4]*y, r=-z*(l[5][3]*x+l[5][4]*p);
    return x*x+y*y+z*z+p*p+q*q+r*r;
}
void search(int n,int k,const double *h,const double *d,int *idx,double *risk){
    for(int i=0;i<n;i++){
        double best=1e300;
        for(int j=0;j<k;j++){
            double s=loss(h+36*i,d+72*j)+loss(h+36*i,d+72*j+36);
            if(s<best){best=s;idx[i]=j;}
        }
        risk[i]=0.5*best;
    }
}
