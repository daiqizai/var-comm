// Independent source shards. Public profile, partition and basis are fixed by method.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <vector>
using namespace std;
using Z=complex<double>;
using U=uint8_t;
extern "C" size_t ZSTD_compress(void*,size_t,const void*,size_t,int);
extern "C" size_t ZSTD_decompress(void*,size_t,const void*,size_t);
static int zip(const U *src,int n,U *dst) {
    size_t size=ZSTD_compress(dst,512,src,n,2);
    return size>512?513:int(size);
}
static int qi(double x,int limit){return int(nearbyint(clamp(x,-double(limit),double(limit))));}
static int zz(int n){return n<0?-2*n-1:2*n;}
static int un(int n){return n&1?-(n+1)/2:n/2;}
static Z dot(const Z *y,const Z *x){
    Z z=0;
    for(int j=0;j<64;j++)z+=conj(y[j])*x[j];
    return z;
}
static Z project(const double *b,const Z *y){
    Z z=0;
    for(int j=0;j<64;j++)z+=b[j]*y[j];
    return z;
}
// Gain bytes precede the compressed innovation, including the reset cell.
static int width(int rule){return rule==5?2:rule==6?4:rule==7?1:0;}
template<bool tx> static Z gain(int rule,Z a,U *p){
    if(rule<5 || rule==8)return 1.;
    if(rule==7){
        if(tx)*p=qi(sqrt(min(16.,abs(a)))*63.75,255);
        return pow(*p/63.75,2);
    }
    int m=rule==5?127:32767;
    auto part=[&](double v,U *s){
        if(tx){
            int num=zz(qi(asinh(v)*m/asinh(16.),m));
            s[0]=num&255;
            if(m>127)s[1]=num>>8;
        }
        return sinh(un(s[0]+(m>127?256*s[1]:0))*asinh(16.)/m);
    };
    return {part(a.real(),p),part(a.imag(),p+width(rule)/2)};
}
static Z align_tx(int rule,const Z *x,const Z *y,const Z *shuffle,const double *basis,int cz,U *p,Z &g){
    Z d=0;
    if(rule==1||rule==2){
        int id=cz;
        Z ref;
        if(rule==2){
            double best=-1;
            for(int j=0;j<64;j++){
                Z tmp=project(basis+j*64,y);
                if(norm(tmp)>best){best=norm(tmp);id=j;ref=tmp;}
            }
        }else ref=project(basis+id*64,y);
        d=conj(ref)*project(basis+id*64,x);
    }else if(rule>=3&&rule<=7)d=dot(y,rule==3?shuffle:x);
    Z a=0;
    if(rule>=5&&rule<=7){
        double den=dot(y,y).real();
        if(den>1e-25)a=d/den;
    }
    g=gain<true>(rule,a,p);
    if(rule==5||rule==6||abs(d)<1e-25)return 1.;
    return conj(d)/abs(d);
}
static void shuffle_bits(const U *in,U *out,int n,bool inverse){
    // n is divisible by eight
    for(int i=0;i<n;i+=8){
        uint64_t x=0;
        if(!inverse)memcpy(&x,in+i,8);
        else for(int k=0;k<8;k++)x|=uint64_t(in[k*(n/8)+i/8])<<(8*k);
        uint64_t t=(x^(x>>7))&0x00AA00AA00AA00AAULL;x^=t^(t<<7);
        t=(x^(x>>14))&0x0000CCCC0000CCCCULL;x^=t^(t<<14);
        t=(x^(x>>28))&0x00000000F0F0F0F0ULL;x^=t^(t<<28);
        if(inverse)memcpy(out+i,&x,8);
        else for(int k=0;k<8;k++)out[k*(n/8)+i/8]=x>>(8*k);
    }
}
extern "C" int encode(int n,int rule,int cz,const Z *x,const Z *perm,const double *b,
                     const double *scale,U *pkt,double *energy){
    int header=7+n*width(rule),len=128*n;
    if(header>=490)return -1;
    vector<U> raw(2*len),bits(2*len);
    U tmp[512],other[512],prefix[512]={};
    double power=0;
    for(int i=0;i<64*n;i++)power+=norm(x[i]);
    double rms=sqrt(power/(128*n))+1e-12;
    double lo=-6,hi=6;
    int size=-1;
    for(int it=0;it<10;it++){
        double mid=it?(lo+hi)/2:hi;
        float q=rms*exp2(mid);
        double steps[64];
        for(int j=0;j<64;j++)steps[j]=q*scale[j]*(rule==8?(j<12?.65:1.8):1.);
        Z y[64]={};
        double e=0;bool wide=false;
        for(int t=0;t<n;t++){
            Z g;
            Z rot=align_tx(rule,x+t*64,y,perm+t*64,b,cz,prefix+7+t*width(rule),g);
            for(int j=0;j<64;j++){
                int idx=t*64+j;
                // Profile 8 transmits independent graph modes plus their orthogonal complement.
                Z pred=rule==8?Z(0):g*y[j];
                Z err=rot*x[idx]-pred;
                e+=norm(err);
                int a=qi(err.real()/steps[j],32767),c=qi(err.imag()/steps[j],32767);
                wide|=(abs(a)>127||abs(c)>127);
                raw[len+2*idx]=zz(a)>>8;raw[len+2*idx+1]=zz(c)>>8;
                raw[2*idx]=zz(a);raw[2*idx+1]=zz(c);
                y[j]=pred+Z(a,c)*steps[j];
            }
        }
        int bytes=wide?2*len:len;
        int a=zip(raw.data(),bytes,tmp);
        shuffle_bits(raw.data(),bits.data(),bytes,false);
        int c=zip(bits.data(),bytes,other);
        int l=min(a,c);
        if(header+l<=512){
            hi=mid;size=header+l;*energy=e;
            memcpy(prefix,&q,4);prefix[4]=l&255;prefix[5]=l>>8;prefix[6]=(c<a)+2*wide;
            memcpy(pkt,prefix,header);memcpy(pkt+header,c<a?other:tmp,l);
        }else lo=mid;
    }
    return size;
}
extern "C" int decode(int n,int rule,const double *scale,U *pkt,Z *out){
    int header=7+n*width(rule),l=pkt[4]+256*pkt[5],len=n*128;
    float q;memcpy(&q,pkt,4);
    bool wide=pkt[6]&2;
    int bytes=wide?2*len:len;
    vector<U> raw(bytes),tmp(bytes);
    if(l+header>512||ZSTD_decompress(tmp.data(),bytes,pkt+header,l)!=size_t(bytes))return -1;
    if(pkt[6]&1)shuffle_bits(tmp.data(),raw.data(),bytes,true);
    else raw.swap(tmp);
    for(int t=0;t<n;t++){
        Z g=gain<false>(rule,0,pkt+7+t*width(rule));
        for(int j=0;j<64;j++){
            int i=t*64+j;
            double step=q*scale[j]*(rule==8?(j<12?.65:1.8):1.);
            Z pred=(t&&rule!=8)?g*out[i-64]:Z(0);
            int a=raw[i*2]+(wide?256*raw[len+i*2]:0);
            int c=raw[i*2+1]+(wide?256*raw[len+i*2+1]:0);
            out[i]=pred+Z(un(a),un(c))*step;
        }
    }
    return 0;
}
// Signed integer time differences, optional graph-tree decorrelation, byte planes then bitshuffle.
extern "C" int time_encode(int n,const double *x,const int *parent,U *pkt){
    int count=n*64,size=-1;
    vector<int> diff(count);
    vector<U> raw(2*count),shuf(2*count);
    double peak=1;
    for(int i=0;i<count;i++)peak=max(peak,abs(x[i]));
    double lo=-15,hi=2;
    for(int it=0;it<12;it++){
        double mid=it?(lo+hi)/2:hi;float q=peak*exp2(mid);
        for(int j=0;j<64;j++){
            int last=0;
            for(int i=j;i<count;i+=64){
                int val=qi(x[i]/q,8191);diff[i]=val-last;last=val;
            }
        }
        int best=513,mode=0;
        U tmp[512],save[512];
        for(int spatial=0;spatial<2;spatial++){
            for(int i=0;i<count;i++){
                int j=i%64,k=parent[j];
                int z=zz(diff[i]-(spatial&&k>=0?diff[i-j+k]:0));
                raw[i]=z&255;raw[count+i]=z>>8;
            }
            shuffle_bits(raw.data(),shuf.data(),count*2,false);
            for(int bit=0;bit<2;bit++){
                int l=zip(bit?shuf.data():raw.data(),count*2,tmp);
                if(l<best){best=l;mode=spatial*2+bit;memcpy(save,tmp,l);}
            }
        }
        if(best<=505){
            hi=mid;size=best+7;memcpy(pkt,&q,4);
            pkt[4]=best&255;pkt[5]=best>>8;pkt[6]=mode;memcpy(pkt+7,save,best);
        }else lo=mid;
    }
    return size;
}
extern "C" int time_decode(int n,const U *pkt,const int *parent,double *out){
    int count=n*64,l=pkt[4]+256*pkt[5];
    float q;memcpy(&q,pkt,4);
    vector<U> raw(2*count),tmp(2*count);
    if(l>505||ZSTD_decompress(tmp.data(),count*2,pkt+7,l)!=size_t(count*2))return -1;
    if(pkt[6]&1)shuffle_bits(tmp.data(),raw.data(),count*2,true);
    else raw.swap(tmp);
    int prev[64]={},diff[64]={};
    for(int i=0;i<count;i++){
        int j=i%64,k=parent[j];
        diff[j]=un(raw[i]+256*raw[i+count])+(pkt[6]>=2&&k>=0?diff[k]:0);
        prev[j]+=diff[j];out[i]=double(q)*prev[j];
    }
    return 0;
}
// All off-diagonal pairs, 13-window sums. Cache identical surviving time subsets per frequency.
extern "C" void coh(int nm,const Z *x,const Z *y,const U *keep,double *errors){
    double den=0;
    for(int f=0;f<23;f++){
        double acc[8192]={};
        int keys[8192],idx[8192],nk=0;
        int map[8192]={};
        for(int m=0;m<nm;m++){
            int key=0;
            for(int t=0;t<13;t++)key|=keep[m*299+t*23+f]<<t;
            if(!map[key]){keys[nk++]=key;map[key]=nk;}
            idx[m]=map[key]-1;
        }
        double dx[64]={},dy[64*13];
        vector<double> inv(nk*64);
        for(int i=0;i<64;i++){
            for(int t=0;t<13;t++){
                int k=(23*t+f)*64+i;
                dx[i]+=norm(x[k]);dy[t*64+i]=norm(y[k]);
            }
            dx[i]=dx[i]>0?1/sqrt(dx[i]):0;
            for(int m=0;m<nk;m++){
                double a=0;
                for(int t=0;t<13;t++)if(keys[m]>>t&1)a+=dy[t*64+i];
                inv[m*64+i]=a>0?1/sqrt(a):0;
            }
        }
        for(int i=0;i<64;i++)for(int j=0;j<i;j++){
            Z v=0,p[13],full=0;
            for(int t=0;t<13;t++){
                int k=(23*t+f)*64;v+=x[k+i]*conj(x[k+j]);
                p[t]=y[k+i]*conj(y[k+j]);full+=p[t];
            }
            v*=dx[i]*dx[j];den+=norm(v);
            for(int m=0;m<nk;m++){
                Z z=0;
                if(keys[m]==8191)z=full;
                else {
                    int alive=keys[m];
                    while(alive){z+=p[__builtin_ctz(alive)];alive&=alive-1;}
                }
                acc[m]+=norm(v-z*(inv[m*64+i]*inv[m*64+j]));
            }
        }
        for(int m=0;m<nm;m++)errors[m]+=acc[idx[m]];
    }
    for(int m=0;m<nm;m++)errors[m]/=max(den,1e-30);
}
