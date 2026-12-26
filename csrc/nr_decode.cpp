#include <algorithm>
#include <cmath>
#include <vector>
extern "C" int nr_decode(float* llr, const int z, const int rows, const int* starts,
                         const int* columns, const int* shifts, const int limit) {
    const int edges=starts[rows];
    std::vector<float> messages(edges*z,0.0f), extrinsic(32);
    for(int iter=1;iter<=limit;++iter){
        for(int row=0;row<rows;++row){
            int begin=starts[row], end=starts[row+1];
            for(int check=0;check<z;++check){
                float least=1.e20f, second=1.e20f;int min_edge=-1,sign=1;
                for(int edge=begin;edge<end;++edge){
                    int v=columns[edge]*z+(check+shifts[edge])%z;
                    float value=llr[v]-messages[edge*z+check], mag=std::abs(value);
                    extrinsic[edge-begin]=value;if(value<0.f)sign=-sign;
                    if(mag<least){second=least;least=mag;min_edge=edge;}else if(mag<second){second=mag;}
                }
                for(int edge=begin;edge<end;++edge){
                    int v=columns[edge]*z+(check+shifts[edge])%z;
                    float q=extrinsic[edge-begin];
                    float m=0.75f*sign*(q<0.f?-1.f:1.f)*(edge==min_edge?second:least);
                    messages[edge*z+check]=m;llr[v]=q+m;
                }
            }
        }
        bool ok=true;
        for(int row=0;row<rows && ok;++row){
            for(int check=0;check<z && ok;++check){
                int parity=0;
                for(int e=starts[row];e<starts[row+1];++e)
                    parity^=(llr[columns[e]*z+(check+shifts[e])%z]<0.f);
                ok=(parity==0);
            }
        }
        if(ok)return iter;
    }
    return -limit;
}
