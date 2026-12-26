/* Same argument order as ../phase/kernel.cpp, with one extra control parameter.
   D is the shift used by trust. opinion_shift is used for w and C only. */
#include <cmath>
#include <algorithm>
#include <cstdint>
extern "C" void evolve(int N, int K, int P, long steps, double* w, double* C,
  double* mu, double* V, const double* X, const double* D, const int64_t* rr,
  const int64_t* ee, const int64_t* pp, double zfloor, double vfloor,
  int64_t* counts, double opinion_shift) {
  double cx[256];
  for(long t=0;t<steps;t++){
    int r=rr[t],e=ee[t],p=pp[t];
    const double* x=X+p*K;
    double* wr=w+r*K;
    double* cr=C+r*K*K;
    double er=0,rx=0,xc=0;
    for(int i=0;i<K;i++){
      er+=w[e*K+i]*x[i]; rx+=wr[i]*x[i]; cx[i]=0;
      for(int j=0;j<K;j++)cx[i]+=cr[i*K+j]*x[j];
      xc+=x[i]*cx[i];
    }
    double s=er>=0?1:-1,gc=sqrt(1+xc),v=V[r*N+e],gv=sqrt(1+v);
    double hw=rx*s/gc+opinion_shift, ht=rx*s/gc+D[r*N+e], hm=mu[r*N+e]/gv;
    double pw=.5*erfc(-hw/sqrt(2.)),pt=.5*erfc(-ht/sqrt(2.)),pm=.5*erfc(-hm/sqrt(2.));
    double zw=pw+pm-2*pw*pm,zt=pt+pm-2*pt*pm;
    if(std::min(zw,zt)<zfloor)counts[1]++;
    double fw=(1-2*pm)*exp(-hw*hw/2)/sqrt(2*M_PI)/std::max(zw,zfloor);
    double fm=(1-2*pt)*exp(-hm*hm/2)/sqrt(2*M_PI)/std::max(zt,zfloor);
    double curv=-fw*(fw+hw)/(gc*gc),lo=-(1-1e-9)/std::max(xc,1e-300);
    if(curv<lo){curv=lo; counts[0]++;}
    for(int i=0;i<K;i++){
      wr[i]+=fw*s/gc*cx[i];
      for(int j=0;j<K;j++)cr[i*K+j]+=curv*cx[i]*cx[j];
    }
    mu[r*N+e]+=fm/gv*v;
    double nv=v-fm*(fm+hm)/(gv*gv)*v*v;
    if(nv<vfloor){nv=vfloor;counts[2]++;}
    V[r*N+e]=nv;
  }
}
