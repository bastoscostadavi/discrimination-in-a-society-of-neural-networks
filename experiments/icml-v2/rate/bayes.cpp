// Conditional replay for one listener at a time. Orthogonal issues imply diagonal C.
// The input z already incorporates the side sent and the listener's current rating.
#include <cmath>
#include <algorithm>

namespace {
double cdf(double h) { return 0.5*std::erfc(-h*0.7071067811865475); }
double pdf(double h) { return 0.3989422804014327*std::exp(-0.5*h*h); }
}

extern "C" void replay(int listeners, int rounds, int samples,
                       const int *speaker, const int *issue, const double *z,
                       const double *unit, double aw, double am, double m,
                       double rate, double learning, double *out) {
    for(int i=0; i<listeners; ++i) {
        for(int r=0; r<samples; ++r) {
            double c[5]={1,1,1,1,1}, mu[40], v[40];
            for(int j=0; j<40; ++j) {
                mu[j]=unit[(i*samples+r)*40+j]-m;
                v[j]=1.;
            }
            for(int t=i*rounds; t<(i+1)*rounds; ++t) {
                int j=speaker[t], p=issue[t];
                double C=c[p], V=v[j], gc=std::sqrt(1+C), gv=std::sqrt(1+V);
                double h=z[t]+aw, k=mu[j]/gv;
                double ph=cdf(h), pk=cdf(k), Z=ph*(1-pk)+(1-ph)*pk;
                double fw=(1-2*pk)*pdf(h)/std::max(1e-14,Z);
                c[p]=C-C*C/(1+C)*fw*(fw+h);
                double new_z=(gc*z[t]+rate*C/gc*fw)/std::sqrt(1+c[p]);
                out[t]+=cdf(new_z)/samples;
                if(t<i*rounds+((rounds-1)/39)*39 && learning>0) {
                    double q=z[t]+am, pq=aw==am ? ph : cdf(q);
                    double fm=(1-2*pq)*pdf(k)/std::max(1e-14,pq*(1-pk)+(1-pq)*pk);
                    mu[j]+=learning*V/gv*fm;
                    v[j]=V-V*V/(1+V)*fm*(fm+k);
                }
            }
        }
    }
}

// Autonomous forecasts. All messages use pre-round opinions.
extern "C" int forecast(int rounds, int draws, const int *speaker, const int *issue,
                        const double *start, const double *unit,
                        double aw, double am, double m, double rate, double learning,
                        int *out) {
    for(int r=0; r<draws; ++r) {
        double w[200], c[200], mu[1600], v[1600], side[40];
        int pos[5]={}, neg[5]={};
        for(int l=0; l<200; ++l) {
            w[l]=start[l]; c[l]=1.;
            pos[l%5]+=w[l]>0; neg[l%5]+=w[l]<0;
        }
        for(int j=0; j<1600; ++j) {mu[j]=unit[1600*r+j]-m; v[j]=1.;}
        for(int t=0; t<rounds; ++t) {
            for(int i=0; i<40; ++i) {
                int b=t*40+i;
                side[i]=w[5*speaker[b]+issue[b]]>=0 ? 1. : -1.;
            }
            for(int i=0; i<40; ++i) {
                int b=t*40+i, p=issue[b], l=i*5+p, j=i*40+speaker[b];
                double C=c[l], V=v[j], gc=std::sqrt(1+C), gv=std::sqrt(1+V);
                double z=side[i]*w[l]/gc, h=z+aw, k=mu[j]/gv;
                double ph=cdf(h), pk=cdf(k), Z=ph*(1-pk)+(1-ph)*pk;
                // Re-evaluate small tail probabilities without cancellation.
                if(Z<1e-8) Z=ph*cdf(-k)+cdf(-h)*pk;
                if(!(Z>0)) return 1;
                double fw=(1-2*pk)*pdf(h)/Z;
                pos[p]-=w[l]>0; neg[p]-=w[l]<0;
                w[l]+=side[i]*rate*C/gc*fw;
                pos[p]+=w[l]>0; neg[p]+=w[l]<0;
                c[l]=C-C*C/(1+C)*fw*(fw+h);
                if(learning>0) {
                    double q=z+am, pq=aw==am ? ph : cdf(q);
                    double denom=pq*(1-pk)+(1-pq)*pk;
                    if(denom<1e-8) denom=pq*cdf(-k)+cdf(-q)*pk;
                    if(!(denom>0)) return 2;
                    double fm=(1-2*pq)*pdf(k)/denom;
                    mu[j]+=learning*V/gv*fm;
                    v[j]=V-V*V/(1+V)*fm*(fm+k);
                }
                if(!(c[l]>0 && v[j]>0 && std::isfinite(mu[j]) && std::isfinite(w[l]))) return 3;
            }
            for(int p=0;p<5;++p) out[(r*rounds+t)*5+p]=std::max(pos[p],neg[p]);
        }
    }
    return 0;
}
