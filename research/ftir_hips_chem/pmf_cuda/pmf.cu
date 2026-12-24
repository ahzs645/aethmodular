// Optional accelerator for the 101-filter workflow 14 screening and confirmation grids.
// One CUDA block owns one seed for one set. All arithmetic is FP64.
// SERIAL_CHECK executes the same row updates in C++ for CPU-only verification.
#ifdef SERIAL_CHECK
#include <cmath>
#define DEV inline
#define KERNEL
#define SYNC()
constexpr int NT=1, tid=0, job=0;
#else
#define DEV __device__ __forceinline__
#define KERNEL __global__ __launch_bounds__(128)
#define SYNC() __syncthreads()
#define tid ((int)threadIdx.x)
#define job ((int)blockIdx.x)
constexpr int NT=128;
#endif
#ifndef PMF_CHANNELS
#define PMF_CHANNELS 398
#endif
constexpr int N=101, M=PMF_CHANNELS, D=5;
static_assert(M==398 || M==1591, "Unsupported workflow 14 grid");
struct State {
    double g[N][D], h[M][D], old[N][D], inv[M];
    double warp[10][4], total[10];
    int order[D];
};

// All threads, including padding lanes, must call each reduction.
template<int K> DEV void reduce(State &s, double (&a)[K]) {
#ifdef SERIAL_CHECK
    for(int k=0;k<K;k++) s.total[k]=a[k];
#else
    #pragma unroll
    for(int k=0;k<K;k++){
        double v=a[k];
        #pragma unroll
        for(int d=16; d>0; d/=2) v+=__shfl_down_sync(0xffffffff,v,d);
        if((tid&31)==0) s.warp[k][tid/32]=v;
    }
    SYNC();
    if(tid<K) {
        double v=0;
        #pragma unroll
        for(int j=0;j<4;j++) v+=s.warp[tid][j];
        s.total[tid]=v;
    }
#endif
    SYNC();
}

DEV int tri(int k,int l){
    int a=k<l?k:l, b=k<l?l:k;
    return a*(9-a)/2+b;
}

// Use H and the previous G to evaluate the SAME Huber weights in both updates.
// Projected gradient diagnostics are evaluated at a single, unmodified solution.
template<bool G, bool CHECK> DEV void rows(State &s, const double *obs, double limit, double *stats) {
    constexpr int R=G?N:M, C=G?M:N;
    #pragma unroll 1
    for(int r=tid;r<R;r+=NT){
        double z[D], b[D]={}, gram[15]={}, grad[D]={};
        double q=0;
        #pragma unroll
        for(int k=0;k<D;k++){
            z[k]=G?s.g[r][k]:s.h[r][k];
            if(G && !CHECK) s.old[r][k]=z[k];
        }
        #pragma unroll 1
        for(int j=0;j<C;j++){
            double y[D], pred=0.;
            #pragma unroll
            for(int k=0;k<D;k++) {
                y[k]=G?s.h[j][k]:s.g[j][k];
                if(CHECK || limit>0.) pred+=z[k]*((G||CHECK)?y[k]:s.old[j][k]);
            }
            double x=obs[j*R+r]*s.inv[G?j:r];
            double e=x-pred, a=fabs(e);
            bool large=limit>0. && a>limit;
            double w=large ? limit/a : 1.;
            if(CHECK && G) q+=large ? limit*(2.*a-limit) : e*e;
            #pragma unroll
            for(int k=0;k<D;k++){
                b[k]+=(w*x)*y[k];
                if(CHECK) grad[k]+=(w*e)*y[k];
                else {
                    #pragma unroll
                    for(int l=k;l<D;l++) gram[tri(k,l)]+=(w*y[k])*y[l];
                }
            }
        }
        if(CHECK){
            stats[0]+=q;
            #pragma unroll
            for(int k=0;k<D;k++){
                if(z[k]>0 || grad[k]>0) stats[1]+=grad[k]*grad[k];
                stats[2]+=b[k]*b[k];
            }
        } else {
            double inv[D];
            #pragma unroll
            for(int k=0;k<D;k++){
                double den=gram[tri(k,k)];
                inv[k]=den>0 ? 1./den : 0.;
            }
            #pragma unroll 1
            for(int sweep=0;sweep<12;sweep++){
                #pragma unroll
                for(int k=0;k<D;k++){
                    double v=0.;
                    #pragma unroll
                    for(int l=0;l<D;l++) v+=gram[tri(k,l)]*z[l];
                    z[k]=fmax(0.,z[k]+(b[k]-v)*inv[k]);
                }
            }
            #pragma unroll
            for(int k=0;k<D;k++) {
                if(G) s.g[r][k]=z[k];
                else s.h[r][k]=z[k];
            }
        }
    }
}

DEV void step(State &s, const double *x, const double *xt, double limit) {
    rows<true,false>(s,xt,limit,nullptr);
    SYNC();
    rows<false,false>(s,x,limit,nullptr);
    // The same thread that wrote this row reads it before synchronization.
    double norm[D]={};
    for(int i=tid;i<M;i+=NT){
        #pragma unroll
        for(int k=0;k<D;k++) norm[k]+=s.h[i][k]*s.h[i][k];
    }
    reduce(s,norm);
    #pragma unroll
    for(int k=0;k<D;k++){
        double v=s.total[k]>0 ? sqrt(s.total[k]) : 1.;
        for(int i=tid;i<M;i+=NT) s.h[i][k]/=v;
        for(int i=tid;i<N;i+=NT) s.g[i][k]*=v;
    }
    SYNC();
}

DEV void diagnostic(State &s, const double *x, const double *xt, double limit, bool both){
    double stats[3]={};
    rows<true,true>(s,xt,limit,stats);
    if(both) rows<false,true>(s,x,limit,stats);
    reduce(s,stats);
}

// Sort by physical mass at the end of each fit, export the selected state,
// and transform it in place for the next round, using the analytic inverse.
DEV void transition(State &s, const double *u, double *outG, double *outH, int round){
    double sums[10]={};
    for(int i=tid;i<N;i+=NT){
        #pragma unroll
        for(int k=0;k<D;k++) sums[k]+=s.g[i][k];
    }
    for(int i=tid;i<M;i+=NT){
        #pragma unroll
        for(int k=0;k<D;k++) sums[k+D]+=s.h[i][k]*u[i];
    }
    reduce(s,sums);
    if(tid==0){
        for(int k=0;k<D;k++){
            int j=k;
            while(j>0){
                int prev=s.order[j-1];
                if(s.total[k]*s.total[k+D]<=s.total[prev]*s.total[prev+D]) break;
                s.order[j--]=prev;
            }
            s.order[j]=k;
        }
    }
    SYNC();
    const bool save=round%60==0;
    const int turn=round/60;
    const double p=turn==0?-.0005:turn==1?-.001:turn==2?-.002:turn==3?-.003:-.005;
    double scale[D];
    #pragma unroll
    for(int k=0;k<D;k++){
        double v=s.total[s.order[k]];
        scale[k]=v>0 ? v/N : 1.;
    }
    for(int i=tid;i<N;i+=NT){
        double z[D],sum=0.;
        #pragma unroll
        for(int k=0;k<D;k++){
            double v=s.g[i][s.order[k]];
            if(save) outG[(turn*N+i)*D+k]=v;
            z[k]=v/scale[k];
            sum+=z[k];
        }
        #pragma unroll
        for(int k=0;k<D;k++) s.g[i][k]=fmax(1.e-9,z[k]*(1.-p)+p*sum);
    }
    for(int i=tid;i<M;i+=NT){
        double z[D],sum=0.;
        #pragma unroll
        for(int k=0;k<D;k++){
            double v=s.h[i][s.order[k]];
            if(save) outH[(turn*M+i)*D+k]=v*u[i];
            z[k]=v*scale[k];
            sum+=z[k];
        }
        double sub=p*sum/(1.+4.*p);
        #pragma unroll
        for(int k=0;k<D;k++) s.h[i][k]=fmax(1.e-12/u[i],(z[k]-sub)/(1.-p));
    }
    SYNC();
}

#ifndef SERIAL_CHECK
// Older devices allow only 48 KiB of static shared memory. Report the exact size
// so the driver can opt in to the larger dynamic allocation for confirmation.
extern "C" {
__device__ __constant__ int pmf_state_size = sizeof(State);
}
#endif

extern "C" KERNEL void pmf(const double *x, const double *xt, const double *us,
    const double *initialG, const double *initialH, double limit,
    double *allG, double *allH, double *metrics) {
#ifdef SERIAL_CHECK
    State s;
#else
    extern __shared__ State states[];
    State &s = states[0];
#endif
    const double *u=us+job*M;
    double *g=allG+job*6*N*D, *h=allH+job*6*M*D, *q=metrics+job*8;
    for(int i=tid;i<N;i+=NT)
        for(int k=0;k<D;k++) s.g[i][k]=initialG[(job*N+i)*D+k];
    for(int i=tid;i<M;i+=NT){
        s.inv[i]=1./u[i];
        for(int k=0;k<D;k++) s.h[i][k]=initialH[(job*M+i)*D+k]/u[i];
    }
    SYNC();
    int stable=0;
    double prev=0.;
    for(int it=0;it<=10000;it++) {
        if(it%10==0){
            diagnostic(s,x,xt,limit,stable>=2);
            double obj=s.total[0];
            if(it){
                double change=(prev-obj)/prev;
                stable=change>=-1.e-10 && change<1.e-7 ? stable+1 : 0;
            }
            prev=obj;
            bool ok=stable>=3 && s.total[1]<=1.e-10*s.total[2];
            if(ok || it==10000){
                if(tid==0){ q[0]=it; q[1]=ok?1.:0.; q[2]=obj; }
                break;
            }
        }
        step(s,x,xt,limit);
    }
    SYNC();
    transition(s,u,g,h,0);
    #pragma unroll 1
    for(int round=1;round<=300;round++){
        #pragma unroll 1
        for(int j=0;j<4;j++) step(s,x,xt,limit);
        if(round%60==0){
            diagnostic(s,x,xt,limit,false);
            if(tid==0) q[2+round/60]=s.total[0];
        }
        transition(s,u,g,h,round);
    }
}
