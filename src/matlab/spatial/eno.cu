// Double-precision paired ENO3 derivatives for helperOC's fixed YM experiment.
// Dimensions are MATLAB column-major. Ghost cells use addGhostExtrapolate.
__device__ double sample(const double *p, int i, int n, int stride, int offset) {
    int j = i + offset;
    if (j >= 0 && j < n) return p[offset * stride];
    int edge = j < 0 ? 0 : n - 1;
    int inward = j < 0 ? 1 : -1;
    double a = p[(edge - i)*stride];
    double b = p[(edge + inward - i)*stride];
    double sign = (a > 0) - (a < 0);
    return a + abs(j-edge) * (fabs(a-b) * sign);
}
__device__ void eno(const double *p, int i, int n, int stride, double dx, double &l, double &r) {
    double d1[6], d2[5], d3[4];
    double inv = 1.0/dx;
    double prev = sample(p,i,n,stride,-3);
    #pragma unroll
    for (int k=0; k<6; ++k) {
        double cur = sample(p,i,n,stride,k-2);
        d1[k] = inv*(cur-prev);
        prev=cur;
    }
    #pragma unroll
    for (int k=0; k<5; ++k) d2[k] = (0.5*inv)*(d1[k+1]-d1[k]);
    #pragma unroll
    for (int k=0; k<4; ++k) d3[k] = ((1.0/3)*inv)*(d2[k+1]-d2[k]);
    const double dx2=dx*dx;
    #pragma unroll
    for (int side=0; side<2; ++side) {
        bool left2 = fabs(d2[1+side]) < fabs(d2[2+side]);
        int j = side + (left2 ? 0 : 1);
        bool left3 = fabs(d3[j]) < fabs(d3[j+1]);
        int stencil = (left2 ? 0 : 1) + (left3 ? 0 : 1);
        // For the mixed stencil ToolboxLS uses its left-then-right expression.
        double v = d1[2+side] + (side == 0 ? dx : -dx)*d2[1+side+(stencil==2)];
        double factor = side==0 ? (stencil!=2 ? 2 : -1) : (stencil==2 ? 2 : -1);
        v += (factor*dx2)*d3[side+stencil];
        if (side) r=v; else l=v;
    }
}
extern "C" __global__ void spatial(const double *y, double *out, const double *vel,
    const double *acc, const double *lo, const double *hi, int nx, int nv, int nt,
    double dx, double dv, double dtq, unsigned *flags, unsigned use) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    bool neg=false, nonneg=false;
    if (id < nx*nv*nt) {
        int i=id%nx, j=(id/nx)%nv, k=id/(nx*nv);
        double l0,r0,l1,r1,l2,r2;
        eno(y+id,i,nx,1,dx,l0,r0);
        eno(y+id,j,nv,nx,dv,l1,r1);
        eno(y+id,k,nt,nx*nv,dtq,l2,r2);
        neg = l2<0 || r2<0;
        nonneg = l2>=0 || r2>=0;
        double c2 = 0.5*(r2+l2);
        double u = c2 >= 0 ? lo[k] : hi[k];
        double alpha = fmax((use & 1) ? fabs(hi[k]) : 0., (use & 2) ? fabs(lo[k]) : 0.);
        double ham = 0.5*(l0+r0)*vel[j] + 0.5*(l1+r1)*acc[id] + c2*u;
        double diss = 0.5*(r0-l0)*fabs(vel[j]) + 0.5*(r1-l1)*fabs(acc[id]) + 0.5*(r2-l2)*alpha;
        out[id] = ham+diss;
    }
    int hasNeg=__syncthreads_or(neg);
    int hasNonneg=__syncthreads_or(nonneg);
    if (threadIdx.x==0) atomicOr(flags, unsigned(hasNeg) | (unsigned(hasNonneg)<<1));
}
