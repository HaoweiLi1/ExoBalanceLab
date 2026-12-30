// MATLAB owns time integration and the reachability constraints. This MEX file
// evaluates only its stationary spatial term on the accelerator.
#include <mex.h>
#include <cuda.h>
#include <algorithm>
#include <array>
#include <string>

namespace {
CUdevice device;
CUcontext context{};
CUmodule module{};
CUfunction kernel{};
CUdeviceptr field{}, result{}, speeds{}, accel{}, low{}, high{}, flags{};
int nx, nv, nt;
size_t count;
std::array<double,3> dx;
void checked(CUresult code) {
    if (code != CUDA_SUCCESS) {
        const char *why; cuGetErrorString(code,&why);
        mexErrMsgIdAndTxt("Exo:CUDA","%s",why);
    }
}
void cleanup() {
    if (!context) return;
    cuCtxSetCurrent(context);
    for (auto p : {field,result,speeds,accel,low,high,flags}) if (p) cuMemFree(p);
    if (module) cuModuleUnload(module);
    cuDevicePrimaryCtxRelease(device);
    context=nullptr;
}
void copyInput(CUdeviceptr &p, const mxArray *a) {
    size_t n=mxGetNumberOfElements(a)*sizeof(double);
    checked(cuMemAlloc(&p,n));
    checked(cuMemcpyHtoD(p,mxGetPr(a),n));
}
void launch(unsigned mask) {
    void *args[]={&field,&result,&speeds,&accel,&low,&high,&nx,&nv,&nt,
                 &dx[0],&dx[1],&dx[2],&flags,&mask};
    checked(cuLaunchKernel(kernel,(count+127)/128,1,1,128,1,1,0,0,args,nullptr));
}
}
void mexFunction(int nlhs,mxArray **out,int nrhs,const mxArray **in) {
    if (nrhs==6 && mxIsChar(in[0])) {
        if (context) mexErrMsgTxt("Initialize once in a fresh MATLAB process.");
        const mwSize *dims=mxGetDimensions(in[3]);
        if (mxGetNumberOfDimensions(in[3])!=3) mexErrMsgTxt("Expected a 3D acceleration array.");
        nx=dims[0]; nv=dims[1]; nt=dims[2]; count=mxGetNumberOfElements(in[3]);
        for(int k=1;k<6;k++) if (!mxIsDouble(in[k]) || mxIsComplex(in[k])) mexErrMsgTxt("Expected doubles.");
        if (mxGetNumberOfElements(in[1])!=3 || mxGetNumberOfElements(in[2])!=size_t(nv) ||
            mxGetNumberOfElements(in[4])!=size_t(nt) || mxGetNumberOfElements(in[5])!=size_t(nt))
            mexErrMsgTxt("Invalid grid coefficient shapes.");
        std::copy_n(mxGetPr(in[1]),3,dx.begin());
        checked(cuInit(0)); checked(cuDeviceGet(&device,0));
        checked(cuDevicePrimaryCtxRetain(&context,device)); mexAtExit(cleanup);
        checked(cuCtxSetCurrent(context));
        char *ptx=mxArrayToString(in[0]); CUresult status=cuModuleLoad(&module,ptx); mxFree(ptx); checked(status);
        checked(cuModuleGetFunction(&kernel,module,"spatial"));
        copyInput(speeds,in[2]); copyInput(accel,in[3]); copyInput(low,in[4]); copyInput(high,in[5]);
        checked(cuMemAlloc(&field,count*8)); checked(cuMemAlloc(&result,count*8)); checked(cuMemAlloc(&flags,4));
        return;
    }
    if (!context || nrhs!=1 || nlhs!=2 || !mxIsDouble(in[0]) || mxIsComplex(in[0])
        || mxGetNumberOfElements(in[0])!=count) mexErrMsgTxt("Invalid spatial term call.");
    checked(cuCtxSetCurrent(context)); checked(cuMemcpyHtoD(field,mxGetPr(in[0]),count*8));
    checked(cuMemsetD32(flags,0,1)); launch(3);
    unsigned mask=0; checked(cuMemcpyDtoH(&mask,flags,sizeof(mask)));
    if (mask!=3) launch(mask);
    out[0]=mxCreateUninitNumericMatrix(count,1,mxDOUBLE_CLASS,mxREAL);
    checked(cuMemcpyDtoH(mxGetPr(out[0]),result,count*8));
    out[1]=mxCreateDoubleScalar(mask);
}
