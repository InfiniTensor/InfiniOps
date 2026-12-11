// Process-local diagnostic interposer. Delegates every call unchanged; never
// used by the provider package or a qualifying run.
#include <acl/acl.h>
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_rms_norm.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

template<class Function> Function original(const char* name) {
  auto symbol=dlsym(RTLD_NEXT,name);
  if (!symbol) { std::fprintf(stderr,"TRACE missing symbol %s\n",name); std::abort(); }
  return reinterpret_cast<Function>(symbol);
}
void status(const char* name,aclnnStatus code) {
  std::fprintf(stderr,"TRACE %s status=%d\n",name,int(code));
  if (code) { const char* error=aclGetRecentErrMsg(); std::fprintf(stderr,"TRACE recent=%s\n",error?error:"<null>"); }
}
extern "C" aclnnStatus aclnnAddGetWorkspaceSize(const aclTensor* a,const aclTensor* b,const aclScalar* alpha,aclTensor* out,uint64_t* bytes,aclOpExecutor** executor) {
  auto result=original<decltype(&aclnnAddGetWorkspaceSize)>("aclnnAddGetWorkspaceSize")(a,b,alpha,out,bytes,executor);
  status("aclnnAddGetWorkspaceSize",result); std::fprintf(stderr,"TRACE Add workspace=%llu executor=%p\n",static_cast<unsigned long long>(*bytes),static_cast<void*>(*executor)); return result;
}
extern "C" aclnnStatus aclnnAdd(void* workspace,uint64_t bytes,aclOpExecutor* executor,aclrtStream stream) {
  auto result=original<decltype(&aclnnAdd)>("aclnnAdd")(workspace,bytes,executor,stream);status("aclnnAdd",result);return result;
}
extern "C" aclnnStatus aclnnRmsNormGetWorkspaceSize(const aclTensor* input,const aclTensor* weight,double eps,const aclTensor* out,const aclTensor* rstd,uint64_t* bytes,aclOpExecutor** executor) {
  auto result=original<decltype(&aclnnRmsNormGetWorkspaceSize)>("aclnnRmsNormGetWorkspaceSize")(input,weight,eps,out,rstd,bytes,executor);
  status("aclnnRmsNormGetWorkspaceSize",result);std::fprintf(stderr,"TRACE RMS workspace=%llu executor=%p eps=%g\n",static_cast<unsigned long long>(*bytes),static_cast<void*>(*executor),eps);return result;
}
extern "C" aclnnStatus aclnnRmsNorm(void* workspace,uint64_t bytes,aclOpExecutor* executor,aclrtStream stream) {
  auto result=original<decltype(&aclnnRmsNorm)>("aclnnRmsNorm")(workspace,bytes,executor,stream);status("aclnnRmsNorm",result);return result;
}
