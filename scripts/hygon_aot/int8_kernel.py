import triton
import triton.language as tl

@triton.jit
def staged_i8(X,W,XS,WS,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pid=tl.program_id(0)
    pm=pid%tl.cdiv(M,BM);pn=pid//tl.cdiv(M,BM)
    rm=pm*BM+tl.arange(0,BM);rn=pn*BN+tl.arange(0,BN);rk=tl.arange(0,BK)
    acc=tl.zeros((BM,BN),tl.int32)
    for start in range(tl.cdiv(K,BK)):
        kk=start*BK+rk
        a=tl.load(X+rm[:,None]*K+kk[None,:],(rm[:,None]<M)&(kk[None,:]<K),0)
        b=tl.load(W+rn[None,:]*K+kk[:,None],(rn[None,:]<N)&(kk[:,None]<K),0)
        acc=tl.dot(a,b,acc,out_dtype=tl.int32)
    # Explicit FP32 operations preserve the NEW SDK epilogue. Do not use the
    # old fused half multiply instruction, which has different rounding.
    sx=tl.load(XS+rm,rm<M,0)[:,None];sw=tl.load(WS+rn,rn<N,0)[None,:]
    scale=tl.inline_asm_elementwise("v_mul_f32 $0, $1, $2",constraints="=v,v,v",args=[sx,sw],dtype=tl.float32,is_pure=True,pack=1)
    value=tl.inline_asm_elementwise("v_mul_f32 $0, $1, $2",constraints="=v,v,v",args=[acc.to(tl.float32),scale],dtype=tl.float32,is_pure=True,pack=1)
    tl.store(Y+rm[:,None]*N+rn[None,:],value.to(Y.dtype.element_ty),(rm[:,None]<M)&(rn[None,:]<N))
