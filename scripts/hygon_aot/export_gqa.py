from pathlib import Path
import json,os,hashlib,torch,triton,triton.language as tl
from triton.compiler import ASTSource
out=Path(os.environ['AOT_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
assert str(triton.runtime.driver.active.get_current_target().arch).split(':')[0]=='gfx936'
@triton.jit
def split_gqa(Q,K,V,L,T,S,Z,H,PAGES,SCALE):
 batch=tl.program_id(0);head=tl.program_id(1);part=tl.program_id(2)
 rh=tl.arange(0,16);rd=tl.arange(0,128);rn=part*64+tl.arange(0,64)
 # Widen indexing before multiplication. Heads/pages are runtime parameters.
 hh=H.to(tl.int64);bb=batch.to(tl.int64)
 length=tl.minimum(tl.maximum(tl.load(L+batch),0),256);page=tl.load(T+batch).to(tl.int64);valid=(page>=0)&(page<PAGES)
 q=tl.load(Q+((bb*hh*7+head*7+rh[:,None])*128+rd[None,:]),rh[:,None]<7,0)
 k=tl.load(K+(((page*256+rn[:,None])*hh+head)*128+rd[None,:]),valid&(rn[:,None]<length),0)
 scores=tl.dot(q,tl.trans(k))*SCALE
 scores=tl.where(valid&(rn[None,:]<length)&(rh[:,None]<7),scores,-float('inf'))
 maximum=tl.max(scores,1);maximum=tl.where(maximum==-float('inf'),0.,maximum)
 p=tl.exp(scores-maximum[:,None]);denom=tl.sum(p,1)
 vv=tl.load(V+(((page*256+rn[:,None])*hh+head)*128+rd[None,:]),valid&(rn[:,None]<length),0)
 result=tl.dot(p.to(vv.dtype),vv)
 idx=((bb*hh+head)*4+part)*16+rh
 tl.store(S+idx[:,None]*128+rd[None,:],result)
 tl.store(Z+idx*2,maximum);tl.store(Z+idx*2+1,denom)
@triton.jit
def combine_gqa(S,Z,Y,H):
 batch=tl.program_id(0);head=tl.program_id(1);qh=tl.program_id(2)
 pp=tl.arange(0,4);dd=tl.arange(0,128);hh=H.to(tl.int64);bb=batch.to(tl.int64)
 idx=((bb*hh+head)*4+pp)*16+qh
 maximum=tl.load(Z+idx*2);denom=tl.load(Z+idx*2+1)
 actual=tl.where(denom>0,maximum,-float('inf'));top=tl.max(actual,0);top=tl.where(top==-float('inf'),0.,top)
 weight=tl.exp(actual-top);total=tl.sum(denom*weight,0)
 values=tl.load(S+idx[:,None]*128+dd[None,:]);result=tl.sum(values*weight[:,None],0)/tl.where(total>0,total,1.)
 tl.store(Y+(bb*hh*7+head*7+qh)*128+dd,result)

entries=[];lines=['#pragma once'];checks=0
for dtype,code in [(torch.float16,'fp16'),(torch.bfloat16,'bf16')]:
 sig={'Q':'*'+code,'K':'*'+code,'V':'*'+code,'L':'*i32','T':'*i32','S':'*fp32','Z':'*fp32','H':'i32','PAGES':'i32','SCALE':'fp32'}
 c=triton.compile(ASTSource(split_gqa,sig,attrs={(i,):[['tt.divisibility',16]] for i in range(7)}),options={'num_warps':4,'num_stages':1,'matrix_instr_nonkdim':16})
 sig2={'S':'*fp32','Z':'*fp32','Y':'*'+code,'H':'i32'}
 cc=triton.compile(ASTSource(combine_gqa,sig2,attrs={(i,):[['tt.divisibility',16]] for i in range(3)}),options={'num_warps':4,'num_stages':1})
 for fn in [c,cc]:
  index=len(entries);data=fn.asm['hsaco'];(out/f'gqa-{index}.hsaco').write_bytes(data)
  lines.append('static const unsigned char gqa_kernel_'+str(index)+'[] = {'+','.join(map(str,data))+'};')
  entries.append({'index':index,'dtype':str(dtype),'metadata':fn.metadata._asdict(),'sha256':hashlib.sha256(data).hexdigest(),'entry':next(x for x in fn.asm['llir'].splitlines() if x.startswith('define amdgpu_kernel'))})
  for ext in ['ttgir','amdgcn']:(out/f'gqa-{index}.{ext}').write_text(fn.asm[ext])
 for batch,heads,pages in [(1,4,2),(2,2,5),(3,1,3)]:
  q=torch.randn(batch,1,heads*7,128,device='cuda',dtype=dtype)*.1;k=torch.randn(pages,256,heads,128,device='cuda',dtype=dtype)*.1;v=torch.randn_like(k)*.1;lengths=torch.full((batch,),256,device='cuda',dtype=torch.int32);table=torch.arange(batch,device='cuda',dtype=torch.int32)%pages;y=torch.empty_like(q);s=torch.empty((batch,heads,4,16,128),device='cuda');z=torch.empty((batch,heads,4,16,2),device='cuda')
  c[(batch,heads,4)](q,k,v,lengths,table,s,z,heads,pages,128**-.5)
  cc[(batch,heads,7)](s,z,y,heads);torch.cuda.synchronize()
  expected=[]
  for b in range(batch):
   kk=k[int(table[b])].float().repeat_interleave(7,1);vv=v[int(table[b])].float().repeat_interleave(7,1);scores=torch.einsum('hd,lhd->hl',q[b,0].float(),kk)*(128**-.5);expected.append(torch.einsum('hl,lhd->hd',scores.softmax(-1),vv))
  tol=.002 if dtype==torch.float16 else .02;torch.testing.assert_close(y.float()[:,0],torch.stack(expected),rtol=tol,atol=tol);checks+=1
(out/'gqa_embedded_kernels.h').write_text('\n'.join(lines));(out/'gqa-kernels.json').write_text(json.dumps({'checks':checks,'entries':entries},indent=2,default=str))
