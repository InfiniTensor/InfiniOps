from pathlib import Path
import importlib.util,json,os,torch,triton,hashlib
out=Path(os.environ['AOT_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
import int8_kernel as module
assert str(triton.runtime.driver.active.get_current_target().arch).split(':')[0]=='gfx936'
entries=[];lines=['#pragma once'];checks=0
for dtype in (torch.float16,torch.bfloat16):
 for m,n,k,bm,bn,bk,stages in [(16,512,512,16,32,256,2),(128,512,512,64,128,64,3),(1,2048,4096,16,32,256,2),(128,2048,4096,32,64,256,2)]:
  x=torch.randint(-128,128,(m,k),device='cuda',dtype=torch.int8);w=torch.randint(-128,128,(n,k),device='cuda',dtype=torch.int8);xs=torch.full((m,1),.0001,device='cuda');ws=torch.full((n,1),.0002,device='cuda');y=torch.empty((m,n),device='cuda',dtype=dtype)
  def run():return module.staged_i8[(triton.cdiv(m,bm)*triton.cdiv(n,bn),)](x,w,xs,ws,y,m,n,k,bm,bn,bk,num_warps=4,num_stages=stages,matrix_instr_nonkdim=16,kpack=2,enable_fp_fusion=False)
  c=run();torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
  with torch.cuda.graph(g):run()
  for step in range(3):
   if step==0:x.zero_()
   elif step==1:x.fill_(-128);w.fill_(-128)
   else:x.random_(-128,128);w.random_(-128,128)
   expected=((x.cpu().double()@w.cpu().double().T).float()*(xs.cpu()*ws.cpu().T)).to(dtype);y.fill_(float('nan'));torch.cuda.synchronize();g.replay();torch.cuda.synchronize();assert torch.equal(y.cpu().view(torch.uint8),expected.view(torch.uint8));checks+=1
  g.reset();index=len(entries);data=c.asm['hsaco'];(out/f'i8-kernel-{index}.hsaco').write_bytes(data)
  lines.append('static const unsigned char i8_kernel_'+str(index)+'[] = {'+','.join(str(b) for b in data)+'};')
  entries.append(dict(index=index,dtype=str(dtype),m=m,n=n,k=k,bm=bm,bn=bn,bk=bk,metadata=c.metadata._asdict(),sha256=hashlib.sha256(data).hexdigest(),entry=next(x for x in c.asm['llir'].splitlines() if x.startswith('define amdgpu_kernel'))))
(out/'i8_embedded_kernels.h').write_text('\n'.join(lines));(out/'kernels.json').write_text(json.dumps(dict(checks=checks,entries=entries),indent=2,default=str))
print(json.dumps(dict(kernels=len(entries),checks=checks)))
