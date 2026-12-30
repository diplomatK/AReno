"""Explore tile parameters outside the Trainer, with a frozen FP32 head."""
import statistics
import torch
from areno.accel.kernels.cce import backward_kernel, forward_kernel, replay_normalizer

torch.manual_seed(71)
n, v, d = 512, 151936, 1024
x = torch.randn(n, d, device="cuda")
w = torch.randn(v, d, device="cuda") * .03
y = torch.zeros(n, device="cuda", dtype=torch.long)
p = x.new_empty((v//32, n))
q = torch.empty_like(p)
t = x.new_empty(n)
m = x.new_full((n,), 5.)
lse = x.new_full((n,), 7.)
z = torch.zeros_like(lse)
dx = torch.zeros_like(x)
g = torch.ones_like(lse)/n
for kind in ("replay", "forward", "backward"):
    for a,b,k,r,s in [(32,128,64,1,3),(32,128,64,4,3),(32,128,64,4,1),(64,128,32,4,2),
                      (64,64,32,4,2),(128,64,32,4,2),(64,128,64,4,1),(128,128,32,8,2),
                      (64,128,32,8,2),(128,64,32,8,2),(32,128,32,4,2)]:
        if kind == "replay" and (a,b,k)!=(32,128,64):
            continue
        if kind != "replay" and r == 1:
            continue
        kw = dict(num_warps=r, num_stages=s)
        grid = (n//a, (v+b-1)//b)
        def run():
            if kind == "replay":
                return replay_normalizer[(n//32,32)](x,w,m,z,p,n,v,d,0.,**kw)
            if kind == "forward":
                return forward_kernel[grid](x,w,y,p,q,t,n,v,d,0,a,b,k,0.,**kw)
            return backward_kernel[grid](x,w,y,lse,m,g,dx,None,n,v,d,0,a,b,k,0.,True,False,**kw)
        try:
            kernel = run()
            times = []
            for _ in range(8):
                start, end = torch.cuda.Event(True), torch.cuda.Event(True)
                start.record()
                run()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end))
            print(kind,a,b,k,r,s,kernel.n_regs,kernel.n_spills,round(statistics.median(times),3),flush=True)
        except Exception as e:
            print(kind,a,b,k,r,s,type(e).__name__,str(e)[:110],flush=True)
