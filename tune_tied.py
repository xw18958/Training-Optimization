"""Microbenchmark vocabulary tiling with matched tensor layouts using disposable state."""
import torch
from fused_grad_adam import _weight_gradient_adam

r, c = 151936, 1536
torch.manual_seed(42)
def buf(shape, dtype=torch.bfloat16):
    return torch.zeros(shape, dtype=dtype, device="cuda")

x = torch.randn((511, c), device="cuda", dtype=torch.bfloat16)
dy = torch.randn((511, r), device="cuda", dtype=torch.bfloat16).mul_(0.001)
w = buf((r,c))
m = buf((r,c),torch.int8)
v = buf((r,c),torch.uint8)
s1 = buf((r,c//32), torch.float16)
s2 = torch.zeros_like(s1)
step = buf((), torch.int64).fill_(3)
mapping = buf((r,), torch.int32).fill_(-1)
mapping[::300] = torch.arange(mapping[::300].numel(), device="cuda", dtype=torch.int32)
values = buf((512,c))
for bm,bn,bk,stages,group in [(64,64,64,4,g) for g in (0,1,4,8,16,32)]+[(64,64,32,3,4),(64,64,64,3,4),(128,32,32,3,4),(64,128,32,3,4),(128,64,32,3,4)]:
    def run():
        grid = (r//bm * (c//bn),) if group else (r//bm,c//bn)
        _weight_gradient_adam[grid](dy,x,w,m,s1,v,s2,step,r,c,511,1e-5,0.9,0.999,1e-8,bm,bn,bk,group,
                                    mapping,values,None,0.9,0.999,1e-5,1e-8,0.,num_stages=stages)
    run()
    a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(8):
        run()
    b.record()
    b.synchronize()
    print(bm,bn,bk,stages,group,a.elapsed_time(b)/8)
