"""Check cache locality and pipeline depth on the four training projections."""
import json
import torch
from fused_grad_adam import _weight_gradient_adam
torch.manual_seed(42)
for r,c in [(17920,1536),(1536,8960),(2048,1536),(1536,1536)]:
    def buf(shape, dtype=torch.bfloat16):
        return torch.zeros(shape,dtype=dtype,device="cuda")
    x = torch.randn((512,c),device="cuda",dtype=torch.bfloat16)
    dy = torch.randn((512,r),device="cuda",dtype=torch.bfloat16).mul_(0.001)
    w,m,v = buf((r,c)),buf((r,c),torch.int8),buf((r,c),torch.uint8)
    s1,s2 = (buf((r,c//32),torch.float16) for _ in range(2))
    step = buf((),torch.int64).fill_(3)
    attention = max(r,c) <= 2048
    extra = (None,None,None,0.9,0.999,1e-5,1e-8,0.) if attention else ()
    vals = []
    original = (64,4,0) if r>c or attention else (32,3,0)
    for bk,stages,group in dict.fromkeys([original]+[(k,s,g) for k,s in [(64,3),(64,4),(32,3)] for g in (0,1,4,16)]):
        def run():
            grid = (r//64*(c//64),) if group else (r//64,c//64)
            _weight_gradient_adam[grid](dy,x,w,m,s1,v,s2,step,r,c,512,1e-5,0.9,0.999,1e-8,
                                        64,64,bk,group,*extra,num_stages=stages)
        run()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            for _ in range(10): run()
        graph.replay()
        a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        for _ in range(3): graph.replay()
        b.record()
        b.synchronize()
        vals.append((a.elapsed_time(b)/30,[bk,stages,group]))
    print(json.dumps(dict(shape=[r,c],original=vals[0],ranked=sorted(vals))),flush=True)
