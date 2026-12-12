"""Diagnostic only. Replay the 339 dense BF16 linear products with preallocated outputs."""
import json
import statistics
import torch

torch.manual_seed(31)
def rand(*shape):
    return torch.randn(*shape,device='cuda',dtype=torch.bfloat16)
def matrices(steps,out,inp):
    return (rand(steps,inp), rand(out,inp), rand(steps,out))

layers=[matrices(512,r,c) for _ in range(28) for r,c in
        [(2048,1536),(1536,1536),(17920,1536),(1536,8960)]]
layers.append(matrices(511,151936,1536))
work=sum(6*x.shape[0]*w.numel() for x,w,dy in layers)
out=rand(max(max(x.numel(),w.numel(),dy.numel()) for x,w,dy in layers))
def products():
    for x,w,dy in layers:
        torch.mm(x,w.t(),out=out[:dy.numel()].view_as(dy))
    for x,w,dy in reversed(layers):
        torch.mm(dy,w,out=out[:x.numel()].view_as(x))
        torch.mm(dy.t(),x,out=out[:w.numel()].view_as(w))

stream=torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    for _ in range(3): products()
graph=torch.cuda.CUDAGraph()
with torch.cuda.graph(graph,stream=stream):
    products()
for _ in range(3): graph.replay()
events=[torch.cuda.Event(enable_timing=True) for _ in range(21)]
events[0].record()
for e in events[1:]:
    graph.replay()
    e.record()
torch.cuda.synchronize()
times=[a.elapsed_time(b) for a,b in zip(events,events[1:])]
print(json.dumps(dict(kind="GEMM-only diagnostic, no optimizer or nonlinear layers",gemms=len(layers)*3,
                      flops=work,ms=times,avg_ms=statistics.mean(times),tflops=work/statistics.mean(times)/1e9)))
