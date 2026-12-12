"""GPU-only tensor scaling, FP8 GEMMs, and microbenchmarks for packed Qwen."""
import json
import statistics

import torch
import triton
import triton.language as tl

E4, E5 = torch.float8_e4m3fn, torch.float8_e5m2


@triton.jit
def _partials(x, tmp, N:tl.constexpr, B:tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(x + idx, idx < N, 0.).to(tl.float32)
    tl.store(tmp + tl.program_id(0), tl.max(tl.abs(v), 0))


@triton.jit
def _cast(x, scale, out, N:tl.constexpr, LIMIT:tl.constexpr, B:tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(x + idx, idx < N, 0.).to(tl.float32)
    z = v / tl.load(scale)
    tl.store(out + idx, tl.maximum(tl.minimum(z, LIMIT), -LIMIT), idx < N)


@triton.jit
def _cast_t(x, scale, out, transposed, M:tl.constexpr,N:tl.constexpr, LIMIT:tl.constexpr,
            BOTH:tl.constexpr, B:tl.constexpr):
    row = tl.program_id(0)*B + tl.arange(0,B)
    col = tl.program_id(1)*B + tl.arange(0,B)
    src = row[:,None]*N + col[None,:]
    mask = (row[:,None]<M) & (col[None,:]<N)
    v = tl.load(x+src,mask,0.).to(tl.float32)/tl.load(scale)
    q = tl.maximum(tl.minimum(v,LIMIT),-LIMIT).to(transposed.dtype.element_ty)
    if BOTH:
        tl.store(out+src,q,mask)
    dst = col[:,None]*M + row[None,:]
    tl.store(transposed+dst,tl.trans(q),tl.trans(mask))


def scale_for(x, dtype=E4):
    assert x.is_contiguous()
    tmp = x.new_empty((triton.cdiv(x.numel(),4096),), dtype=torch.float32)
    _partials[(tmp.numel(),)](x,tmp,x.numel(),4096)
    return tmp.amax().clamp_min_(1.e-12).div_(torch.finfo(dtype).max)


def quant(x, dtype=E4, layout="normal", scale=None):
    assert x.is_contiguous() and x.ndim==2
    scale = scale_for(x,dtype) if scale is None else scale
    limit = torch.finfo(dtype).max
    out = torch.empty_like(x,dtype=dtype) if layout != "transpose" else None
    transposed = None
    if layout == "normal":
        _cast[(triton.cdiv(x.numel(),4096),)](x,scale,out,x.numel(),limit,4096)
    else:
        m,n = x.shape
        transposed = x.new_empty((n,m),dtype=dtype)
        _cast_t[(triton.cdiv(m,64),triton.cdiv(n,64))](x,scale,out,transposed,m,n,limit,layout=="both",64)
    return out,transposed,scale


def mm(x, wt, sx, sw):
    return torch._scaled_mm(x,wt.T,sx,sw,out_dtype=torch.bfloat16,use_fast_accum=False)


@triton.jit
def _dot(a,b,sx,sw,out,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
         BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    rows=tl.program_id(0)*BM+tl.arange(0,BM)
    cols=tl.program_id(1)*BN+tl.arange(0,BN)
    acc=tl.full((BM,BN),0.,tl.float32)
    for t in range(tl.cdiv(K,BK)):
        k=t*BK+tl.arange(0,BK)
        l=tl.load(a+rows[:,None]*K+k[None,:],(rows[:,None]<M)&(k[None,:]<K),0.)
        r=tl.load(b+cols[None,:]*K+k[:,None],(cols[None,:]<N)&(k[:,None]<K),0.)
        acc=tl.dot(l,r,acc,max_num_imprecise_acc=0)
    tl.store(out+rows[:,None]*N+cols[None,:],acc*(tl.load(sx)*tl.load(sw)),(rows[:,None]<M)&(cols[None,:]<N))


def bench(fn, repeats=20):
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            fn()
    stream.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        y=fn()
    graph.replay()
    times=[]
    for _ in range(3):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(repeats):
            graph.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b)/repeats)
    return statistics.median(times)


def error(a,b):
    a,b=a.float().flatten(),b.float().flatten()
    return dict(cos=float(torch.nn.functional.cosine_similarity(a,b,dim=0)),
                rel_l2=float((a-b).norm()/b.norm().clamp_min(1.e-15)))


def one(r,c,n,op,dt):
    def rand(m,k):
        return torch.randn((m,k),device="cuda",dtype=torch.bfloat16)*0.02
    dy,x,w=rand(n,r),rand(n,c),rand(r,c)
    a,b,ta,tb={"fw":(x,w,False,False),"dx":(dy,w,False,True),"dw":(dy,x,True,True)}[op]
    def ref():
        return (a.T if ta else a).mm(b if tb else b.T)
    def pack():
        l,lt,s=quant(a,dt,"transpose" if ta else "normal")
        q,qt,t=quant(b,E4,"transpose" if tb else "normal")
        return lt if ta else l,qt if tb else q,s,t
    qa,qb,s,t=pack()
    m,k=qa.shape
    p=qb.shape[0]
    row=dict(op=op,shape=[n,r,c],dtype=str(dt),bf16_ms=bench(ref))
    target=ref()
    out=torch.empty_like(target)
    def triton_call():
        return _dot[(triton.cdiv(m,64),triton.cdiv(p,128))](qa,qb,s,t,out,m,p,k,64,128,64,num_stages=3)
    try:
        kernel=triton_call()
        row["mma"] = next((line.strip() for line in kernel.asm["ptx"].splitlines() if "mma.sync" in line),"no mma")
        row["triton_ms"]=bench(triton_call)
        row["triton_error"]=error(out,target)
    except Exception as e:
        row["triton_error_message"]=str(e)[-500:]
    try:
        row["scaled_mm_ms"]=bench(lambda:mm(qa,qb,s,t))
        row["with_cast_ms"]=bench(lambda:mm(*pack()))
        y=mm(qa,qb,s,t)
        row.update(error(y,target))
        row["scaled_tflops"]=2*m*p*k/row["scaled_mm_ms"]/1e9
        row["zero_fraction"]=float((qa.view(torch.uint8).bitwise_and(127)==0).float().mean())
        row["at_limit_fraction"]=float((qa.view(torch.uint8).bitwise_and(127)==(126 if dt==E4 else 123)).float().mean())
        row["cast_input_mib"]=(qa.numel()+qb.numel())/2**20
        if r==17920 and op=="fw":
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                mm(qa,qb,s,t)
                torch.cuda.synchronize()
            row["kernels"]=[ev.key for ev in prof.key_averages()][:8]
    except Exception as e:
        row["error"]=str(e)[:400]
    return row


def micro():
    torch.manual_seed(542)
    for r,c,n in [(17920,1536,512),(1536,8960,512),(2048,1536,512),(1536,1536,512),(151936,1536,512)]:
        for op,dt in [("fw",E4),("dx",E5),("dw",E5),("dx",E4),("dw",E4)]:
            print(json.dumps(one(r,c,n,op,dt)),flush=True)


if __name__=="__main__":
    micro()
