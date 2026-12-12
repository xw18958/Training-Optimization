"""Select numerically matched cuBLASLt GEMMs for Qwen training on CUDA 12."""
import ctypes as ct
import json
import statistics
import torch

P, I, U, S, ref = ct.c_void_p, ct.c_int, ct.c_uint64, ct.c_size_t, ct.byref
lt = ct.CDLL("libcublasLt.so.12")
alpha, beta = ct.c_float(1), ct.c_float(0)


class Choice(ct.Structure):
    _fields_ = [("algo", U * 8), ("workspace", S), ("state", I), ("waves", ct.c_float), ("reserved", I * 4)]


def call(name, *args):
    status = getattr(lt, "cublasLt" + name)(*args)
    if status:
        raise RuntimeError((name, status))


class Gemm:
    def __init__(self, m, n, k, trans):
        self.handle, self.desc, self.pref = P(), P(), P()
        self.a, self.b, self.c = P(), P(), P()
        call("Create", ref(self.handle))
        call("MatmulDescCreate", ref(self.desc), 68, 0)
        call("MatmulDescSetAttribute", self.desc, 3, ref(I(int(trans))), S(4))
        ar, ac = (k,n) if trans else (n,k)
        for layout, rows, cols in ((self.a,ar,ac),(self.b,k,m),(self.c,n,m)):
            call("MatrixLayoutCreate", ref(layout), 14, U(rows), U(cols), U(rows))
        call("MatmulPreferenceCreate", ref(self.pref))
        self.choices = (Choice * 32)()
        count = I()
        call("MatmulAlgoGetHeuristic", self.handle, self.desc, self.a, self.b, self.c, self.c,
             self.pref, 32, self.choices, ref(count))
        self.count = count.value
        self.n = n

    def run(self, x, w, out, index):
        call("Matmul", self.handle, self.desc, ref(alpha), P(w.data_ptr()), self.a, P(x.data_ptr()), self.b,
             ref(beta), P(out.data_ptr()), self.c, P(out.data_ptr()), self.c, ref(self.choices[index].algo),
             P(), S(0), P(torch.cuda.current_stream().cuda_stream))

    def close(self):
        for layout in (self.a, self.b, self.c):
            call("MatrixLayoutDestroy", layout)
        call("MatmulPreferenceDestroy", self.pref)
        call("MatmulDescDestroy", self.desc)
        call("Destroy", self.handle)


def time_call(fn, repeats):
    fn()
    a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(repeats):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)/repeats


def tune(m, n, k, trans):
    g = Gemm(m, n, k, trans)
    def rand(r,c):
        return torch.randn((r,c),device="cuda",dtype=torch.bfloat16)
    w = rand(n,k) if trans else rand(k,n)
    x = rand(m,k)
    out = torch.empty((m,n),device="cuda",dtype=torch.bfloat16)
    expected = x.mm(w.t() if trans else w)
    def normal():
        torch.mm(x, w.t() if trans else w, out=out)
    result = {}
    repeats = 4 if max(n,k)>100000 else 16
    time_call(normal,repeats)
    for i in range(g.count):
        if g.choices[i].state or g.choices[i].workspace:
            continue
        def candidate():
            g.run(x,w,out,i)
        candidate()
        if torch.equal(expected,out):
            result[i] = time_call(candidate,repeats)
    best = sorted(result,key=result.get)[:3]
    x.normal_()
    expected = x.mm(w.t() if trans else w)
    for i in best:
        g.run(x,w,out,i)
        if not torch.equal(expected,out):
            del result[i]
            continue
        result[i] = statistics.median(time_call(lambda: g.run(x,w,out,i),repeats) for _ in range(3))
    native = statistics.median(time_call(normal,repeats) for _ in range(3))
    g.close()
    valid = {i:result[i] for i in best if i in result}
    winner = min(valid, key=valid.get, default=None)
    return dict(shape=[m,n,k,trans], default_ms=native, count=g.count, exact_count=len(result),
                best=winner, best_ms=valid.get(winner,native), matched=valid)


if __name__ == "__main__":
    torch.manual_seed(359)
    for m,r,c in [(512,17920,1536),(512,1536,8960),(511,151936,1536),(512,1536,1536),(512,2048,1536)]:
        for args in [(m,r,c,True),(m,c,r,False)]:
            print(json.dumps(tune(*args)),flush=True)
