import jittor as jt

from .attention import feature


def source(query, key, value, reverse=False):
    template = r"""
    __global__ static void scan_column(@ARGS_DEF) {
        @PRECALC
        const int lane=threadIdx.x;
        const int column=blockIdx.x;
        const int head=blockIdx.y;
        const int batch=blockIdx.z;
        float state=0.f;
        for (int i=0; i<in0_shape1; ++i) {
            const int t=INDEX;
            const float k=@KEY(batch,t,head,lane);
            const float v=@VALUE(batch,t,head,column);
            state=fmaf(k,v,state);
            float sum=state*@QUERY(batch,t,head,lane);
            #pragma unroll
            for (int width=16; width>0; width >>= 1)
                sum+=__shfl_down_sync(0xffffffffu,sum,width);
            if (lane==0) @out(batch,t,head,column)=sum;
        }
    }
    scan_column<<<dim3(32,in0_shape2,in0_shape0),32>>>(@ARGS);
    """
    return (template.replace("INDEX","in0_shape1-1-i" if reverse else "i")
            .replace("QUERY",query).replace("KEY",key).replace("VALUE",value))


def stream(q, k, v):
    return jt.code(q.shape, q.dtype, [q, k, v],
                   cuda_src=source("in0", "in1", "in2"),
                   cuda_grad_src=[source("dout", "in2", "in1"),
                                  source("in2", "dout", "in0", True),
                                  source("in1", "in0", "dout", True)])


def numerator(q, k, v, size, backwards=False):
    b, n, h, _ = q.shape
    chunks = (n + size - 1) // size

    def src(s):
        index = "in0_shape1 - 1 - i" if backwards else "i"
        return s.replace("TILE", str(size)).replace("INDEX", index)

    parts = jt.code((b, chunks, h, 32, 32), q.dtype, [k, v], cuda_src=src(r"""
    __global__ static void reduce_chunk(@ARGS_DEF) {
        @PRECALC
        const int l=threadIdx.x,c=blockIdx.x%32,r=blockIdx.x/32,h=blockIdx.y,b=blockIdx.z;
        float sum=0;
        for (int i=r*TILE;i<(r+1)*TILE && i<in0_shape1;++i){
            int t=INDEX;
            sum=fmaf(@in0(b,t,h,l),@in1(b,t,h,c),sum);
        }
        if (r+1<out_shape1) @out(b,r+1,h,c,l)=sum;
        if (r==0) @out(b,0,h,c,l)=0;
    }
    reduce_chunk<<<dim3(32*out_shape1,in0_shape2,in0_shape0),32>>>(@ARGS);
    """))
    states = parts.cumsum(1)
    return jt.code(q.shape, q.dtype, [q, k, v, states], cuda_src=src(r"""
    __global__ static void inclusive(@ARGS_DEF) {
        @PRECALC
        const int l=threadIdx.x,c=blockIdx.x%32,r=blockIdx.x/32,h=blockIdx.y,b=blockIdx.z;
        float sum=@in3(b,r,h,c,l);
        for (int i=r*TILE;i<(r+1)*TILE && i<in0_shape1;++i){
            int t=INDEX;
            sum=fmaf(@in1(b,t,h,l),@in2(b,t,h,c),sum);
            float a=sum*@in0(b,t,h,l);
            #pragma unroll
            for (int w=16;w>0;w>>=1)a+=__shfl_down_sync(0xffffffffu,a,w);
            if (l==0) @out(b,t,h,c)=a;
        }
    }
    inclusive<<<dim3(32*in3_shape1,in0_shape2,in0_shape0),32>>>(@ARGS);
    """))


class Tiled(jt.Function):
    def __init__(self, size):
        self.size = size

    def execute(self, q, k, v):
        self.saved = (q, k, v)
        return numerator(q, k, v, self.size)

    def grad(self, gy):
        q, k, v = self.saved
        return (numerator(gy, v, k, self.size),
                numerator(v, gy, q, self.size, True),
                numerator(k, q, gy, self.size, True))


def linear(kernel, q, k, v):
    if not jt.flags.use_cuda or len(q.shape) != 4 or q.shape[-1] != 32:
        raise ValueError("Expected CUDA input [batch, length, heads, 32]")
    if any(x.dtype != "float32" or tuple(x.shape) != tuple(q.shape) for x in (q, k, v)):
        raise ValueError("Expected matching FP32 tensors")
    q, k = feature(q), feature(k)
    norm = (q * k.cumsum(1)).sum(-1, keepdims=True) + 1e-6
    if kernel == "stream":
        return stream(q, k, v) / norm
    sizes = {"tile128": 128, "tile512": 512}
    return Tiled(sizes[kernel])(q, k, v) / norm
