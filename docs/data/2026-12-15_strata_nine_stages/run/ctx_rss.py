# Host memory of one bare CUDA primary context per GPU (VmRSS after each), driver as installed.
import ctypes
cuda = ctypes.CDLL("libcuda.so.1")
def rss():
    return int([l for l in open("/proc/self/status") if l.startswith("VmRSS")][0].split()[1]) // 1024
assert cuda.cuInit(0) == 0
n = ctypes.c_int(); cuda.cuDeviceGetCount(ctypes.byref(n))
print(f"after cuInit: VmRSS {rss()} MiB")
for i in range(n.value):
    dev = ctypes.c_int(); cuda.cuDeviceGet(ctypes.byref(dev), i)
    ctx = ctypes.c_void_p(); assert cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) == 0
    cuda.cuCtxSetCurrent(ctx)
    p = ctypes.c_void_p(); cuda.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(1 << 20))
    print(f"after context {i}: VmRSS {rss()} MiB")
