#!/usr/bin/env python3
"""Example: Benchmark GPU performance."""

import time, torch, numpy as np

def run_bench(device="cuda:0", dtype=torch.float16, sizes=[1024, 2048, 4096]):
    for s in sizes:
        a = torch.randn(s, s, dtype=dtype, device=device)
        b = torch.randn(s, s, dtype=dtype, device=device)
        for _ in range(10): torch.mm(a, b)
        torch.cuda.synchronize()
        times = []
        for _ in range(200):
            t0 = time.perf_counter()
            torch.mm(a, b)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        arr = np.array(times)
        tflops = 2 * s**3 / (arr.mean() / 1000) / 1e12
        print(f"matmul_{s}: {arr.mean():.3f}ms | {tflops:.1f} TFLOPS")

if __name__ == "__main__":
    run_bench()
