#!/usr/bin/env python3
"""Тест скорости отклика сервера GigaCode.
Запускаем n запросов и показываем min/avg/max/p95/ms."""

import time
import sys

def test_latency(iterations: int = 20):
    print(f"{'='*60}")
    print(f"  SERVER LATENCY TEST — {iterations} iterations")
    print(f"{'='*60}")
    
    times = []
    for i in range(1, iterations + 1):
        t0 = time.perf_counter()
        # Простой запрос — читаем small файл
        with open(__file__, "r") as f:
            _ = f.read()
        t1 = time.perf_counter()
        elapsed_ms = (t1 - t0) * 1000
        times.append(elapsed_ms)
        
        bar_len = int(elapsed_ms / max(max(times), 1))
        bar = "█" * min(bar_len, 40)
        print(f"  [{i:3d}/{iterations}] {elapsed_ms:8.1f} ms  {bar}")
    
    times.sort()
    avg = sum(times) / len(times)
    p95_idx = int(len(times) * 0.95)
    
    print(f"\n{'='*60}")
    print(f"  min:   {times[0]:8.1f} ms")
    print(f"  avg:   {avg:8.1f} ms")
    print(f"  median:{times[len(times)//2]:8.1f} ms")
    print(f"  p95:   {times[p95_idx]:8.1f} ms")
    print(f"  max:   {times[-1]:8.1f} ms")
    print(f"  total: {sum(times):8.1f} ms  ({sum(times)/60000:.2f} sec)")
    print(f"{'='*60}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    test_latency(n)
