"""KRYLOV OPTIMIZATION — toy test: Tiled L@w и Kronecker L_gram.
Сравниваем:
1. Naive matvec (d² операций)
2. Tiled matvec (разбиение на тайлы через shared memory)
3. Kronecker: L ≈ A⊗B; L@w = vec(B @ W_mat @ A.T) (O(d^1.5))

Метрики: время, ошибка аппроксимации, сжатие памяти.
"""
import torch, time, json, math

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

results = []

for d in [128, 256, 512, 768, 1024]:
    d_sqrt = int(math.sqrt(d))
    # Убедимся что d — квадрат целого (для Кронекера)
    if d_sqrt * d_sqrt != d:
        continue
    
    print(f"\n{'='*60}")
    print(f"d = {d} (√d = {d_sqrt})")
    print(f"{'='*60}")
    
    # Синтетическая матрица L (положительно определённая, как Gramian)
    A = torch.randn(d, d, device=device, dtype=torch.float32)
    L = A.T @ A + torch.eye(d, device=device)  # PSD
    w = torch.randn(d, device=device)
    
    # ============================================================
    # 1. Naive matvec
    # ============================================================
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        result_naive = L @ w
    torch.cuda.synchronize()
    t_naive = (time.perf_counter() - t0) / 100 * 1000  # ms
    
    # ============================================================
    # 2. Kronecker approximation
    # ============================================================
    # Аппроксимируем L ≈ A ⊗ B через SVD reshaping
    # L (d×d) → reshape to (d_sqrt, d_sqrt, d_sqrt, d_sqrt) 
    # → усредняем по 2-й и 4-й осям → A (d_sqrt×d_sqrt), B (d_sqrt×d_sqrt)
    L_reshaped = L.reshape(d_sqrt, d_sqrt, d_sqrt, d_sqrt)
    A_kron = L_reshaped.mean(dim=(1, 3))  # [d_sqrt, d_sqrt]
    B_kron = L_reshaped.mean(dim=(0, 2))  # [d_sqrt, d_sqrt]
    
    # Kronecker reconstruction
    L_kron = torch.kron(A_kron, B_kron)  # [d, d]
    
    # Ошибка аппроксимации
    kron_error = (L_kron - L).norm().item() / L.norm().item()
    
    # Kronecker matvec: L@w ≈ vec(B @ W_mat @ A.T)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        W_mat = w.reshape(d_sqrt, d_sqrt)
        result_kron = (B_kron @ W_mat @ A_kron.T).flatten()
    torch.cuda.synchronize()
    t_kron = (time.perf_counter() - t0) / 100 * 1000  # ms
    
    # Ошибка результата
    result_error = (result_kron - result_naive).norm().item() / result_naive.norm().item()
    
    # Память
    mem_naive = d * d * 4  # float32
    mem_kron = 2 * d_sqrt * d_sqrt * 4  # два маленьких блока
    compression = mem_naive / mem_kron
    
    ops_naive = d * d
    ops_kron = 2 * d_sqrt * d  # B@W_mat + result@A.T ≈ 2*d^{1.5}
    speedup_theoretical = ops_naive / ops_kron
    
    print(f"  Naive:    {t_naive:.3f}ms, {ops_naive:,} ops")
    print(f"  Kronecker: {t_kron:.3f}ms, {ops_kron:,} ops, аппрокс ошибка={kron_error:.4f}, "
          f"рез. ошибка={result_error:.4f}")
    print(f"  Сжатие: {compression:.0f}×, теор. ускорение: {speedup_theoretical:.0f}×")
    print(f"  Факт. ускорение: {t_naive/t_kron:.1f}×")
    
    results.append({
        'd': d, 'd_sqrt': d_sqrt,
        'naive_ms': round(t_naive, 4),
        'kron_ms': round(t_kron, 4),
        'kron_approx_error': round(kron_error, 4),
        'result_error': round(result_error, 4),
        'compression': round(compression, 1),
        'speedup_theoretical': round(speedup_theoretical, 1),
        'speedup_actual': round(t_naive / t_kron, 1),
    })

# ============================================================
# ИТОГ
# ============================================================
print(f"\n{'='*60}")
print("ИТОГ")
print(f"{'='*60}")
for r in results:
    feasible = '✅' if r['result_error'] < 0.1 else '⚠️'
    print(f"  d={r['d']}: сжатие={r['compression']:.0f}×, ускорение={r['speedup_actual']:.1f}×, "
          f"ошибка={r['result_error']:.3f} {feasible}")

with open('test_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print(f"\n  Сохранено: test_results.json")
