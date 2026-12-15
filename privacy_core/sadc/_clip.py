import math, time
CLIP_SCHEMA = 'float64-observed-norm-guard-v1'
PROJECTION_SCHEMA = 'seeded-full-orthogonal-prefix-v1'

def require(ok, message):
    if not ok:
        raise ValueError(message)

def float64_l2(tensors):
    import torch
    values = list(tensors)
    if not values:
        return 0.0
    squares = []
    for value in values:
        require(torch.is_tensor(value) and value.is_floating_point(), 'Clip requires floating tensors')
        squares.append(value.detach().double().square().sum())
    require(len({str(v.device) for v in squares}) == 1, 'Clip tensors must share device')
    norm = float(torch.sqrt(torch.stack(squares).sum()).item())
    require(math.isfinite(norm), 'Nonfinite reliable delta norm')
    return norm

def clip_prepared_in_place(delta_dict, S):
    """Reuse the existing actual-norm diagnostic for the checked clipped result."""
    import torch
    start = time.perf_counter()
    S = float(S)
    require(math.isfinite(S) and S > 0, 'Positive finite clipping S required')
    values = list(delta_dict.values())
    raw = float64_l2(values)
    initial = min(1.0, S / (raw + 1e-06))
    ratio = initial
    with torch.no_grad():
        for value in values:
            value.mul_(initial)
        actual = float64_l2(values)
        first_actual = actual
        corrections = []
        max_epsilon = max((torch.finfo(v.dtype).eps for v in values), default=torch.finfo(torch.float32).eps)
        require(8.0 * max_epsilon < 1.0, 'Unsupported tensor precision for clip guard')
        for _ in range(3):
            if actual <= S:
                break
            factor = S / actual * (1.0 - 8.0 * max_epsilon)
            require(0.0 < factor < 1.0 and math.isfinite(factor), 'Invalid numerical clip correction')
            before = actual
            for value in values:
                value.mul_(factor)
            ratio *= factor
            actual = float64_l2(values)
            corrections.append(dict(before_norm=before, factor=factor, after_norm=actual))
    require(actual <= S, 'Observed float64 clipped norm still exceeds S after bounded guard')
    return dict(schema=CLIP_SCHEMA, reliable_raw_norm=raw, initial_clip_ratio=initial, clip_ratio=ratio, clipped_norm_formula=raw * ratio, first_actual_clipped_norm=first_actual, actual_clipped_norm=actual, correction_steps=corrections, correction_count=len(corrections), maximum_tensor_epsilon=float(max_epsilon), observed_norm_leq_S=True, parameter_numel=sum((v.numel() for v in values)), tensor_dtypes=sorted({str(v.dtype) for v in values}), norm_accumulation_dtype='torch.float64', wall_seconds=time.perf_counter() - start, formal_real_norm_or_DP_guarantee=False)

def make_nested_projection_getter(config):
    """Both native compressor and decompressor receive this exact function."""
    import torch
    full_cpu = {}
    transferred = {}
    stats = dict(schema=PROJECTION_SCHEMA, full_basis_builds=0, full_basis_build_seconds=0.0, device_copy_seconds=0.0, global_RNG_draws=0)

    def get_cs_matrix(dim_m, dim_n):
        require(type(dim_m) is int and type(dim_n) is int and (1 <= dim_m <= dim_n), 'Projection requires integer 1<=m<=n')
        threads = torch.get_num_threads()
        key = (dim_n, threads)
        if key not in full_cpu:
            start = time.perf_counter()
            generator = torch.Generator(device='cpu')
            generator.manual_seed(2024 + dim_n * 9173)
            gaussian = torch.randn(dim_n, dim_n, generator=generator, dtype=torch.float32, device='cpu')
            q, _ = torch.linalg.qr(gaussian, mode='reduced')
            full_cpu[key] = q.transpose(0, 1).contiguous()
            stats['full_basis_builds'] += 1
            stats['full_basis_build_seconds'] += time.perf_counter() - start
        device = torch.device(config['device'])
        copy_key = (key, str(device))
        if copy_key not in transferred:
            start = time.perf_counter()
            transferred[copy_key] = full_cpu[key].to(device=device)
            stats['device_copy_seconds'] += time.perf_counter() - start
        return transferred[copy_key][:dim_m]
    get_cs_matrix.geometry_stats = stats
    get_cs_matrix.geometry_full_cpu_cache = full_cpu
    return get_cs_matrix
