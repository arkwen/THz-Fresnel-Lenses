"""Оптимизация 4-уровневой линзы из полипропилена на lambda = 141 мкм под ЧПУ.

Параметры материала из статьи: n = 1.49, kappa = 0.6e-3 (полипропилен в ТГц).
Длина волны: lambda = 0.141 мм (141 мкм).
Ограничения ЧПУ: шаг по X, Y, Z = 0.01 мм, минимальная ширина ступени >= 0.60 мм
(диаметр инструмента 0.60 мм, радиус скругления внутренних углов 0.30 мм).
"""
from __future__ import annotations

import math
import struct
from pathlib import Path
import numpy as np

# ============================ ПАРАМЕТРЫ ============================
WAVELENGTH_UM = 141.0         # длина волны, мкм
LAM = WAVELENGTH_UM * 1e-3    # длина волны, мм (0.141 мм)
K0 = 2.0 * math.pi / LAM

N_REF = 1.49                  # показатель преломления ПП (из статьи)
KAPPA_ABS = 0.6e-3            # мнимая часть n (из статьи)
NUM_LEVELS = 4                # 4 уровня квантования (шаг pi/2 по фазе / lambda/4 по пути)

F_MM = 10.0                   # фокусное расстояние (в статье f = 10 мм; можно менять)
R_MAX_MM = 5.0                # радиус апертуры (в статье D = 10 мм -> R = 5 мм)
T_BASE_MM = 1.00              # базовая минимальная толщина, мм

GRID_STEP_MM = 0.01           # шаг по X, Y, Z, мм
TOOL_DIAM_MM = 0.60           # диаметр инструмента (сверло/фреза), мм
APPLY_FILLET = True           # скругление внутренних углов радиусом TOOL_DIAM_MM/2

STL_PHI_SEGMENTS = 360
OUT_DIR = Path("thz_141um_hyperbolic_4lvl_cnc")
RUN_FOCUS_CHECK = True
# ===================================================================

n = float(N_REF)
r_tool = 0.5 * TOOL_DIAM_MM
dz = GRID_STEP_MM


def q_grid(val: np.ndarray | float) -> np.ndarray:
    """Квантование координат/высот с шагом GRID_STEP_MM (0.01 мм)."""
    return np.round(np.asarray(val, dtype=float) / dz) * dz


def target_optical_path_excess(r: np.ndarray | float) -> np.ndarray:
    """Целевая разность оптического пути относительно оси r=0 для фокусировки в F_MM.

    Для гиперболического профиля из статьи:
    h(r) = h0 + [f*(n-1) - sqrt(f^2*(n-1)^2 + r^2*(n^2-1))] / (n^2 - 1).
    В параксиально-гиперболическом приближении к фокусу F_MM на оси:
    изменение оптического пути до фокуса вдоль радиуса r равно sqrt(F^2 + r^2) - F.
    """
    r_arr = np.asarray(r, dtype=float)
    return np.sqrt(F_MM * F_MM + r_arr * r_arr) - F_MM


def hyperbolic_sag_from_paper(r: np.ndarray | float, f: float = F_MM) -> np.ndarray:
    """Профиль прогиба h(r) - h(0) по формуле (1) из статьи для показателя n."""
    r_arr = np.asarray(r, dtype=float)
    num = f * (n - 1.0) - np.sqrt((f * (n - 1.0)) ** 2 + r_arr * r_arr * (n * n - 1.0))
    h_r = num / (n * n - 1.0)
    return h_r - h_r[0] if isinstance(r, np.ndarray) and r.ndim > 0 else float(h_r)


def unoptimized_4level_profile(r_centers: np.ndarray):
    """Базовый 4-уровневый квантованный профиль без оптимизации ширины ступеней."""
    # Оптический ход по толщине пластины t(r) меняется как (n - 1) * t(r).
    # Чтобы компенсировать задержку в воздухе sqrt(F^2 + r^2) - F,
    # квантуем остаток по модулю LAM на NUM_LEVELS уровней.
    d_opt = target_optical_path_excess(r_centers)
    phase_frac = np.mod(d_opt / LAM, 1.0)
    level_idx = np.floor(phase_frac * NUM_LEVELS).astype(int)
    level_idx = np.clip(level_idx, 0, NUM_LEVELS - 1)

    # Шаг толщины между соседними уровнями: delta_t = LAM / ((n - 1) * NUM_LEVELS)
    dt_level = LAM / ((n - 1.0) * NUM_LEVELS)
    t_unopt = q_grid(T_BASE_MM + level_idx * dt_level)
    return t_unopt, level_idx


def optimize_4level_dp(r_edges: np.ndarray):
    """Оптимизация разбиения на ступени (>= TOOL_DIAM_MM) и 4 уровня методом ДП.

    r_edges имеет длину N + 1 (шаг dr = GRID_STEP_MM = 0.01 мм).
    Возвращает массив толщин t_opt длины N, индексы уровней и список сегментов.
    """
    n_cells = len(r_edges) - 1
    min_cells = max(1, int(math.ceil((TOOL_DIAM_MM - 1e-12) / GRID_STEP_MM)))

    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])
    dr_vec = np.diff(r_edges)
    # Площадной вес кольца ~ 2*pi*r*dr (нормируем)
    weights = np.maximum(r_mid, 0.5 * GRID_STEP_MM) * dr_vec

    # Целевая фаза в радианах (mod 2*pi) для фокусировки:
    # phi_target(r) = k0 * (sqrt(F^2 + r^2) - F)
    target_d_opt = target_optical_path_excess(r_mid)
    target_phase = np.mod(K0 * target_d_opt, 2.0 * math.pi)

    dt_level = LAM / ((n - 1.0) * NUM_LEVELS)
    level_heights = q_grid(T_BASE_MM + np.arange(NUM_LEVELS) * dt_level)
    # Фазовый вклад толщины t в оптическом пути: k0 * (n - 1) * t (mod 2*pi)
    level_phases = np.mod(K0 * (n - 1.0) * level_heights, 2.0 * math.pi)

    # Предвычислим стоимость каждого уровня q на каждой элементарной ячейке i:
    # круговая разность фаз в [-pi, pi]
    cell_level_cost = np.zeros((n_cells, NUM_LEVELS), dtype=float)
    for q in range(NUM_LEVELS):
        dphi = np.angle(np.exp(1j * (level_phases[q] - target_phase)))
        cell_level_cost[:, q] = weights * (dphi ** 2)

    # Префиксные суммы стоимости для быстрого расчёта стоимости сегмента [i, j)
    prefix_cost = np.vstack([np.zeros((1, NUM_LEVELS)), np.cumsum(cell_level_cost, axis=0)])

    # dp[j] = минимальная суммарная стоимость для префикса из j ячеек (0..j)
    inf = 1e30
    dp = np.full(n_cells + 1, inf, dtype=float)
    parent_i = np.full(n_cells + 1, -1, dtype=int)
    parent_q = np.full(n_cells + 1, -1, dtype=int)
    dp[0] = 0.0

    # Ограничение на длину окна поиска назад ускоряет ДП без потери точности
    # для разумных размеров сегментов; при малом R можно проверять всех j.
    for j in range(1, n_cells + 1):
        # Если оставшийся хвост короче min_cells, разрешаем дотянуть до края,
        # но штрафуем нарушение технологического допуска
        i_min_valid = 0 if j >= min_cells else 0
        for i in range(i_min_valid, j):
            seg_len_cells = j - i
            if dp[i] >= inf * 0.5:
                continue
            seg_costs = prefix_cost[j] - prefix_cost[i]
            best_q = int(np.argmin(seg_costs))
            seg_err = float(seg_costs[best_q])

            penalty = 0.0
            if seg_len_cells < min_cells and j < n_cells:
                # Сильный штраф за внутреннюю ступень короче TOOL_DIAM_MM
                penalty = 1e6 * (min_cells - seg_len_cells) ** 2
            elif seg_len_cells < min_cells and j == n_cells:
                # Мягкий штраф только для самого внешнего краевого остатка
                penalty = 50.0 * (min_cells - seg_len_cells) ** 2

            cand = dp[i] + seg_err + penalty
            if cand < dp[j]:
                dp[j] = cand
                parent_i[j] = i
                parent_q[j] = best_q

    # Восстановление сегментов с конца
    segments = []
    curr = n_cells
    while curr > 0:
        prev = int(parent_i[curr])
        q_opt = int(parent_q[curr])
        if prev < 0:
            prev = 0
            q_opt = 0
        segments.append((prev, curr, q_opt))
        curr = prev
    segments.reverse()

    t_opt = np.zeros(n_cells, dtype=float)
    q_opt_arr = np.zeros(n_cells, dtype=int)
    seg_info = []
    for i0, i1, q_opt in segments:
        z_val = float(level_heights[q_opt])
        t_opt[i0:i1] = z_val
        q_opt_arr[i0:i1] = q_opt
        r_a, r_b = float(r_edges[i0]), float(r_edges[i1])
        seg_info.append((r_a, r_b, r_b - r_a, q_opt, z_val))

    return t_opt, q_opt_arr, seg_info


def apply_cnc_tool_fillet(r_centers: np.ndarray, t_profile: np.ndarray) -> np.ndarray:
    """Учёт скругления внутренних углов цилиндрическим инструментом радиуса r_tool."""
    if not APPLY_FILLET or r_tool <= 0.0 or len(r_centers) < 2:
        return q_grid(t_profile)

    t_out = t_profile.copy()
    for i in range(1, len(r_centers)):
        if t_profile[i] > t_profile[i - 1] + 1e-9:
            r_corner = r_centers[i]
            z_bot = t_profile[i - 1]
            z_top = t_profile[i]

            mask_l = (r_centers <= r_corner) & (r_centers >= r_corner - r_tool)
            dr_l = np.clip(r_corner - r_centers[mask_l], 0.0, r_tool)
            z_arc_l = z_bot + (r_tool - np.sqrt(np.maximum(0.0, r_tool * r_tool - dr_l * dr_l)))
            t_out[mask_l] = np.minimum(t_out[mask_l], np.maximum(z_bot, z_arc_l))

            mask_r = (r_centers >= r_corner) & (r_centers <= r_corner + r_tool)
            dr_r = np.clip(r_centers[mask_r] - r_corner, 0.0, r_tool)
            z_arc_r = z_top - (r_tool - np.sqrt(np.maximum(0.0, r_tool * r_tool - dr_r * dr_r)))
            t_out[mask_r] = np.minimum(t_out[mask_r], z_arc_r)

    return q_grid(t_out)


def phase_rmse_rad(r_centers: np.ndarray, t_profile: np.ndarray) -> float:
    """Взвешенная по площади среднеквадратичная фазовая ошибка (рад)."""
    r_mid = np.asarray(r_centers, dtype=float)
    w = np.maximum(r_mid, 0.5 * GRID_STEP_MM)
    target_phi = np.mod(K0 * target_optical_path_excess(r_mid), 2.0 * math.pi)
    actual_phi = np.mod(K0 * (n - 1.0) * np.asarray(t_profile, dtype=float), 2.0 * math.pi)
    dphi = np.angle(np.exp(1j * (actual_phi - target_phi)))
    return float(np.sqrt(np.sum(w * (dphi ** 2)) / np.sum(w)))


def write_revolved_stl(path: Path, rs: np.ndarray, ts: np.ndarray, R: float, nphi: int):
    """Тело вращения профиля (r, z); замкнутая треугольная сетка."""
    phi = 2.0 * np.pi * np.arange(nphi) / nphi
    cp, sp = np.cos(phi), np.sin(phi)
    nxt = (np.arange(nphi) + 1) % nphi
    poly = [(0.0, 0.0), (R, 0.0)] + list(zip(rs[::-1].tolist(), ts[::-1].tolist()))

    def ring(r, z):
        return np.column_stack((r * cp, r * sp, np.full(nphi, z)))

    chunks = []
    prev = ring(*poly[0])
    for (r2, z2) in poly[1:]:
        cur = ring(r2, z2)
        chunks.append(np.stack((prev, cur, cur[nxt]), axis=1))
        chunks.append(np.stack((prev, cur[nxt], prev[nxt]), axis=1))
        prev = cur

    T = np.concatenate(chunks)
    cr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    T = T[np.linalg.norm(cr, axis=1) > 1e-12]
    vol = float(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6.0)
    if vol < 0.0:
        T = T[:, [0, 2, 1], :]
        vol = -vol

    cr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    normals = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-15)

    dt = np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    out = np.zeros(len(T), dtype=dt)
    out["normal"], out["v"] = normals, T
    with path.open("wb") as f:
        f.write(b"THz 141um PP 4-lvl CNC Fresnel lens".ljust(80, b"\0"))
        f.write(struct.pack("<I", len(T)))
        f.write(out.tobytes())
    return len(T), vol


def check_focus_scalar(rs: np.ndarray, ts: np.ndarray, R: float):
    """Скалярная оценка интенсивности вблизи F_MM по формуле Рэлея — Зоммерфельда."""
    ztop = float(np.max(ts))
    nr = max(200, int(round(R / 0.02)))
    dr = R / nr
    r = (np.arange(nr) + 0.5) * dr
    t = np.interp(r, rs, ts)
    w = r * dr

    def inten(rho: float, z: float, nphi: int = 36) -> float:
        phi = np.array([0.5 * np.pi]) if rho == 0.0 else (np.arange(nphi) + 0.5) * np.pi / nphi
        dz = (z - t)[:, None]
        rr = np.sqrt(dz ** 2 + r[:, None] ** 2 + rho ** 2 - 2.0 * r[:, None] * rho * np.cos(phi)[None, :])
        u = np.exp(1j * K0 * ((n - 1.0) * t[:, None] + rr)) / rr * (dz / rr)
        return float(abs(np.sum(w * u.mean(axis=1))) ** 2)

    zs = ztop + np.linspace(0.5 * F_MM, 1.5 * F_MM, 101)
    ia = np.array([inten(0.0, float(z)) for z in zs])
    zpk = float(zs[int(np.argmax(ia))])
    ia /= max(float(ia.max()), 1e-30)

    rho = np.linspace(0.0, max(2.0, 0.5 * F_MM), 61)
    ir = np.array([inten(float(q), zpk) for q in rho])
    ir /= max(float(ir.max()), 1e-30)
    return zpk - ztop, zs - ztop, ia, rho, ir


def save_diagnostics(
    r_mid: np.ndarray,
    t_unopt: np.ndarray,
    t_opt_raw: np.ndarray,
    t_opt_cnc: np.ndarray,
    seg_info,
    focus_data,
    R: float,
):
    """Сохраняет 4-панельную диагностическую фигуру."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не найден — графики пропущены.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.subplots_adjust(hspace=0.34, wspace=0.26)

    # 1. Сравнение профилей толщины
    ax = axes[0, 0]
    ax.step(r_mid, t_unopt, where="mid", ls="--", lw=1.1, alpha=0.75, label="4-ур. без оптимизации")
    ax.step(r_mid, t_opt_raw, where="mid", lw=1.4, label="После ДП (>= 0.6 мм)")
    ax.plot(r_mid, t_opt_cnc, lw=1.5, label=f"После скругления r={r_tool:.2f} мм")
    ax.set_title(f"Радиальный профиль толщины (lambda={WAVELENGTH_UM:g} мкм)")
    ax.set_xlabel("r, мм")
    ax.set_ylabel("Толщина z, мм")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # 2. Ширина ступеней после ДП vs порог 0.6 мм
    ax = axes[0, 1]
    if seg_info:
        idx = np.arange(1, len(seg_info) + 1)
        widths = np.array([s[2] for s in seg_info], dtype=float)
        cols = ["#d62728" if w < TOOL_DIAM_MM - 1e-9 else "#2ca02c" for w in widths]
        ax.bar(idx, widths, color=cols, width=0.75, alpha=0.85)
        ax.axhline(TOOL_DIAM_MM, color="#d62728", ls="--", lw=1.3, label=f"Порог {TOOL_DIAM_MM:.2f} мм")
        ax.set_title("Ширина оптимизированных ступеней")
        ax.set_xlabel("Номер ступени")
        ax.set_ylabel("Ширина, мм")
        ax.grid(alpha=0.25, axis="y")
        ax.legend(fontsize=8)

    # 3. Фазовая ошибка по радиусу
    ax = axes[1, 0]
    target_phi = np.mod(K0 * target_optical_path_excess(r_mid), 2.0 * math.pi)
    phi_unopt = np.angle(np.exp(1j * (np.mod(K0 * (n - 1.0) * t_unopt, 2.0 * math.pi) - target_phi)))
    phi_opt = np.angle(np.exp(1j * (np.mod(K0 * (n - 1.0) * t_opt_cnc, 2.0 * math.pi) - target_phi)))
    ax.plot(r_mid, phi_unopt, ls="--", alpha=0.7, label="До оптимизации")
    ax.plot(r_mid, phi_opt, lw=1.3, label="После оптимизации + ЧПУ")
    ax.set_title("Остаточная фазовая ошибка (рад)")
    ax.set_xlabel("r, мм")
    ax.set_ylabel("Delta phi, рад")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # 4. 2D-карта толщины Z(x, y) или осевой профиль фокуса
    ax = axes[1, 1]
    if focus_data is not None:
        z_rel, ia, _, _ = focus_data
        ax.plot(z_rel, ia, lw=1.6, label="Осевая интенсивность I(0, z)")
        ax.axvline(F_MM, color="gray", ls=":", label=f"Заданный F = {F_MM:.1f} мм")
        ax.set_title("Скалярная оценка осевого распределения")
        ax.set_xlabel("Расстояние от вершины рельефа, мм")
        ax.set_ylabel("Норм. интенсивность")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    else:
        n_g = 200
        gx = np.linspace(-R, R, n_g)
        gy = np.linspace(-R, R, n_g)
        XX, YY = np.meshgrid(gx, gy)
        RR = np.hypot(XX, YY)
        ZZ = np.where(RR <= R, np.interp(np.minimum(RR, R), r_mid, t_opt_cnc), np.nan)
        im = ax.pcolormesh(gx, gy, ZZ, shading="auto", cmap="viridis")
        ax.set_aspect("equal", adjustable="box")
        ax.set_title("2D-карта Z(x, y), мм")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"ПП-линза (lambda={WAVELENGTH_UM:g} мкм, n={n}, kappa={KAPPA_ABS}, {NUM_LEVELS} ур., шаг={GRID_STEP_MM} мм, инструмент={TOOL_DIAM_MM} мм)",
        fontsize=11,
    )
    fig.savefig(OUT_DIR / "diagnostics_141um.png", dpi=160)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_cells = max(1, int(round(R_MAX_MM / GRID_STEP_MM)))
    r_edges = np.arange(n_cells + 1, dtype=float) * GRID_STEP_MM
    r_edges[-1] = R_MAX_MM
    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])
    R_actual = float(r_edges[-1])

    t_unopt, _ = unoptimized_4level_profile(r_mid)
    t_opt_raw, _, seg_info = optimize_4level_dp(r_edges)
    t_opt_cnc = apply_cnc_tool_fillet(r_mid, t_opt_raw)

    rmse_unopt = phase_rmse_rad(r_mid, t_unopt)
    rmse_opt = phase_rmse_rad(r_mid, t_opt_cnc)

    widths = [s[2] for s in seg_info]
    min_w = min(widths) if widths else 0.0
    violations = sum(1 for w in widths if w < TOOL_DIAM_MM - 1e-9)

    # Поглощение в ПП: коэффициент затухания по мощности alpha_P = 4 * pi * kappa / lambda
    alpha_p = 4.0 * math.pi * KAPPA_ABS / LAM
    tr_abs = float(np.mean(np.exp(-alpha_p * t_opt_cnc)))

    np.savetxt(
        OUT_DIR / "profile_141um_cnc.csv",
        np.column_stack((r_mid, t_unopt, t_opt_raw, t_opt_cnc)),
        delimiter=",",
        header="r_mm,t_unopt_mm,t_dp_mm,t_cnc_mm",
        comments="",
        fmt="%.6f",
    )
    ntri, vol = write_revolved_stl(OUT_DIR / "lens_141um_4lvl_cnc.stl", r_mid, t_opt_cnc, R_actual, STL_PHI_SEGMENTS)

    focus_data = None
    z_pk_str = "отключено"
    if RUN_FOCUS_CHECK:
        z_pk, z_rel, ia, rho, ir = check_focus_scalar(r_mid, t_opt_cnc, R_actual)
        focus_data = (z_rel, ia, rho, ir)
        z_pk_str = f"{z_pk:.2f} мм (цель {F_MM:.2f} мм)"

    save_diagnostics(r_mid, t_unopt, t_opt_raw, t_opt_cnc, seg_info, focus_data, R_actual)

    # Справка по гиперболическому профилю из статьи (для контроля)
    sag_paper = hyperbolic_sag_from_paper(np.array([0.0, R_actual]), f=F_MM)

    print("=" * 78)
    print(f"Длина волны: {WAVELENGTH_UM:g} мкм ({LAM:.4f} мм) | ПП: n={n}, kappa={KAPPA_ABS}")
    print(f"Апертура: D={2*R_actual:.2f} мм, F={F_MM:.2f} мм | Уровней: {NUM_LEVELS} | Шаг: {GRID_STEP_MM:.2f} мм")
    print(f"Инструмент ЧПУ: Ø{TOOL_DIAM_MM:.2f} мм (скругление r={r_tool:.2f} мм)")
    print(f"Сегментов после ДП: {len(seg_info)} | Мин. ширина: {min_w:.2f} мм | Нарушений (<{TOOL_DIAM_MM:.2f} мм): {violations}")
    print(f"Фазовая ошибка RMSE: до оптимизации {rmse_unopt:.3f} рад -> после ЧПУ {rmse_opt:.3f} рад")
    print(f"Оценка пропускания по поглощению в ПП: {100*tr_abs:.1f}% | Сагитта гиперболы (справка): {abs(sag_paper[-1]):.3f} мм")
    print(f"Скалярный пик фокуса: {z_pk_str}")
    print(f"STL: {ntri} треугольников, объём {vol/1000:.3f} см3")
    print("=" * 78)
    print("Файлы сохранены в:", OUT_DIR.resolve())


if __name__ == "__main__":
    main()