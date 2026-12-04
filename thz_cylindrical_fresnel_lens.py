"""Finite-conjugate kinoform cylindrical Fresnel lens for a THz point source.
A 1-D phase profile focuses in x and is invariant along y, producing an approximate
line focus. Source distance S and focus distance F are finite. Scalar angular-
spectrum propagation is an initial estimate, not full-wave EM validation.
Dependencies: numpy, matplotlib. STL export is implemented directly.
"""
from __future__ import annotations
from pathlib import Path
import math, struct
import numpy as np
import matplotlib

# ============================ USER PARAMETERS ============================
FREQ_GHZ = 140.0
N_REF = 1.53                   # Placeholder from supplied script; measure material at 140 GHz.
SOURCE_DISTANCE_MM = 75     # Point source -> flat entrance plane.
FOCUS_DISTANCE_MM = 225      # Lens plane -> target line-focus plane.
X_APERTURE_MM = 80.0           # Clear aperture in the focusing direction x.
TARGET_STRIPE_LENGTH_MM = 80.0 # Target-plane line length, calibrated to FWHM in the scalar model.
AUTO_TRIM_PARTIAL_ZONE = True  # Trim a narrow outer partial zone to improve printability.
T_BASE_MM = 1.0                # Base thickness under kinoform relief.
NOZZLE_MM = 0.4
PROFILE_DX_MM = 0.20
STL_DX_MM = 0.20
OUT_DIR = Path("thz_cylindrical_lens_out")
WRITE_STL = True
RUN_WAVE_SIMULATION = True
SHOW_PLOTS = False
SIM_N = 1024
SIM_DX_MM = 0.25
SIM_CROP_X_MM = 18.0
SIM_CROP_Y_MM = 55.0
# ========================================================================

if not SHOW_PLOTS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_MM_GHZ = 299.792458
LAMBDA_MM = C_MM_GHZ / FREQ_GHZ
K0 = 2.0 * np.pi / LAMBDA_MM
if N_REF <= 1.0 or SOURCE_DISTANCE_MM <= 0 or FOCUS_DISTANCE_MM <= 0:
    raise ValueError("n must exceed 1 and source/focus distances must be positive.")
if X_APERTURE_MM <= 0 or TARGET_STRIPE_LENGTH_MM <= 0:
    raise ValueError("Aperture and target stripe length must be positive.")
PHASE_HEIGHT_MM = LAMBDA_MM / (N_REF - 1.0)
REQUESTED_X_APERTURE_MM = X_APERTURE_MM
HALF_X_MM = X_APERTURE_MM / 2.0
# Initialized geometrically, then calibrated to the target-plane FWHM below.
Y_APERTURE_MM = TARGET_STRIPE_LENGTH_MM * SOURCE_DISTANCE_MM / (SOURCE_DISTANCE_MM + FOCUS_DISTANCE_MM)
HALF_Y_MM = Y_APERTURE_MM / 2.0


def excess_path_mm(x_mm):
    """Excess source -> lens -> on-axis focus path relative to axial path."""
    x = np.asarray(x_mm, dtype=float)
    return (np.hypot(SOURCE_DISTANCE_MM, x) + np.hypot(FOCUS_DISTANCE_MM, x)
            - (SOURCE_DISTANCE_MM + FOCUS_DISTANCE_MM))


def zone_edges_mm(half_aperture_mm):
    """Exact full-2pi kinoform edges: excess path = m*lambda."""
    edges = []
    s, f = SOURCE_DISTANCE_MM, FOCUS_DISTANCE_MM
    m = 1
    while True:
        total = s + f + m * LAMBDA_MM
        root_source_leg = 0.5 * (total + (s*s - f*f) / total)
        x2 = root_source_leg**2 - s*s
        x = math.sqrt(max(0.0, x2))
        if x >= half_aperture_mm - 1e-10:
            break
        edges.append(x)
        m += 1
    return np.asarray(edges, dtype=float)

EDGES_MM = zone_edges_mm(HALF_X_MM)
if AUTO_TRIM_PARTIAL_ZONE and len(EDGES_MM):
    outer_partial = HALF_X_MM - EDGES_MM[-1]
    if outer_partial < 3.0 * NOZZLE_MM:
        # Put the physical aperture at the last complete 2*pi zone boundary.
        HALF_X_MM = float(EDGES_MM[-1])
        X_APERTURE_MM = 2.0 * HALF_X_MM
        EDGES_MM = zone_edges_mm(HALF_X_MM)


def thickness_from_x(x_mm):
    """Absolute thickness from kinoform phase modulo 2*pi."""
    x = np.asarray(x_mm, dtype=float)
    opd = np.maximum(excess_path_mm(np.abs(x)), 0.0)
    zone = np.floor(opd / LAMBDA_MM).astype(int)
    remainder = np.clip(opd - zone * LAMBDA_MM, 0.0, LAMBDA_MM)
    return T_BASE_MM + PHASE_HEIGHT_MM - remainder / (N_REF - 1.0)


def positive_profile(dx_mm=PROFILE_DX_MM):
    """Profile x=0..edge; duplicate x at zone boundaries to preserve risers."""
    bounds = np.concatenate(([0.0], EDGES_MM, [HALF_X_MM]))
    xs, ts, zone_ids = [], [], []
    for m, (x0, x1) in enumerate(zip(bounds[:-1], bounds[1:])):
        count = max(2, int(np.ceil((x1-x0)/dx_mm)) + 1)
        x = np.linspace(x0, x1, count)
        rem = np.clip(excess_path_mm(x) - m*LAMBDA_MM, 0.0, LAMBDA_MM)
        t = T_BASE_MM + PHASE_HEIGHT_MM - rem/(N_REF-1.0)
        t[0] = T_BASE_MM + PHASE_HEIGHT_MM
        if np.isclose(excess_path_mm(x1)/LAMBDA_MM,
                      round(excess_path_mm(x1)/LAMBDA_MM), atol=1e-8):
            t[-1] = T_BASE_MM
        xs.append(x); ts.append(t); zone_ids.append(np.full(count, m, dtype=int))
    return np.concatenate(xs), np.concatenate(ts), np.concatenate(zone_ids)


def full_profile(dx_mm=PROFILE_DX_MM):
    """Symmetric x-thickness profile, ordered negative to positive x."""
    xp, tp, zp = positive_profile(dx_mm)
    return (np.concatenate((-xp[:0:-1], xp)),
            np.concatenate((tp[:0:-1], tp)),
            np.concatenate((zp[:0:-1], zp)))


def fwhm_mm(coord, intensity):
    """Estimate central-peak FWHM with linearly interpolated crossings."""
    coord = np.asarray(coord)
    y = np.nan_to_num(np.asarray(intensity, float), nan=0.0)
    if y.size < 3 or np.max(y) <= 0: return float("nan")
    p, half = int(np.argmax(y)), float(np.max(y))*0.5
    left = p
    while left > 0 and y[left] >= half: left -= 1
    right = p
    while right < len(y)-1 and y[right] >= half: right += 1
    if left == p or right == p: return float("nan")
    def cross(i0, i1):
        y0, y1 = y[i0], y[i1]
        return float(coord[i0]) if y0 == y1 else float(coord[i0] + (half-y0)*(coord[i1]-coord[i0])/(y1-y0))
    return cross(right, right-1) - cross(left, left+1)


def calibrate_y_aperture_mm():
    """Numerically choose the y aperture so target-plane simulated FWHM matches target."""
    if not RUN_WAVE_SIMULATION:
        return TARGET_STRIPE_LENGTH_MM*SOURCE_DISTANCE_MM/(SOURCE_DISTANCE_MM+FOCUS_DISTANCE_MM)
    ngrid, dx = int(SIM_N), float(SIM_DX_MM)
    coord = (np.arange(ngrid)-ngrid//2)*dx
    xx, yy = coord[None, :], coord[:, None]
    rin = np.sqrt(SOURCE_DISTANCE_MM**2 + xx**2 + yy**2)
    phase_x = np.exp(1j*K0*(N_REF-1.0)*thickness_from_x(coord))[None, :]
    field_without_mask = np.exp(1j*K0*rin)/rin * phase_x
    freq = np.fft.fftfreq(ngrid, d=dx)
    fx, fy = freq[None, :], freq[:, None]
    q = 1.0-(LAMBDA_MM*fx)**2-(LAMBDA_MM*fy)**2
    transfer = np.zeros((ngrid, ngrid), dtype=np.complex128)
    propagating = q >= 0.0
    transfer[propagating] = np.exp(1j*K0*FOCUS_DISTANCE_MM*np.sqrt(q[propagating]))
    mid = ngrid//2

    def width_for(aperture_mm):
        mask = (np.abs(xx) <= HALF_X_MM) & (np.abs(yy) <= aperture_mm/2.0)
        u0 = field_without_mask * mask
        u = np.fft.ifft2(np.fft.fft2(u0)*transfer)
        return fwhm_mm(coord, np.abs(u[:, mid])**2)

    guess = TARGET_STRIPE_LENGTH_MM*SOURCE_DISTANCE_MM/(SOURCE_DISTANCE_MM+FOCUS_DISTANCE_MM)
    low = max(4.0*dx, 0.30*guess)
    high = min(0.42*ngrid*dx, max(2.5*guess, guess+20.0))
    w_low, w_high = width_for(low), width_for(high)
    while w_high < TARGET_STRIPE_LENGTH_MM and high < 0.46*ngrid*dx:
        high = min(0.46*ngrid*dx, high*1.15)
        w_high = width_for(high)
    if not (w_low <= TARGET_STRIPE_LENGTH_MM <= w_high):
        return guess
    for _ in range(14):
        mid_ap = 0.5*(low+high)
        if width_for(mid_ap) < TARGET_STRIPE_LENGTH_MM:
            low = mid_ap
        else:
            high = mid_ap
    # Align the edge with a simulation-grid coordinate; otherwise the binary pupil
    # mask can jump by one pixel and return a slightly undersized aperture.
    raw = 0.5*(low+high)
    return math.ceil(raw/(2.0*dx))*2.0*dx


Y_APERTURE_MM = calibrate_y_aperture_mm()
HALF_Y_MM = Y_APERTURE_MM/2.0


def save_profile_csv(path):
    x, t, zone = full_profile(PROFILE_DX_MM)
    np.savetxt(path, np.column_stack((x, t, zone)), delimiter=",", header="x_mm,total_thickness_mm,zone_index", comments="", fmt=["%.6f", "%.6f", "%d"])


def plot_profile(path):
    x, t, _ = full_profile(PROFILE_DX_MM)
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(11, 7.5), gridspec_kw={"height_ratios": [1, 1.5]})
    a0.fill_between(x, 0, t, alpha=0.5); a0.plot(x, t, lw=1.0)
    a0.set_aspect("equal", adjustable="datalim")
    a0.set_xlabel("x, mm"); a0.set_ylabel("thickness, mm")
    a0.set_title(f"Full lens section; width={X_APERTURE_MM:g} mm; base={T_BASE_MM:g} mm")
    a0.grid(alpha=0.2)
    xp, tp, _ = positive_profile(PROFILE_DX_MM); a1.plot(xp, tp, lw=1.2)
    for i, e in enumerate(EDGES_MM, 1):
        a1.axvline(e, ls="--", lw=0.7, alpha=0.7)
        a1.text(e, T_BASE_MM-0.1, str(i), rotation=90, va="top", ha="right", fontsize=8)
    a1.set_xlim(0, HALF_X_MM); a1.set_xlabel("x, mm (right half)"); a1.set_ylabel("thickness, mm")
    a1.set_title("Kinoform profile; dashed lines are zone boundaries"); a1.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


def plot_topview(path):
    x, t, _ = full_profile(PROFILE_DX_MM)
    z = np.repeat(t[None, :], 2, axis=0)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    im = ax.imshow(z, extent=[x.min(), x.max(), -HALF_Y_MM, HALF_Y_MM], origin="lower",
                   aspect="auto", interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, shrink=0.88); cb.set_label("total thickness, mm")
    ax.set_xlabel("x, mm (focusing direction)"); ax.set_ylabel("y, mm (unpowered direction)")
    ax.set_title(f"Rectangular lens {X_APERTURE_MM:.1f} × {Y_APERTURE_MM:.1f} mm; profile invariant along y")
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


def add_triangle(tris, a, b, c):
    tri = np.stack((a, b, c)).astype(float)
    if np.linalg.norm(np.cross(tri[1]-tri[0], tri[2]-tri[0])) > 1e-11:
        tris.append(tri)


def write_rectangular_stl(path, dx_mm=STL_DX_MM):
    """Extrude profile along y and write a closed binary STL in mm units."""
    x, t, _ = full_profile(dx_mm)
    hy, tris = HALF_Y_MM, []
    # Top surface plus vertical Fresnel risers, extruded between y = +/- hy.
    for i in range(len(x)-1):
        xi, xj, zi, zj = x[i], x[i+1], t[i], t[i+1]
        a = np.array([xi, -hy, zi]); b = np.array([xj, -hy, zj])
        c = np.array([xj, +hy, zj]); d = np.array([xi, +hy, zi])
        add_triangle(tris, a, b, c); add_triangle(tris, a, c, d)
        # End caps y=-hy and y=+hy. Split into the solid base slab and the
        # relief above T_BASE so the mesh follows every kinoform riser edge.
        if xj-xi > 1e-10:
            bli = np.array([xi, -hy, 0.0]); blj = np.array([xj, -hy, 0.0])
            basei = np.array([xi, -hy, T_BASE_MM]); basej = np.array([xj, -hy, T_BASE_MM])
            topi = np.array([xi, -hy, zi]); topj = np.array([xj, -hy, zj])
            add_triangle(tris, bli, blj, basej); add_triangle(tris, bli, basej, basei)
            add_triangle(tris, basei, basej, topj); add_triangle(tris, basei, topj, topi)

            bri = np.array([xi, +hy, 0.0]); brj = np.array([xj, +hy, 0.0])
            baseip = np.array([xi, +hy, T_BASE_MM]); basejp = np.array([xj, +hy, T_BASE_MM])
            topip = np.array([xi, +hy, zi]); topjp = np.array([xj, +hy, zj])
            # Reverse winding on the far cap to point outward (+y).
            add_triangle(tris, bri, basejp, brj); add_triangle(tris, bri, baseip, basejp)
            add_triangle(tris, baseip, topjp, basejp); add_triangle(tris, baseip, topip, topjp)
    # Bottom face split strip-by-strip so every edge is shared with the
    # correspondingly subdivided end caps (required for a watertight STL).
    for i in range(len(x)-1):
        xi, xj = x[i], x[i+1]
        if xj-xi <= 1e-10:
            continue
        a = np.array([xi, -hy, 0.0]); b = np.array([xi, +hy, 0.0])
        c = np.array([xj, +hy, 0.0]); d = np.array([xj, -hy, 0.0])
        add_triangle(tris, a, b, c); add_triangle(tris, a, c, d)
    # Outer x end walls split at the base-thickness seam so their edges match
    # the base and relief portions of the end caps.
    zl, zr = float(t[0]), float(t[-1])
    # x = -half-aperture, outward -x
    a = np.array([-HALF_X_MM, -hy, 0.0]); b = np.array([-HALF_X_MM, -hy, T_BASE_MM])
    c = np.array([-HALF_X_MM, +hy, T_BASE_MM]); d = np.array([-HALF_X_MM, +hy, 0.0])
    add_triangle(tris, a, b, c); add_triangle(tris, a, c, d)
    a = np.array([-HALF_X_MM, -hy, T_BASE_MM]); b = np.array([-HALF_X_MM, -hy, zl])
    c = np.array([-HALF_X_MM, +hy, zl]); d = np.array([-HALF_X_MM, +hy, T_BASE_MM])
    add_triangle(tris, a, b, c); add_triangle(tris, a, c, d)
    # x = +half-aperture, outward +x
    a = np.array([+HALF_X_MM, -hy, 0.0]); b = np.array([+HALF_X_MM, +hy, 0.0])
    c = np.array([+HALF_X_MM, +hy, T_BASE_MM]); d = np.array([+HALF_X_MM, -hy, T_BASE_MM])
    add_triangle(tris, a, b, c); add_triangle(tris, a, c, d)
    a = np.array([+HALF_X_MM, -hy, T_BASE_MM]); b = np.array([+HALF_X_MM, +hy, T_BASE_MM])
    c = np.array([+HALF_X_MM, +hy, zr]); d = np.array([+HALF_X_MM, -hy, zr])
    add_triangle(tris, a, b, c); add_triangle(tris, a, c, d)

    T = np.asarray(tris, dtype=float)
    signed_volume = np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum()/6.0
    if signed_volume < 0:
        T = T[:, [0, 2, 1], :]
        signed_volume = -signed_volume
    cross = np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0])
    normals = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-15)
    dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    out = np.zeros(len(T), dtype=dtype)
    out["normal"], out["vertices"] = normals, T
    with Path(path).open("wb") as f:
        f.write(b"THz cylindrical kinoform Fresnel lens".ljust(80, b"\0"))
        f.write(struct.pack("<I", len(T)))
        f.write(out.tobytes())
    return int(len(T)), float(signed_volume)


def angular_spectrum_simulation(path):
    """Propagate point-source field through the thin kinoform to z=F."""
    ngrid, dx = int(SIM_N), float(SIM_DX_MM)
    if ngrid < 256 or dx <= 0:
        raise ValueError("SIM_N must be >=256 and SIM_DX_MM positive.")
    window = ngrid*dx
    if window < max(X_APERTURE_MM, Y_APERTURE_MM)*1.5:
        raise ValueError("Simulation window too small compared with aperture.")
    coord = (np.arange(ngrid)-ngrid//2)*dx
    xx, yy = coord[None, :], coord[:, None]
    aperture = (np.abs(xx) <= HALF_X_MM) & (np.abs(yy) <= HALF_Y_MM)
    rin = np.sqrt(SOURCE_DISTANCE_MM**2 + xx**2 + yy**2)
    phase_x = np.exp(1j*K0*(N_REF-1.0)*thickness_from_x(coord))[None, :]
    u0 = aperture.astype(float) * np.exp(1j*K0*rin)/rin * phase_x

    freq = np.fft.fftfreq(ngrid, d=dx)
    fx, fy = freq[None, :], freq[:, None]
    q = 1.0 - (LAMBDA_MM*fx)**2 - (LAMBDA_MM*fy)**2
    transfer = np.zeros((ngrid, ngrid), dtype=np.complex128)
    propagating = q >= 0.0
    transfer[propagating] = np.exp(1j*K0*FOCUS_DISTANCE_MM*np.sqrt(q[propagating]))
    u_focus = np.fft.ifft2(np.fft.fft2(u0)*transfer)
    intensity = np.abs(u_focus)**2
    peak = float(np.max(intensity))
    if not np.isfinite(peak) or peak <= 0:
        raise RuntimeError("Wave simulation returned invalid intensity.")
    intensity /= peak
    mid = ngrid//2
    xcut, ycut = intensity[mid, :], intensity[:, mid]
    wx, wy = fwhm_mm(coord, xcut), fwhm_mm(coord, ycut)

    keep_x, keep_y = np.abs(coord) <= SIM_CROP_X_MM, np.abs(coord) <= SIM_CROP_Y_MM
    cropped = intensity[np.ix_(keep_y, keep_x)]
    fig, ax = plt.subplots(figsize=(9.5, 6.3))
    im = ax.imshow(cropped, extent=[coord[keep_x][0], coord[keep_x][-1], coord[keep_y][0], coord[keep_y][-1]],
                   origin="lower", aspect="auto", vmin=0.0, vmax=1.0, cmap="inferno")
    cb = fig.colorbar(im, ax=ax, shrink=0.88); cb.set_label("normalized intensity")
    ax.axvline(0, color="white", alpha=0.35, lw=0.7); ax.axhline(0, color="white", alpha=0.35, lw=0.7)
    ax.set_xlabel("x, mm (focusing direction)"); ax.set_ylabel("y, mm (unpowered direction)")
    ax.set_title(f"Angular-spectrum estimate at z={FOCUS_DISTANCE_MM:g} mm; x-FWHM={wx:.2f} mm")
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)
    np.savetxt(OUT_DIR/"focus_line_cuts.csv", np.column_stack((coord, xcut, ycut)), delimiter=",", header="coordinate_mm,intensity_xcut_y0,intensity_ycut_x0", comments="", fmt="%.7g")
    return {"fwhm_x_mm": wx, "fwhm_y_mm": wy, "simulation_window_mm": window,
            "grid_samples": float(ngrid), "grid_step_mm": dx}


def print_report(sim_result=None, stl_info=None):
    reflect_one = ((N_REF-1.0)/(N_REF+1.0))**2
    widths = np.diff(np.concatenate(([0.0], EDGES_MM, [HALF_X_MM])))
    min_width = float(np.min(widths)) if widths.size else HALF_X_MM
    geom_length = Y_APERTURE_MM*(1.0+FOCUS_DISTANCE_MM/SOURCE_DISTANCE_MM)
    print("="*76)
    print("THz cylindrical kinoform Fresnel lens — first-pass design")
    print(f"Frequency: {FREQ_GHZ:g} GHz; free-space wavelength: {LAMBDA_MM:.4f} mm")
    print(f"Assumed refractive index n={N_REF:.4f}; measure it for the actual printed material at 140 GHz.")
    print(f"Source -> lens S={SOURCE_DISTANCE_MM:.2f} mm; lens -> target F={FOCUS_DISTANCE_MM:.2f} mm")
    print(f"Rectangular aperture: X={X_APERTURE_MM:.2f} mm x Y={Y_APERTURE_MM:.2f} mm")
    if X_APERTURE_MM < REQUESTED_X_APERTURE_MM - 1e-6:
        print(f"X aperture auto-trimmed from {REQUESTED_X_APERTURE_MM:.2f} mm to last complete zone for printability.")
    print(f"Target stripe FWHM: {TARGET_STRIPE_LENGTH_MM:.2f} mm; paraxial geometrical span estimate {geom_length:.2f} mm")
    print(f"Full 2pi relief height lambda/(n-1)={PHASE_HEIGHT_MM:.3f} mm; thickness range about {T_BASE_MM:.2f}–{T_BASE_MM+PHASE_HEIGHT_MM:.2f} mm")
    print(f"Internal zone boundaries: {len(EDGES_MM)}")
    print("x-boundaries [mm]: "+(", ".join(f"{e:.2f}" for e in EDGES_MM) if len(EDGES_MM) else "none"))
    print(f"Narrowest zone/aperture interval: {min_width:.2f} mm; 3x configured nozzle = {3*NOZZLE_MM:.2f} mm")
    if min_width < 3*NOZZLE_MM:
        print("WARNING: outer zone intervals are narrow for the configured nozzle; review fabrication limits.")
    print(f"Normal-incidence Fresnel reflection estimate per interface: {100*reflect_one:.2f}% (absorption not included)")
    if sim_result:
        print(f"Scalar angular spectrum at target plane: x-FWHM ~ {sim_result['fwhm_x_mm']:.3f} mm; y-cut FWHM ~ {sim_result['fwhm_y_mm']:.3f} mm")
        print(f"Grid: {int(sim_result['grid_samples'])} x {int(sim_result['grid_samples'])}, dx={sim_result['grid_step_mm']:.3f} mm, window={sim_result['simulation_window_mm']:.1f} mm")
    if stl_info:
        print(f"STL: {stl_info[0]} triangles; signed-volume estimate {stl_info[1]/1000:.2f} cm^3")
    print("Limitations: thin phase screen, scalar monochromatic field; no material loss, surface roughness, polarization, or full-wave coupling.")
    print("="*76)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_profile(OUT_DIR/"profile.png")
    plot_topview(OUT_DIR/"topview.png")
    save_profile_csv(OUT_DIR/"profile.csv")
    stl_info = write_rectangular_stl(OUT_DIR/"lens_rectangular.stl") if WRITE_STL else None
    sim_result = angular_spectrum_simulation(OUT_DIR/"focus_intensity.png") if RUN_WAVE_SIMULATION else None
    print_report(sim_result, stl_info)
    print(f"Outputs written to: {OUT_DIR.resolve()}")
    if SHOW_PLOTS:
        plt.show()

if __name__ == "__main__":
    main()
