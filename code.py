import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 0. Device & Metrics (Eq. 36, Eqs. 46-48)
# ---------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def compute_errors(pred, ref):
    diff = pred - ref
    l2_rel = np.linalg.norm(diff) / np.linalg.norm(ref)
    rmse = np.sqrt(np.mean(diff ** 2))
    mae = np.mean(np.abs(diff))
    return l2_rel, rmse, mae

def compute_efficiency(t_model, t_pinn, err_model, err_pinn):
    rcc = t_model / t_pinn
    rcesf = err_pinn / err_model
    rce = rcesf / rcc
    return rcc, rcesf, rce


# ---------------------------------------------------------
# 1. Fixed 3x3 Laplace Kernel (Eq. 25) & Gray-Scott RHS
# ---------------------------------------------------------
class Laplace2D(nn.Module):
    def __init__(self, dx=1.0):
        super().__init__()
        kernel = torch.tensor(
            [[0.0,  1.0, 0.0],
             [1.0, -4.0, 1.0],
             [0.0,  1.0, 0.0]], dtype=torch.float32
        ) / (dx ** 2)
        self.register_buffer("kernel", kernel.view(1, 1, 3, 3))

    def forward(self, field):
        padded = F.pad(field, (1, 1, 1, 1), mode="circular")
        return F.conv2d(padded, self.kernel, stride=1, padding=0)

def gray_scott_rhs(state, lap_op, Du=0.16, Dv=0.08, F_rate=0.035, k_rate=0.060):
    u, v = state[:, 0:1], state[:, 1:2]
    uvv = u * (v ** 2)
    du = Du * lap_op(u) - uvv + F_rate * (1.0 - u)
    dv = Dv * lap_op(v) + uvv - (F_rate + k_rate) * v
    return torch.cat([du, dv], dim=1)

def rk4_rhs(state, dt, lap_op, **params):
    k1 = gray_scott_rhs(state, lap_op, **params)
    k2 = gray_scott_rhs(state + 0.5 * dt * k1, lap_op, **params)
    k3 = gray_scott_rhs(state + 0.5 * dt * k2, lap_op, **params)
    k4 = gray_scott_rhs(state + dt * k3, lap_op, **params)
    return (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


# ---------------------------------------------------------
# 2. Initial Condition & Optional Gaussian Noise (Appendix C)
# ---------------------------------------------------------
def make_ic(N=64, noise_pct=0.0, seed=42):
    torch.manual_seed(seed)
    u = torch.ones((1, 1, N, N), device=device)
    v = torch.zeros((1, 1, N, N), device=device)
    r, c = N // 8, N // 2
    u[:, :, c-r:c+r, c-r:c+r] = 0.50
    v[:, :, c-r:c+r, c-r:c+r] = 0.25
    state = torch.cat([u, v], dim=1)
    if noise_pct > 0.0:
        eps = noise_pct / 100.0
        state = state + eps * state.std() * torch.randn_like(state)
    return state


# ---------------------------------------------------------
# 3. Ground-Truth Reference Solver: RK4 FDM (Section 4.1)
# ---------------------------------------------------------
@torch.no_grad()
def solve_reference_rk4(state0, n_steps, dt, lap_op, snap_steps, **params):
    state = state0.clone()
    snaps = {}
    t0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        rhs = rk4_rhs(state, dt, lap_op, **params)
        state = state + dt * rhs
        if step in snap_steps:
            snaps[step] = state[0, 1].cpu().numpy()
    return snaps, time.perf_counter() - t0


# ---------------------------------------------------------
# 4. f-PICNN (NCU Stack [2,32,64,128,256,64,2] + Memory)
# ---------------------------------------------------------
class FPICNN2D(nn.Module):
    def __init__(self, channels=(2, 32, 64, 128, 256, 64, 2)):
        super().__init__()
        layers = []
        for i in range(len(channels) - 1):
            layers.append(nn.Conv2d(channels[i], channels[i+1], kernel_size=3,
                                    stride=1, padding=1, padding_mode="circular"))
            if i < len(channels) - 2:
                layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.net(x)

def train_fpicnn(state0, n_steps, dt, lap_op, snap_steps, scheme="rk4",
                 epochs_t0=500, epochs_mem=100, lr=1e-4, l1_reg=0.0, l2_reg=0.0, **params):
    model = FPICNN2D().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    state_t = state0.clone()
    snaps, loss_hist = {}, []
    t0 = time.perf_counter()

    for step in range(1, n_steps + 1):
        epochs = epochs_t0 if step == 1 else epochs_mem
        with torch.no_grad():
            rhs = rk4_rhs(state_t, dt, lap_op, **params) if scheme == "rk4" else gray_scott_rhs(state_t, lap_op, **params)

        for _ in range(epochs):
            optimizer.zero_grad()
            state_next = model(state_t)
            residual = (state_next - state_t) / dt - rhs
            loss = torch.mean(residual ** 2)

            if l1_reg > 0.0:
                loss = loss + l1_reg * sum(p.abs().sum() for p in model.parameters())
            if l2_reg > 0.0:
                loss = loss + l2_reg * sum((p ** 2).sum() for p in model.parameters())

            loss.backward()
            optimizer.step()

        loss_hist.append(loss.item())
        with torch.no_grad():
            state_t = model(state_t).detach()
        if step in snap_steps:
            snaps[step] = state_t[0, 1].cpu().numpy()

    return snaps, time.perf_counter() - t0, loss_hist


# ---------------------------------------------------------
# 5. Baseline Vanilla PINN (Weighted IC + Focused Collocation)
# ---------------------------------------------------------
class VanillaPINN(nn.Module):
    def __init__(self, hidden=64, layers=4):
        super().__init__()
        net = [nn.Linear(3, hidden), nn.Tanh()]
        for _ in range(layers - 1):
            net += [nn.Linear(hidden, hidden), nn.Tanh()]
        net.append(nn.Linear(hidden, 2))
        self.net = nn.Sequential(*net)

    def forward(self, xyt):
        return self.net(xyt)

def train_vanilla_pinn(state0, N, T_final, snap_steps, dt,
                       n_colloc=4000, max_iter=2500, w_ic=100.0, **params):
    pinn = VanillaPINN(hidden=64, layers=4).to(device)

    # Half global uniform points, half focused around the active central seed
    half = n_colloc // 2
    global_pts = torch.rand((half, 3), device=device)
    center_xy = 0.5 + (torch.rand((half, 2), device=device) - 0.5) * 0.5
    center_t = torch.rand((half, 1), device=device)
    xyt_base = torch.cat([global_pts, torch.cat([center_xy, center_t], dim=1)], dim=0)

    xs = torch.linspace(0, 1, N, device=device)
    ys = torch.linspace(0, 1, N, device=device)
    X, Y = torch.meshgrid(xs, ys, indexing="ij")
    xyt_0 = torch.stack([X.flatten(), Y.flatten(), torch.zeros(N*N, device=device)], dim=1)
    uv_0 = state0[0].permute(1, 2, 0).reshape(-1, 2)

    sx = 1.0 / N
    st = 1.0 / T_final

    optimizer = torch.optim.Adam(pinn.parameters(), lr=1e-3)
    t0 = time.perf_counter()

    for _ in range(max_iter):
        optimizer.zero_grad()
        xyt_f = xyt_base.clone().detach().requires_grad_(True)

        # Strongly weighted IC loss so PINN does not collapse to trivial v=0
        pred0 = pinn(xyt_0)
        loss_u = torch.mean((pred0 - uv_0) ** 2)

        # PDE residual via autograd
        pred_f = pinn(xyt_f)
        u, v = pred_f[:, 0:1], pred_f[:, 1:2]
        grad_u = torch.autograd.grad(u, xyt_f, torch.ones_like(u), create_graph=True)[0]
        grad_v = torch.autograd.grad(v, xyt_f, torch.ones_like(v), create_graph=True)[0]

        u_t = grad_u[:, 2:3] * st
        v_t = grad_v[:, 2:3] * st
        u_xx = torch.autograd.grad(grad_u[:, 0:1], xyt_f, torch.ones_like(u), create_graph=True)[0][:, 0:1] * (sx ** 2)
        u_yy = torch.autograd.grad(grad_u[:, 1:2], xyt_f, torch.ones_like(u), create_graph=True)[0][:, 1:2] * (sx ** 2)
        v_xx = torch.autograd.grad(grad_v[:, 0:1], xyt_f, torch.ones_like(v), create_graph=True)[0][:, 0:1] * (sx ** 2)
        v_yy = torch.autograd.grad(grad_v[:, 1:2], xyt_f, torch.ones_like(v), create_graph=True)[0][:, 1:2] * (sx ** 2)

        uvv = u * (v ** 2)
        res_u = u_t - (params["Du"] * (u_xx + u_yy) - uvv + params["F_rate"] * (1.0 - u))
        res_v = v_t - (params["Dv"] * (v_xx + v_yy) + uvv - (params["F_rate"] + params["k_rate"]) * v)
        loss_f = torch.mean(res_u ** 2 + res_v ** 2)

        loss = w_ic * loss_u + loss_f
        loss.backward()
        optimizer.step()

    elapsed = time.perf_counter() - t0

    snaps = {}
    with torch.no_grad():
        for s in snap_steps:
            t_norm = torch.full((N*N, 1), (s * dt) / T_final, device=device)
            pts = torch.cat([xyt_0[:, :2], t_norm], dim=1)
            snaps[s] = pinn(pts)[:, 1].reshape(N, N).cpu().numpy()
    return snaps, elapsed


# ---------------------------------------------------------
# 6. Run Full Benchmark (Tables 9 & 10 style)
# ---------------------------------------------------------
if __name__ == "__main__":
    N, dx, dt, n_steps = 64, 1.0, 0.5, 200
    snap_steps = (50, 100, 200)
    params = dict(Du=0.16, Dv=0.08, F_rate=0.035, k_rate=0.060)

    lap_op = Laplace2D(dx).to(device)
    state0 = make_ic(N, noise_pct=0.0)

    print("1) Computing RK4 FDM Reference...")
    ref_snaps, t_ref = solve_reference_rk4(state0, n_steps, dt, lap_op, snap_steps, **params)

    print("2) Training Vanilla PINN Baseline...")
    pinn_snaps, t_pinn = train_vanilla_pinn(state0, N, n_steps * dt, snap_steps, dt, **params)

    print("3) Training f-PICNN (Euler)...")
    eu_snaps, t_eu, _ = train_fpicnn(state0, n_steps, dt, lap_op, snap_steps, scheme="euler", **params)

    print("4) Training f-PICNN (RK4)...")
    rk4_snaps, t_rk4, loss_rk4 = train_fpicnn(state0, n_steps, dt, lap_op, snap_steps, scheme="rk4", **params)

    final_s = snap_steps[-1]
    e_pinn = compute_errors(pinn_snaps[final_s], ref_snaps[final_s])
    e_eu   = compute_errors(eu_snaps[final_s], ref_snaps[final_s])
    e_rk4  = compute_errors(rk4_snaps[final_s], ref_snaps[final_s])

    print("\n=== Benchmark Summary (Step 200, Species v) ===")
    print(f"{'Model':<16} | {'Time(s)':>7} | {'Rel L2':>9} | {'RMSE':>9} | {'MAE':>9} | {'RCC':>5} | {'RCESF':>7} | {'RCE':>7}")
    print("-" * 88)
    for name, t_m, errs in [("PINN", t_pinn, e_pinn), ("f-PICNN (Euler)", t_eu, e_eu), ("f-PICNN (RK4)", t_rk4, e_rk4)]:
        rcc, rcesf, rce = compute_efficiency(t_m, t_pinn, errs[0], e_pinn[0])
        print(f"{name:<16} | {t_m:7.2f} | {errs[0]:9.2e} | {errs[1]:9.2e} | {errs[2]:9.2e} | {rcc:5.2f} | {rcesf:7.2f} | {rce:7.2f}")

    # Plot using blue-white-red (RdBu_r) colormap matching your reference image
    fig, axes = plt.subplots(3, 3, figsize=(11, 9))
    rows = [("Reference (RK4 FDM)", ref_snaps), ("f-PICNN (RK4)", rk4_snaps), ("Vanilla PINN", pinn_snaps)]
    for i, (label, sn) in enumerate(rows):
        for j, s in enumerate(snap_steps):
            im = axes[i, j].imshow(sn[s], cmap="RdBu_r", origin="lower", vmin=0.0, vmax=0.4)
            axes[i, j].set_title(f"{label} | Step {s}" if i == 0 else f"Step {s}")
            if j == 0:
                axes[i, j].set_ylabel(label)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    fig.subplots_adjust(right=0.88, hspace=0.25, wspace=0.15)
    cbar_ax = fig.add_axes([0.90, 0.15, 0.025, 0.70])
    fig.colorbar(im, cax=cbar_ax)
    plt.savefig("gray_scott_benchmark_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()
    
