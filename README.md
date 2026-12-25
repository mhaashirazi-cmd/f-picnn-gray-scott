# Physics-Informed Convolutional Neural Network for Two-Dimensional Coupled Gray–Scott System: Accuracy and Efficiency

An unsupervised, physics-informed convolutional neural network (**f-PICNN**) extension for solving **coupled 2D reaction–diffusion PDEs**, benchmarked against a **Vanilla PINN** baseline and a **4th-order Runge–Kutta Finite Difference (RK4 FDM)** reference solver.

> **Novelty:** Directly addresses an explicitly stated limitation in Yuan et al. (*JCP*, 2024)—extending *f-PICNN* from single scalar PDEs to a **2-channel coupled PDE system** (`[u, v]`) using a `[2, 32, 64, 128, 256, 64, 2]`. Nonlinear convolution unit (NCU) architecture, circular (periodic) boundary padding, and RK4 time marching.

---

## Governing Equations (2D Gray–Scott System)

$$\frac{\partial u}{\partial t} = D_u \nabla^2 u - u v^2 + F(1 - u)$$

$$\frac{\partial v}{\partial t} = D_v \nabla^2 v + u v^2 - (F + k)v$$

| Parameter | Value | Description |
| :--- | :---: | :--- |
| $D_u, D_v$ | $0.16\; 0.08$ | Diffusion coefficients |
| $F$ | $0.035$ | Feed rate (Spots / Mitosis regime) |
| $k$ | $0.060$ | Kill rate |
| Grid $N \times N$ | $64 \times 64$ | Uniform 2D domain ($\Delta x = 1.0$) |
| $\Delta t$ | $0.5$ | Time step size (200 steps benchmarked) |
| Boundary Condition | Periodic | Circular padding ($P = 1,\; S = 1$) |
### Boundary Conditions (Periodic)

On the domain $\Omega = [0, L] \times [0, L]$ with $L = N\Delta x$, periodic boundary conditions are enforced for both species $u(x, y, t)$ and $v(x, y, t)$ (implemented via circular padding in PyTorch):

```math
\begin{aligned}
u(x + L, y, t) &= u(x, y, t), \qquad u(x, y + L, t) = u(x, y, t) \\
v(x + L, y, t) &= v(x, y, t), \qquad v(x, y + L, t) = v(x, y, t)
\end{aligned}
```
---

## Architecture & Methodology

* **2-Channel NCU Stack:** `[2, 32, 64, 128, 256, 64, 2]` using `Conv2d(kernel_size=3, stride=1, padding=1, padding_mode="circular")` and `Tanh` activations to preserve spatial grid resolution.
* **Fixed 3 × 3 Laplace Convolution Kernel:**

```math
\nabla^2 \approx \frac{1}{\Delta x^2} \begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}
```
* **Memory Mechanism:** Model parameters from time step $t$ warm-start step $t+1$ (500 epochs at $t_0$, 100 epochs per subsequent step, Adam $\text{LR} = 10^{-4}$).
* **Unsupervised Training:** Trained solely on the discretized PDE residual ($\mathrm{MSE}_f$) with no labeled interior reference data. Reference solutions (RK4 FDM) are used **strictly for post-training evaluation**.

---

## Benchmark Results (Step 200, Species $v$)

Evaluated against the **RK4 FDM reference solver** using Relative $L_2$ error, root mean squared error (RMSE), mean absolute error (MAE) and computational efficiency metrics (**Relative computational cost (RCC)**, **Relative computational error scale factor (RCESF)**, **Relative computational efficiency (RCE)**):

$$\text{RCC} = \frac{T_{\text{model}}}{T_{\text{PINN}}}, \qquad \text{RCESF} = \frac{\text{Err}_{\text{PINN}}}{\text{Err}_{\text{model}}}, \qquad \text{RCE} = \frac{\text{RCESF}}{\text{RCC}}$$

| Model | Time (s) | Rel $L_2$ | RMSE | MAE | RCC | RCESF | RCE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vanilla PINN** (4×64 MLP, Adam) | 42.87 | `7.13e-01` | `6.03e-02` | `2.62e-02` | 1.00 | 1.00 | 1.00 |
| **f-PICNN (Euler)** | 121.25 | `2.07e-01` | `1.75e-02` | `6.54e-03` | 2.83 | 3.44 | 1.22 |
| **f-PICNN (RK4)** | **120.17** | **`1.12e-01`** | **`9.45e-03`** | **`3.84e-03`** | 2.80 | **6.38** | **2.28** |

**Key Takeaways:**
* **f-PICNN (RK4)** achieves **6.38× lower Relative $L_2$ error** and **2.28× higher computational efficiency (RCE)** than the Vanilla PINN baseline.
* Both **Euler** and **RK4** run in virtually identical wall-clock time (`~120 s` on a Colab T4 GPU), while RK4 nearly **halves the error** (`0.207` → `0.112`).

### Visual Comparison (Steps 50, 100, 200)
![Gray-Scott Benchmark Comparison](graphs.png)

* **Top Row (Reference RK4 FDM):** Captures the outward-diffusing reaction ring and hollowing core.
* **Middle Row (f-PICNN RK4):** Matches the ring radius, hollowing core, and sharp boundaries across all three snapshots.
* **Bottom Row (Vanilla PINN):** Exhibits spectral bias—captures the central seed but remains nearly frozen in time with faint diagonal artifacts.

---

## Repository Structure

```text
.
├── README.md
├── code.py              # PyTorch GPU benchmark (RK4 FDM, PINN, f-PICNN Euler/RK4)
├── graphs.png           # 3x3 RdBu_r comparison plot
└── requirements.txt     # Required libraries in Python
```

---

## Citation

```bibtex
@article{yuan2024fpicnn,
  title   = {f-PICNN: A physics-informed convolutional neural network for partial differential equations with space-time domain},
  author  = {Yuan, Biao and Wang, He and Heitor, Ana and Chen, Xiaohui},
  journal = {Journal of Computational Physics},
  volume  = {515},
  pages   = {113284},
  year    = {2024},
  publisher = {Elsevier}
}
```
