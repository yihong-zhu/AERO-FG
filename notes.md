# 2D Compressible Navier-Stokes Solver with Finite Volume Method on Unstructured Meshes

## Governing Equations
The 2D compressible Navier-Stokes equations can be expressed in conservative form as follows:
$$\frac{\partial \mathbf{U}}{\partial t} + \nabla \cdot \mathbf{F}(\mathbf{U}) = \mathbf{S}(\mathbf{U})$$
where $\mathbf U$ is the vector of conserved variables, $\mathbf{F}(\mathbf{U}) = \mathbf F^c(\mathbf U) - \mathbf F^v(\mathbf U, \nabla \mathbf U)$ is the flux tensor (convective minus viscous), and $\mathbf{S}(\mathbf{U})$ represents source terms.

$$\mathbf U = \begin{bmatrix}
    \rho \\
    \rho u \\
    \rho v \\
    \rho E
\end{bmatrix} \qquad \mathbf F(\mathbf U) = \underbrace{\begin{bmatrix}
    \rho u & \rho v \\
    \rho u^2 + p & \rho uv \\
    \rho uv & \rho v^2 + p \\
    (\rho E + p)u & (\rho E + p)v
\end{bmatrix}}_{\mathbf F^c} - \underbrace{\begin{bmatrix}
    0 & 0 \\
    \tau_{xx} & \tau_{xy} \\
    \tau_{yx} & \tau_{yy} \\
    u\tau_{xx} + v\tau_{xy} - q_x & u\tau_{yx} + v\tau_{yy} - q_y
\end{bmatrix}}_{\mathbf F^v} \qquad \mathbf S(\mathbf U) = \begin{bmatrix}
    0 \\
    \rho f_x \\
    \rho f_y \\
    \rho (u f_x + v f_y) + \rho \dot q
\end{bmatrix} $$

We assume Newtonian fluid (Stokes hypothesis), and the viscous stress tensor $\tau$ is given by:
$$\tau_{xx} = 2\mu \left(\frac{\partial u}{\partial x} - \frac{1}{3}\nabla \cdot \vec u\right) \qquad
\tau_{yy} = 2\mu \left(\frac{\partial v}{\partial y} - \frac{1}{3}\nabla \cdot \vec u\right) \qquad
\tau_{xy} = \tau_{yx} = \mu \left(\frac{\partial u}{\partial y} + \frac{\partial v}{\partial x}\right)$$

The heat flux vector $\mathbf q = (q_x, q_y)$ is defined by Fourier's law:
$$\mathbf q = - \kappa \nabla T$$

The $f_x$ and $f_y$ terms represent body forces, and $\dot q$ represents volumetric heat sources (per unit mass).

### Key assumptions
- Calorically perfect ideal gas: $p = \rho R T$, $\quad p = (\gamma - 1) \left( \rho E - \frac{1}{2} \rho(u^2+v^2) \right)$
- Constant viscosity $\mu$ and constant Prandtl number: $\kappa = \dfrac{c_p \mu}{\Pr}$, $\quad c_p = \dfrac{\gamma R}{\gamma - 1}$
- No body forces ($f_x = f_y = 0$)
- No volumetric heat sources ($\dot q = 0$)

Therefore, $\mathbf S(\mathbf U) = \mathbf 0$. The governing equation becomes:
$$\frac{\partial \mathbf{U}}{\partial t} + \nabla \cdot \mathbf{F}(\mathbf{U}) = 0$$

## Numerical Scheme
Vertex-based finite volume method on triangular meshes with median-dual control volumes (AA214 Ch. 7, slides 48–62), discretized in space first (method of lines):
- nodal gradients: least squares (as in AERO-F)
- convective flux: $\beta$-MUSCL reconstruction with the Venkatakrishnan limiter, then the Roe-linearized Riemann solver of slide 61 ("Method #2")
- viscous flux: least-squares nodal gradients with edge correction
- time integration: Heun (SSP-RK2) with a fixed time step

### Dual Cells
The dual cell $C_i$ of vertex $i$ is obtained by connecting, in each triangle $\tau_{ijk}$ attached to $i$, the centroid $G_{ijk}$ to the edge midpoints $M_{ij}$ and $M_{ik}$. The cell edge $\partial C_{ij}$ attached to edge $ij$ consists of the two segments $M_{ij}G_{ijk}$ and $M_{ij}G_{ijn}$, with lengths $l^{(1)}$, $l^{(2)}$ and outward unit normals $\nu^{(1)}_{ij}$, $\nu^{(2)}_{ij}$. At wall, inlet, and outlet boundaries, one obtains half dual cells; each boundary edge gives half of itself (length $l_b$, outward unit normal $\nu_b$) to each of its two end vertices.

![dual cell](ref/dualcell.png)
![dual cell at wall](ref/dualcellatwall.png)

$$\|C_i\| = \sum_{\tau \ni i} \frac{|\tau|}{3} \qquad
\tilde\nu_{ij} = \int_{\partial C_{ij}} \nu_{ij} \; d\Gamma = l^{(1)}\nu^{(1)}_{ij} + l^{(2)}\nu^{(2)}_{ij} \qquad
\nu^\circ_{ij} = \frac{\tilde\nu_{ij}}{\|\tilde\nu_{ij}\|_2} \qquad
\tilde\nu_{ji} = -\tilde\nu_{ij}$$

### Mesh Numbering
The figure shows how `Mesh` numbers vertices, triangles, edges, and boundary half-edges, on the unit-square example of `main.cpp` (script: `ref/meshNumbering.py`).
- **Vertices** $i$ are the columns of `xy`; **triangles** $t$ are the columns of `tri`; the dual cell $C_i$ belongs to vertex $i$.
- **Edges** $e$ (columns of `edge`) are numbered in the order they are first met while looping over the triangles and their local edges $(0,1), (1,2), (2,0)$. Each edge is stored once as $[i, j]$ with $i < j$, and `nu.col(e)` $= \tilde\nu_{ij}$ points from $C_i$ into $C_j$ (outward for $C_i$, inward for $C_j$).
- **Boundary half-edges** $b$: boundary edge $k$ (column $k$ of `bEdge`, traversed counterclockwise, $p \to q$) gives half-edge $2k$ to vertex $p$ and $2k+1$ to vertex $q$; both carry the same outward `bNu` $= \tfrac12 (\Delta y, -\Delta x)$.
- Closure: for every $C_i$, $\sum_{e: i = \text{edge}(0,e)} \tilde\nu_e - \sum_{e: i = \text{edge}(1,e)} \tilde\nu_e + \sum_{b: \text{bNode}(b) = i} \text{bNu}_b = 0$.

![mesh numbering](ref/meshNumbering.png)

### Semi-Discrete Form
Integrating over $C_i$, applying the divergence theorem, and using one quadrature point at $M_{ij}$ on each cell edge (slides 52–56) gives
$$\frac{d \mathbf U_i}{dt} = \mathbf L_i(\mathbf U) = -\frac{1}{\|C_i\|} \left[ \sum_{j \in \mathcal N(i)} \left( \hat{\mathbf F}^c_{ij} - \hat{\mathbf F}^v_{ij} \right) + \sum_{b \in \partial C_i \cap \partial \Omega} \hat{\mathbf F}_b \, l_b \right]$$
where $\mathbf U_i$ is the average of $\mathbf U$ over $C_i$ and $\mathcal N(i)$ is the set of vertices connected to $i$ by an edge. Since $\hat{\mathbf F}_{ji} = -\hat{\mathbf F}_{ij}$, the scheme is conservative (slide 62).

### Gradients
Nodal gradients of $\phi \in \{\rho, u, v, p, T\}$ are computed by least squares over the edges attached to vertex $i$, with $\Delta \mathbf x_{ij} = \mathbf x_j - \mathbf x_i$:
$$\nabla \phi_i = \arg\min_{\mathbf g} \sum_{j \in \mathcal N(i)} w_{ij}^2 \left( \phi_j - \phi_i - \mathbf g \cdot \Delta \mathbf x_{ij} \right)^2
\quad \Longrightarrow \quad
\nabla \phi_i = \mathbf M_i^{-1} \sum_{j \in \mathcal N(i)} w_{ij}^2 \, (\phi_j - \phi_i) \, \Delta \mathbf x_{ij} \qquad
\mathbf M_i = \sum_{j \in \mathcal N(i)} w_{ij}^2 \, \Delta \mathbf x_{ij} \Delta \mathbf x_{ij}^T$$
where $w_{ij} = 1$ (ordinary least squares, AERO-F default) or $w_{ij} = 1 / \|\Delta \mathbf x_{ij}\|_2^2$ (weighted). $\mathbf M_i$ ($2 \times 2$) depends only on the mesh and is precomputed. The gradient is exact for linear fields at every vertex with at least two non-collinear neighbors, including boundary vertices.

### Convective Flux
**$\beta$-MUSCL reconstruction** (as in AERO-F). The primitive variables $\mathbf V = (\rho, u, v, p)$ are extrapolated to $M_{ij}$ from both sides of the edge, blending the edge difference and the nodal gradient:
$$\mathbf V^L_{ij} = \mathbf V_i + \left( \tfrac{1}{2} - \beta \right) (\mathbf V_j - \mathbf V_i) + \beta \, \Phi_i \nabla \mathbf V_i \cdot \Delta \mathbf x_{ij} \qquad
\mathbf V^R_{ij} = \mathbf V_j - \left( \tfrac{1}{2} - \beta \right) (\mathbf V_j - \mathbf V_i) - \beta \, \Phi_j \nabla \mathbf V_j \cdot \Delta \mathbf x_{ij}$$
$\beta = 1/2$ uses the nodal gradient only; $\beta = 1/3$ is the AERO-F default. As in AERO-F, the limiter $\Phi$ multiplies only the nodal gradient; the edge-difference term is not limited.

**Venkatakrishnan limiter** (Venkatakrishnan, 1995, as in AERO-F), applied to each component of $\mathbf V$ separately. With $\Delta_2 = V^L_{ij} - V_i$ evaluated with $\Phi_i = 1$ (the unlimited increment from $i$ toward $M_{ij}$; for vertex $j$, $\Delta_2 = V^R_{ij} - V_j$ with $\Phi_j = 1$), and $V_i^{\max}$, $V_i^{\min}$ the extreme values over $i$ and its neighbors $\mathcal N(i)$:
$$\Phi_i = \min \Big( 1, \; \min_{j \in \mathcal N(i)} \Phi_{ij} \Big) \qquad
\Phi_{ij} = \begin{cases}
\dfrac{\Delta_1^2 + \varepsilon^2 + 2 \Delta_1 \Delta_2}{\Delta_1^2 + 2 \Delta_2^2 + \Delta_1 \Delta_2 + \varepsilon^2} & \Delta_2 \neq 0 \\
1 & \Delta_2 = 0
\end{cases} \qquad
\Delta_1 = \begin{cases}
V_i^{\max} - V_i & \Delta_2 > 0 \\
V_i^{\min} - V_i & \Delta_2 < 0
\end{cases}$$
where $\varepsilon^2 = (K h_i)^3$ with $h_i = \sqrt{4 \|C_i\| / \pi}$ the diameter of the circle of area $\|C_i\|$ (2D analog of AERO-F's sphere diameter $(6\,\mathrm{vol}_i/\pi)^{1/3}$), and $K = 0.1$ (AERO-F default).

**Roe-linearized Riemann solver (slide 61, Method #2).** Along $\mathbf n = \nu^\circ_{ij}$, with normal velocity $v_n = u n_x + v n_y$ and tangential velocity $\mathbf v_t = \mathbf v - v_n \mathbf n$, each side is compressed to the 1D state
$$\mathbf w = \begin{bmatrix} \rho \\ \rho v_n \\ \dfrac{p}{\gamma - 1} + \dfrac{1}{2} \rho v_n^2 \end{bmatrix} \qquad h = \frac{\gamma}{\gamma - 1} \frac{p}{\rho} + \frac{1}{2} v_n^2$$
Roe averages, eigenvalues, and right eigenvectors of the 1D Roe matrix:
$$\tilde v_n = \frac{\sqrt{\rho_L} v_{n,L} + \sqrt{\rho_R} v_{n,R}}{\sqrt{\rho_L} + \sqrt{\rho_R}} \qquad
\tilde h = \frac{\sqrt{\rho_L} h_L + \sqrt{\rho_R} h_R}{\sqrt{\rho_L} + \sqrt{\rho_R}} \qquad
\tilde c = \sqrt{(\gamma - 1) \left( \tilde h - \frac{1}{2} \tilde v_n^2 \right)}$$
$$\lambda_1 = \tilde v_n + \tilde c, \quad \lambda_2 = \tilde v_n, \quad \lambda_3 = \tilde v_n - \tilde c \qquad
\mathbf R = \begin{bmatrix} \mathbf r_1 & \mathbf r_2 & \mathbf r_3 \end{bmatrix} = \begin{bmatrix}
1 & 1 & 1 \\
\tilde v_n + \tilde c & \tilde v_n & \tilde v_n - \tilde c \\
\tilde h + \tilde v_n \tilde c & \frac{1}{2} \tilde v_n^2 & \tilde h - \tilde v_n \tilde c
\end{bmatrix}$$
Wave strengths $\delta \boldsymbol \xi = \mathbf R^{-1} (\mathbf w_R - \mathbf w_L)$, with the closed-form inverse ($\det \mathbf R = -2\tilde c^3/(\gamma-1)$, exact because $\tilde c^2 = (\gamma-1)(\tilde h - \frac12 \tilde v_n^2)$):
$$\mathbf R^{-1} = \begin{bmatrix}
\frac{g \tilde v_n^2}{4} - \frac{\tilde v_n}{2\tilde c} & \frac{1}{2\tilde c} - \frac{g \tilde v_n}{2} & \frac{g}{2} \\
1 - \frac{g \tilde v_n^2}{2} & g \tilde v_n & -g \\
\frac{g \tilde v_n^2}{4} + \frac{\tilde v_n}{2\tilde c} & -\frac{1}{2\tilde c} - \frac{g \tilde v_n}{2} & \frac{g}{2}
\end{bmatrix} \qquad g = \frac{\gamma - 1}{\tilde c^2}$$
and the solution of the linearized Riemann problem at $x/t = 0$:
$$\mathbf w^* = \begin{cases}
\mathbf w_L & \lambda_3 > 0 \\
\mathbf w_L + \delta \xi_3 \, \mathbf r_3 & \lambda_3 \le 0 < \lambda_2 \\
\mathbf w_R - \delta \xi_1 \, \mathbf r_1 & \lambda_2 \le 0 < \lambda_1 \\
\mathbf w_R & \lambda_1 \le 0
\end{cases}$$

**Harten–Hyman entropy fix** (optional, `Params::entropyFix`; Harten and Hyman, *J. Comput. Phys.* 50, 235–269, 1983, Appendix A). The linearized solution replaces every wave by a jump moving at its Roe speed (their Eqs. (A.3c), (A.4)), so a transonic rarefaction becomes an entropy-violating expansion shock at the sonic point: a jump whose characteristics point away from it on both sides, which fails the entropy condition (Harten, Hyman and Lax, *Comm. Pure Appl. Math.* 29, 297–322, 1976, Eq. (1.6); their Eqs. (3.5)–(3.7) give the scalar example of such a stationary expansion shock). Harten and Hyman replace the jump of wave $k$ by a fan between the speeds $\lambda_k - \delta_k$ and $\lambda_k + \delta_k$ holding one constant state, which conservation fixes to the average of the states on either side, i.e. the midpoint of the jump (their Eqs. (A.5)–(A.6)). The fan width measures how far the wave speed spreads between the outer states (their Eq. (A.12b)):
$$\delta_3 = \max\left(0, \; \lambda_3 - (v_{n,L} - c_L), \; (v_{n,R} - c_R) - \lambda_3\right) \qquad
\delta_1 = \max\left(0, \; \lambda_1 - (v_{n,L} + c_L), \; (v_{n,R} + c_R) - \lambda_1\right)$$
with $c = \sqrt{\gamma p / \rho}$ of each side and $\lambda_k$ the Roe-averaged eigenvalues above; $\delta_k = 0$ for a shock. When the fan straddles $x/t = 0$, $\mathbf w^*$ is the midpoint of that jump:
$$\mathbf w^* = \begin{cases}
\mathbf w_L + \tfrac12 \, \delta \xi_3 \, \mathbf r_3 & \lambda_2 > 0 \text{ and } |\lambda_3| < \delta_3 \\
\mathbf w_R - \tfrac12 \, \delta \xi_1 \, \mathbf r_1 & \lambda_2 \le 0 \text{ and } |\lambda_1| < \delta_1
\end{cases}$$
and the four cases above otherwise. In flux-difference form this is their Eq. (2.14): $|\lambda_k|$ replaced by $\delta_k$ when $|\lambda_k| < \delta_k$. Harten and Hyman number the eigenvalues in increasing order (their Eq. (B.2)), so their $a_1 = \tilde v_n - \tilde c$ is our $\lambda_3$. Unlike their Eq. (A.12), which applies the fix to every field, it is applied here to the acoustic waves only: the contact ($\lambda_2 = v_n$) is linearly degenerate and cannot form a fan, and $\delta_2 = \max(0, \tilde v_n - v_{n,L}, v_{n,R} - \tilde v_n)$ would smear contacts near $\tilde v_n = 0$. In a 1D first-order run of Toro's Test 1 (a sonic rarefaction, 200 cells), the largest cell-to-cell jump in $u$ inside the fan drops from 0.42 (expansion shock) to 0.07 with the fix. The fix is off by default; none of the test cases contains a transonic rarefaction, and the shock tube is compared with the old code, which has no fix.

Expansion back to 2D with the averaged tangential velocity, and the numerical flux:
$$\rho^* = w^*_1 \qquad
\mathbf v^* = \frac{w^*_2}{w^*_1} \mathbf n + \frac{1}{2} \left( \mathbf v_{t,L} + \mathbf v_{t,R} \right) \qquad
(\rho E)^* = w^*_3 - \frac{(w^*_2)^2}{2 w^*_1} + \frac{1}{2} \rho^* \|\mathbf v^*\|^2$$
$$\hat{\mathbf F}^c_{ij} = \mathbf F^c(\mathbf U^*) \cdot \nu^\circ_{ij} \; \|\tilde\nu_{ij}\|_2$$

### Viscous Flux
The gradient at $M_{ij}$ is the average of the (unlimited) nodal gradients, corrected along the edge to suppress odd-even decoupling, with $\mathbf t_{ij} = (\mathbf x_j - \mathbf x_i) / L_{ij}$ and $L_{ij} = \|\mathbf x_j - \mathbf x_i\|_2$:
$$\nabla \phi_{ij} = \overline{\nabla \phi} - \left( \overline{\nabla \phi} \cdot \mathbf t_{ij} - \frac{\phi_j - \phi_i}{L_{ij}} \right) \mathbf t_{ij} \qquad
\overline{\nabla \phi} = \frac{1}{2} \left( \nabla \phi_i + \nabla \phi_j \right) \qquad \phi \in \{u, v, T\}$$
$\tau$ and $\mathbf q$ are evaluated from these gradients, $u, v$ in the energy term are taken as $\frac{1}{2}(u_i + u_j)$, $\frac{1}{2}(v_i + v_j)$, and
$$\hat{\mathbf F}^v_{ij} = \mathbf F^v \cdot \tilde\nu_{ij}$$

### Boundary Conditions
- **Wall:** $\hat{\mathbf F}_b = (0, \; p_i \nu_{b,x}, \; p_i \nu_{b,y}, \; 0)^T$; no viscous boundary flux. If $\mu > 0$ the wall is no-slip and adiabatic: after each RK stage, set $\rho u = \rho v = 0$ at wall vertices (keeping $\rho$ and $\rho E$), which replaces the momentum equation there by $\mathbf v = 0$; then $\boldsymbol\tau \cdot \mathbf v = 0$ and $\mathbf q \cdot \nu_b = 0$, so the energy flux has no viscous part. If $\mu = 0$ this step is skipped, the viscous flux vanishes everywhere, and the same flux gives an inviscid slip wall.
- **Inlet and Outlet:** Steger–Warming far-field flux (AA214 Ch. 8, slides 43–44; AERO-F `f77src/boundflux5.f`), with the flux Jacobian $A(\mathbf U, \nu_b) = \partial (\mathbf F^c \cdot \nu_b) / \partial \mathbf U$ frozen at the vertex state:
$$\hat{\mathbf F}_b = \left[ A^+(\mathbf U_i, \nu_b)\, \mathbf U_i + A^-(\mathbf U_i, \nu_b)\, \mathbf U_{\text{ext}} \right] l_b, \qquad A^\pm = R \Lambda^\pm R^{-1}, \quad \lambda^\pm = \max/\min(\lambda, 0)$$
The two types use the same flux and differ only in the exterior state:
  - **Inlet** (known far field): $\mathbf U_{\text{ext}} = \mathbf U(\mathbf V_{\text{inlet}})$, a fixed free stream. Valid on any face where the exterior is free stream, outflow faces included, since there $A^-$ takes only the incoming wave from it; the isentropic vortex uses it on all four sides.
  - **Outlet** (pressure outlet): $\mathbf V_{\text{ext}} = (\rho_i, u_i, v_i, p_{\text{outlet}})$, the vertex's own state with the back pressure. Only for faces the flow leaves with an unknown exterior state, e.g. a boundary layer or wake crossing the boundary. At a subsonic outflow face, the one incoming acoustic wave then carries $p_{\text{outlet}} - p_i$ alone. With a free-stream $\mathbf U_{\text{ext}}$ instead, it would impose the free-stream invariant $p - \rho c\, v_n$ inside the boundary layer. On the flat plate, that drove the near-wall $u$ at $x = L$ toward $U_\infty$ and raised $C_f\sqrt{Re_x}$ by 3% at $x = 0.5$ and 12% at $x = 0.75$. At inflow faces the pressure outlet is ill posed: the entropy and shear waves bring the vertex's own $\rho, \mathbf v$ back in, so nothing pins them. With all sides Outlet, the vortex drifted at $nx = 201$ and diverged at $nx = 401$.

$A^+$ carries the waves leaving the domain from the interior state and $A^-$ the waves entering it from the exterior state, so the number and combination of imposed quantities follow from characteristic theory (outward $\nu_b$; in 2D, $v_n$ has multiplicity 2: entropy and shear):

| boundary | $v_n$ (×2) | $v_n + c$ | $v_n - c$ | quantities taken from $\mathbf U_{\text{ext}}$ |
|---|---|---|---|---|
| supersonic inflow | $<0$ | $<0$ | $<0$ | 4 |
| subsonic inflow | $<0$ | $>0$ | $<0$ | 3 |
| subsonic outflow | $>0$ | $>0$ | $<0$ | 1 |
| supersonic outflow | $>0$ | $>0$ | $>0$ | 0, so $\hat{\mathbf F}_b = \mathbf F^c(\mathbf U_i) \cdot \nu_b \, l_b$ exactly |

Closed forms, all quantities at the vertex state ($\rho, u, v, p, c, H = (\rho E + p)/\rho$, $v_n = \mathbf v \cdot \nu_b$, $q^2 = u^2 + v^2$, $\lambda_0 = v_n$, $\lambda_\pm = v_n \pm c$). By homogeneity, $A^+ \mathbf U_i$ is the Steger–Warming split flux:
$$A^+ \mathbf U_i = \frac{\rho}{2\gamma}\begin{bmatrix}
2(\gamma-1)\lambda_0^+ + \lambda_+^+ + \lambda_-^+ \\
2(\gamma-1)\lambda_0^+ u + \lambda_+^+ (u + c\,\nu_{b,x}) + \lambda_-^+ (u - c\,\nu_{b,x}) \\
2(\gamma-1)\lambda_0^+ v + \lambda_+^+ (v + c\,\nu_{b,y}) + \lambda_-^+ (v - c\,\nu_{b,y}) \\
(\gamma-1)\lambda_0^+ q^2 + \lambda_+^+ (H + c\, v_n) + \lambda_-^+ (H - c\, v_n)
\end{bmatrix}$$
and, with $\mathbf U_{\text{ext}} = (\hat\rho, \hat m_x, \hat m_y, \hat E)$,
$$a = \lambda_0^- - \tfrac12(\lambda_+^- + \lambda_-^-), \quad b = \tfrac12(\lambda_-^- - \lambda_+^-), \quad
x_1 = \frac{\gamma-1}{c}\left(-\tfrac12 q^2 \hat\rho + u \hat m_x + v \hat m_y - \hat E\right), \quad
x_2 = v_n \hat\rho - \nu_{b,x} \hat m_x - \nu_{b,y} \hat m_y$$
$$f = \frac{a x_1 + b x_2}{c}, \quad g = b x_1 + a x_2, \qquad
A^- \mathbf U_{\text{ext}} = \lambda_0^- \mathbf U_{\text{ext}} + \begin{bmatrix} f \\ u f + \nu_{b,x}\, g \\ v f + \nu_{b,y}\, g \\ H f + v_n\, g \end{bmatrix}$$
Both closed forms were checked against $R\Lambda^\pm R^{-1}$ built by Sylvester's formula over 2000 random states and normals (max error $3\times10^{-14}$ relative to $\|\mathbf U\|_\infty$). Exact limits: $\hat{\mathbf F}_b(\mathbf U, \mathbf U) = \mathbf F^c(\mathbf U)\cdot\nu_b\, l_b$ for any state, and supersonic outflow gives $\mathbf F^c(\mathbf U_i)\cdot\nu_b\, l_b$ whatever $\mathbf U_{\text{ext}}$ is. At a supersonic inflow the flux is $A(\mathbf U_i)\mathbf U_{\text{ext}}$, which equals $\mathbf F^c(\mathbf U_{\text{ext}})\cdot\nu_b$ once $\mathbf U_i = \mathbf U_{\text{ext}}$. The vertex state is used without reconstruction, and no viscous flux is added. Unlike the Roe flux, no entropy fix is involved.

### Time Integration
Heun's method (SSP-RK2) with a fixed time step $\Delta t$:
$$\mathbf U^* = \mathbf U^n + \Delta t \, \mathbf L(\mathbf U^n) \qquad
\mathbf U^{n+1} = \frac{1}{2} \mathbf U^n + \frac{1}{2} \left( \mathbf U^* + \Delta t \, \mathbf L(\mathbf U^*) \right)$$
$\Delta t$ is set by the user and must satisfy the convective and viscous stability limits, $\Delta t \lesssim \min_i \dfrac{h_i}{\|\mathbf v_i\| + c_i}$ and $\Delta t \lesssim \min_i \dfrac{\rho_i h_i^2}{\mu \max(4/3, \, \gamma/\Pr)}$ (momentum and thermal diffusion).
