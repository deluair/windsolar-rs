# Mathematical Specification: `windsolar-rs`

**Version:** 0.1.0  
**Target Precision:** IEEE-754 binary64 (`f64`), parity tolerance $\le 10^{-8}$ (absolute/relative where specified)  
**Scope:** Deterministic solar resource & PVWatts v5 physics, 2-parameter Weibull wind MLE, IEC 61400-12-1 cubic-spline turbine power curves, Jensen/Katic wake-loss aerodynamics, merchant capture-price/value-factor economics, and 30-year block-bootstrap P50/P90/P99 revenue risk across 500 sites ($4.38 \times 10^6$ site-hours).

---

## 0. Conventions, Units, and Numerical Stability

### 0.1 Physical Constants and Coordinate Conventions

| Symbol | Constant Name | Value | Units | Primary Source |
|---|---|---|---|---|
| $G_{\text{sc}}$ | Solar constant | $1367.0$ | $\text{W}\,\text{m}^{-2}$ | Duffie & Beckman (2013), Eq. 1.4.1a (configurable; ASTM E490 = $1366.1$) |
| $P_0$ | Standard sea-level pressure | $101325.0$ | $\text{Pa}$ | U.S. Standard Atmosphere (1976) |
| $\rho_0$ | Standard dry air density | $1.225$ | $\text{kg}\,\text{m}^{-3}$ | IEC 61400-12-1 (2017) |
| $R_d$ | Specific gas constant for dry air | $287.058$ | $\text{J}\,\text{kg}^{-1}\,\text{K}^{-1}$ | WMO / Ideal Gas Law |
| $T_{\text{ref}}$ | PV STC reference cell temperature | $25.0$ | $^\circ\text{C}$ | Dobos (2014), NREL PVWatts v5 |
| $G_{\text{ref}}$ | PV STC reference irradiance | $1000.0$ | $\text{W}\,\text{m}^{-2}$ | Dobos (2014), NREL PVWatts v5 |
| $\eta_{\text{inv,ref}}$ | PVWatts v5 reference inverter efficiency | $0.9637$ | dimensionless | Dobos (2014), Eq. 11 |

- **Angular convention:** All internal trigonometric computations operate in radians (`f64`). Public input/output interfaces document degrees (`_deg`) vs radians (`_rad`) explicitly.
- **Azimuth convention:** Both solar azimuth $\gamma_s$ and surface/array azimuth $\gamma_p$ are measured **clockwise from True North** in $[0, 2\pi)$ ($0^\circ = \text{N},\; 90^\circ = \text{E},\; 180^\circ = \text{S},\; 270^\circ = \text{W}$). Meteorological wind direction $\theta_w \in [0, 360^\circ)$ denotes the azimuth **from which** the wind blows, measured clockwise from True North.
- **Geographic coordinates:** Latitude $\phi \in [-90^\circ, 90^\circ]$ (North positive), longitude $\lambda \in [-180^\circ, 180^\circ]$ (East positive), elevation $z \ge -500\ \text{m}$.

### 0.2 Numerical Stability Primitives

1. **Compensated summation (Neumaier 1974):** All hourly totals over $T = 8{,}760$ hours per site and $S \times T = 4.38 \times 10^6$ site-hours use Kahan–Babuška–Neumaier summation:
   $$t = s + x_i, \qquad c \leftarrow c + \begin{cases}(s - t) + x_i, & |s| \ge |x_i| \\ (x_i - t) + s, & |s| < |x_i|\end{cases}, \qquad s \leftarrow t$$
   eliminating $O(T \varepsilon_{\text{mach}})$ drift when accumulating large revenues or irradiance totals.
2. **Online moments (Welford 1962):** Means, variances, and covariances use Welford's one-pass recurrence with exact Bessel degrees-of-freedom ($n-1$ for sample variance, $n$ for population variance where exact identities require it, explicitly noted below).
3. **Log-sum-exp stabilization:** For Weibull MLE profile likelihood and weights $w_i(k) \propto v_i^k$, all exponentials shift by $m = \max_i \ln v_i$ so $\exp(k(\ln v_i - m)) \in (0, 1]$, preventing overflow/underflow for arbitrary $k$ and $v_i$.
4. **Domain clamps and finite guards:** Every public estimator validates finiteness (`x.is_finite()`) and physical bounds before computation, clamping trigonometric dot products to $[-1, 1]$ before `acos`/`asin`, and returning `Result<T, WindsolarError>` with zero panics (`unwrap`/`expect` forbidden).

---

## 1. Astronomical Solar Position & Air Mass

**Primary References:** Spencer (1971); Iqbal (1983, Ch. 1); Kasten & Young (1989); Bennett (1982); Duffie & Beckman (2013, Ch. 1).

### 1.1 Fractional Day Angle and Orbital Equations

Given day of year $n \in \{1, \dots, 366\}$ and UTC hour $h_{\text{UTC}} \in [0, 24)$, define the fractional day angle $B \in [0, 2\pi)$:
$$B = \frac{2\pi}{365}\left(n - 1 + \frac{h_{\text{UTC}} - 12}{24}\right)$$
*(An integer-day mode $B_{\text{int}} = \frac{2\pi(n - 1)}{365}$ is also documented for coarse daily tables; the default hourly solver uses the fractional form above for continuous diurnal smoothness.)*

1. **Orbital eccentricity correction factor** $E_0 = (r_0 / r)^2$ (Spencer 1971; Iqbal 1983, Eq. 1.2.2):
   $$E_0 = 1.000110 + 0.034221\cos B + 0.001280\sin B + 0.000719\cos(2B) + 0.000077\sin(2B)$$
   Extraterrestrial normal irradiance:
   $$G_{\text{on}} = G_{\text{sc}}\, E_0$$

2. **Solar declination** $\delta$ in radians (Spencer 1971; Iqbal 1983, Eq. 1.3.1):
   $$\delta = 0.006918 - 0.399912\cos B + 0.070257\sin B - 0.006758\cos(2B) + 0.000907\sin(2B) - 0.002697\cos(3B) + 0.001480\sin(3B)$$

3. **Equation of Time** $\text{EoT}$ in minutes (Duffie & Beckman 2013, Eq. 1.5.3):
   $$\text{EoT} = 229.18\Big(0.000075 + 0.001868\cos B - 0.032077\sin B - 0.014615\cos(2B) - 0.04089\sin(2B)\Big)$$
   *(Note: Duffie & Beckman 2013 prints the $\sin(2B)$ coefficient as $-0.04089$; Spencer's 1971 original prints $-0.040849$, differing by $<0.56\ \text{s}$. We fix $-0.04089$ to match Duffie & Beckman 2013 exactly.)*

### 1.2 True Solar Time, Hour Angle, Zenith, and Azimuth

1. **True Solar Time** (minutes from midnight) and **Solar Hour Angle** $\omega$ (radians, negative before solar noon, zero at solar noon, positive after solar noon):
   $$\text{TST} = 60\,h_{\text{UTC}} + 4\,\lambda + \text{EoT}$$
   $$\omega_{\text{raw}} = \frac{\pi}{180}\left(\frac{\text{TST}}{4} - 180\right), \qquad \omega = \operatorname{wrap}_{(-\pi,\,\pi]}(\omega_{\text{raw}})$$
   where $\operatorname{wrap}_{(-\pi,\pi]}(x) = ((x + \pi) \bmod 2\pi) - \pi$ (mapping $-\pi$ to $+\pi$).

2. **Geometric Solar Zenith** $\theta_z \in [0, \pi]$ and **Elevation** $\alpha_s = \frac{\pi}{2} - \theta_z$ (Duffie & Beckman 2013, Eq. 1.6.5):
   $$\cos\theta_z = \operatorname{clamp}\!\big(\sin\phi\sin\delta + \cos\phi\cos\delta\cos\omega,\; -1,\; 1\big), \qquad \theta_z = \arccos(\cos\theta_z)$$

3. **Solar Azimuth** $\gamma_s \in [0, 2\pi)$ clockwise from True North:
   Using the exact spherical-trigonometry identity where $\cos\phi$ cancels analytically (eliminating polar singularities at $|\phi| = 90^\circ$):
   $$y_s = -\cos\delta\sin\omega, \qquad x_s = \cos\phi\sin\delta - \sin\phi\cos\delta\cos\omega$$
   $$\gamma_s = \begin{cases} \pi, & \sqrt{x_s^2 + y_s^2} < 10^{-15} \text{ (sun at exact zenith/nadir)} \\ \operatorname{atan2}(y_s, x_s) \bmod 2\pi, & \text{otherwise} \end{cases}$$

### 1.3 Atmospheric Refraction and Air Mass

1. **Pressure from elevation** (when station barometric pressure $P$ is not provided; U.S. Standard Atmosphere 1976):
   $$P(z) = P_0 \left(1 - 2.25577 \times 10^{-5}\, z\right)^{5.25588}$$

2. **Atmospheric refraction** (Bennett 1982; optional via `RefractionModel::{None, Bennett}`):
   For geometric solar elevation $\alpha_{s,\deg} > -0.575^\circ$:
   $$R_{\text{arcmin}} = \max\!\left(0,\; \frac{1.02}{\tan\!\left(\frac{\pi}{180}\left[\alpha_{s,\deg} + \frac{10.3}{\alpha_{s,\deg} + 5.11}\right]\right)} \cdot \frac{P}{101000} \cdot \frac{283.15}{273.15 + T_{\text{air}}}\right)$$
   $$\theta_{z,\text{app}} = \max\!\left(0,\; \theta_z - \frac{\pi}{180}\cdot\frac{R_{\text{arcmin}}}{60}\right)$$
   *(Clamping $R_{\text{arcmin}} \ge 0$ eliminates Bennett's tiny $-0.002'$ negative overshoot for $\alpha_{s,\deg} > 89.89^\circ$, guaranteeing $0 \le \theta_{z,\text{app}} \le \theta_z$ everywhere.)*
   When `RefractionModel::None`, $\theta_{z,\text{app}} = \theta_z$. For $\alpha_{s,\deg} \le -0.575^\circ$, $\Delta\alpha_{\text{ref}} = 0$.

3. **Relative and Absolute Air Mass** (Kasten & Young 1989):
   For $\theta_{z,\text{app},\deg} < 90^\circ$:
   $$AM_r = \frac{1}{\cos\theta_{z,\text{app}} + 0.50572\,\left(96.07995 - \theta_{z,\text{app},\deg}\right)^{-1.6364}}, \qquad AM_a = AM_r \cdot \frac{P}{P_0}$$
   At night ($\theta_{z,\text{app},\deg} \ge 90^\circ$), air mass is undefined and returned as `None` (no `NaN` propagation).

**Complexity:** $O(1)$ per timestamp; $O(S T)$ across $S$ sites and $T$ hours.

---

## 2. DNI / DHI Irradiance Decomposition

**Primary References:** Erbs, Klein & Duffie (1982); Maxwell (1987, NREL SERI/TR-215-3087); Duffie & Beckman (2013, Section 2.10).

Given horizontal global irradiance $\text{GHI} \ge 0$ ($\text{W}\,\text{m}^{-2}$), extraterrestrial normal irradiance $G_{\text{on}} > 0$, and solar zenith $\theta_z$:

### 2.1 Clearness Index and Horizon Guard

Define a horizon cutoff $\mu_{\min} = \cos\theta_{z,\max}$ (default $\mu_{\min} = 0.065$, i.e. $\theta_{z,\max} \approx 86.27^\circ$, matching Duffie & Beckman / NREL twilight guards to prevent division-by-near-zero DNI spikes).
- If $\text{GHI} \le 0$ or $\cos\theta_z \le 0$: return $\text{DNI} = 0,\; \text{DHI} = 0,\; k_t = 0,\; k_d = 0,\; k_n = 0$.
- For $\cos\theta_z > 0$, set effective cosine $\mu = \max(\cos\theta_z, \mu_{\min})$, horizontal extraterrestrial irradiance $G_0 = G_{\text{on}}\mu$, and clamped clearness index:
  $$k_t = \operatorname{clamp}\!\left(\frac{\text{GHI}}{G_0},\; 0,\; 1\right)$$

### 2.2 Erbs, Klein & Duffie (1982) Correlation

The diffuse fraction $k_d = \text{DHI} / \text{GHI}$ is piecewise polynomial in $k_t$ (Duffie & Beckman 2013, Eq. 2.10.1):
$$k_d(k_t) = \begin{cases}
1.0 - 0.09\,k_t, & 0 \le k_t \le 0.22 \\[4pt]
0.9511 - 0.1604\,k_t + 4.388\,k_t^2 - 16.638\,k_t^3 + 12.336\,k_t^4, & 0.22 < k_t \le 0.80 \\[4pt]
0.165, & k_t > 0.80
\end{cases}$$
evaluated via Horner's method for minimal floating-point rounding error. Then:
$$\text{DHI} = k_d \cdot \text{GHI}, \qquad \text{DNI}_{\text{raw}} = \frac{\text{GHI} - \text{DHI}}{\mu}$$
Physical beam ceiling & closure enforcement: if $\text{DNI}_{\text{raw}} > G_{\text{on}}$ (possible at extreme twilight), optionally cap $\text{DNI} = \min(\text{DNI}_{\text{raw}}, G_{\text{on}})$ and recompute $\text{DHI} = \max(0, \text{GHI} - \text{DNI}\cos\theta_z)$ so the radiative closure identity $\text{GHI} = \text{DNI}\cos\theta_z + \text{DHI}$ holds to machine precision (for $\cos\theta_z \ge \mu_{\min}$).

### 2.3 Maxwell (1987) DISC Model

DISC estimates the direct normal beam transmittance $k_n = \text{DNI} / G_{\text{on}}$ using absolute air mass $AM_a$:

1. Clear-sky direct beam transmittance (Horner-evaluated quartic):
   $$k_{nc}(AM_a) = 0.866 - 0.122\,AM_a + 0.0121\,AM_a^2 - 0.000653\,AM_a^3 + 0.0000144\,AM_a^4$$
   with $AM_a$ capped at $AM_{\max} = 12.0$ inside the quartic polynomial to prevent unphysical high-order polynomial divergence near the horizon ($\theta_z > 85^\circ$).
2. Conditional exponential decrement coefficients $(a, b, c)$:
   - For $k_t \le 0.60$:
     $$a = 0.512 - 1.56\,k_t + 2.286\,k_t^2 - 2.222\,k_t^3$$
     $$b = 0.370 + 0.962\,k_t$$
     $$c = -0.280 + 0.932\,k_t - 2.048\,k_t^2$$
   - For $k_t > 0.60$:
     $$a = -5.743 + 21.77\,k_t - 27.49\,k_t^2 + 11.56\,k_t^3$$
     $$b = 41.40 - 118.5\,k_t + 66.05\,k_t^2 + 31.90\,k_t^3$$
     $$c = -47.01 + 184.2\,k_t - 222.0\,k_t^2 + 73.81\,k_t^3$$
3. Direct beam decrement and irradiance components:
   $$\Delta k_n = a + b\exp(c \cdot AM_a), \qquad k_n = \max\!\big(0,\; k_{nc} - \Delta k_n\big)$$
   $$\text{DNI} = \min\!\left(G_{\text{on}}\,k_n,\; \frac{\text{GHI}}{\mu}\right), \qquad \text{DHI} = \max\!\big(0,\; \text{GHI} - \text{DNI}\cos\theta_z\big)$$

**Edge Cases:** Nighttime ($\cos\theta_z \le 0$), zero/negative sensor noise ($\text{GHI} = 0$ accepted; $\text{GHI} < 0$ returns `OutOfRange`), high-altitude pressure ($P < P_0$), and twilight ($\theta_z \in [85^\circ, 90^\circ)$).  
**Complexity:** $O(1)$ per observation.

---

## 3. Hay–Davies Plane-of-Array (POA) Tilted Irradiance

**Primary References:** Hay & Davies (1980); Duffie & Beckman (2013, Sections 1.6 & 2.16).

Consider a fixed-tilt planar PV array with tilt $\beta \in [0, \pi/2]$ from horizontal, surface azimuth $\gamma_p \in [0, 2\pi)$ clockwise from True North, and ground albedo $\rho_g \in [0, 1]$ (default $\rho_g = 0.2$).

### 3.1 Angle of Incidence (AOI)

From the unit sun vector $\hat{s} = (\sin\theta_z\cos\gamma_s, \sin\theta_z\sin\gamma_s, \cos\theta_z)$ and array outward normal $\hat{n} = (\sin\beta\cos\gamma_p, \sin\beta\sin\gamma_p, \cos\beta)$ in North–East–Up coordinates:
$$\cos\theta = \operatorname{clamp}\!\Big(\cos\theta_z\cos\beta + \sin\theta_z\sin\beta\cos(\gamma_s - \gamma_p),\; -1,\; 1\Big), \qquad \theta = \arccos(\cos\theta)$$

### 3.2 Beam, Circumsolar, Isotropic Sky, and Ground-Reflected Components

1. **Direct beam POA:**
   $$I_{b,\text{POA}} = \begin{cases} \text{DNI}\cdot\max(0, \cos\theta), & \cos\theta_z > 0 \\ 0, & \cos\theta_z \le 0 \end{cases}$$
2. **Anisotropy index** (fraction of diffuse treated as circumsolar; Hay & Davies 1980; Duffie & Beckman 2013, Eq. 2.16.3):
   $$A_i = \operatorname{clamp}\!\left(\frac{\text{DNI}}{G_{\text{on}}},\; 0,\; 1\right)$$
3. **Geometric beam ratio** $R_b$ with twilight cap $\cos\theta_{z,\text{cap}} = \cos(85^\circ) \approx 0.08715574274765817$:
   $$R_b = \begin{cases} \dfrac{\max(0, \cos\theta)}{\max(\cos\theta_z,\; \cos\theta_{z,\text{cap}})}, & \cos\theta_z > 0 \\ 0, & \cos\theta_z \le 0 \end{cases}$$
4. **Sky diffuse POA** (circumsolar + isotropic sky dome; Duffie & Beckman 2013, Eq. 2.16.4):
   $$I_{d,\text{sky}} = \text{DHI}\left[A_i\, R_b + (1 - A_i)\frac{1 + \cos\beta}{2}\right]$$
5. **Ground-reflected diffuse POA** (isotropic ground reflection; Duffie & Beckman 2013, Eq. 2.16.1):
   $$I_{d,\text{ground}} = \text{GHI}\cdot\rho_g\left(\frac{1 - \cos\beta}{2}\right)$$
6. **Total Plane-of-Array Irradiance:**
   $$I_{\text{POA}} = I_{b,\text{POA}} + I_{d,\text{sky}} + I_{d,\text{ground}}$$

**Verification Identity:** At horizontal tilt ($\beta = 0$), $\cos\theta = \cos\theta_z$, $R_b = 1$ (for $\theta_z \le 85^\circ$), $\frac{1+\cos\beta}{2} = 1$, $\frac{1-\cos\beta}{2} = 0$, yielding $I_{\text{POA}} = \text{DNI}\cos\theta_z + \text{DHI} = \text{GHI}$ identically.  
**Complexity:** $O(1)$ per observation.

---

## 4. PVWatts v5 Cell Temperature, DC Output, and Inverter Clipping

**Primary References:** Dobos (2014, NREL/TP-6A20-62641, PVWatts Version 5 Manual); King, Boyson & Kratochvil (2004, SAND2004-3535); Duffie & Beckman (2013, Ch. 5).

### 4.1 Optional Physical Incidence Angle Modifier (IAM)

When `apply_iam = true`, direct beam POA is attenuated by the Fresnel/Snell glass-cover transmittance ratio $\tau(\theta) / \tau(0)$ (Duffie & Beckman 2013, Section 5.1; Dobos 2014, Section 6.2) with refractive index $n_2 = 1.526$ (glass) and glazing extinction-thickness product $K L = 0.004$:
$$\theta_r = \arcsin\!\left(\frac{\sin\theta}{n_2}\right), \qquad r(\theta) = \frac{1}{2}\left[\frac{\sin^2(\theta_r - \theta)}{\sin^2(\theta_r + \theta)} + \frac{\tan^2(\theta_r - \theta)}{\tan^2(\theta_r + \theta)}\right]$$
$$\tau(\theta) = (1 - r(\theta))\exp\!\left(-\frac{K L}{\cos\theta_r}\right), \qquad \tau(0) = \left[1 - \left(\frac{n_2 - 1}{n_2 + 1}\right)^2\right] e^{-KL}$$
$$\text{IAM}(\theta) = \begin{cases} 1, & \theta \le 10^{-6}\ \text{rad} \\ \operatorname{clamp}(\tau(\theta)/\tau(0), 0, 1), & 10^{-6} < \theta < \pi/2 \\ 0, & \theta \ge \pi/2 \end{cases}$$
$$I_{\text{POA,eff}} = I_{b,\text{POA}}\,\text{IAM}(\theta) + I_{d,\text{sky}} + I_{d,\text{ground}}$$
When `apply_iam = false` (default for bare-irradiance parity checks), $I_{\text{POA,eff}} = I_{\text{POA}}$.

### 4.2 Module and Cell Temperature Model (SAPM / King et al. 2004)

Given effective POA irradiance $I_{\text{POA,eff}}$ ($\text{W}\,\text{m}^{-2}$), ambient dry-bulb temperature $T_{\text{air}}$ ($^\circ\text{C}$), and wind speed $v_w \ge 0$ ($\text{m}\,\text{s}^{-1}$ at module/10 m reference height):
$$T_{\text{mod}} = I_{\text{POA,eff}}\,\exp\!\big(a + b\,v_w\big) + T_{\text{air}}$$
$$T_{\text{cell}} = T_{\text{mod}} + \frac{I_{\text{POA,eff}}}{G_{\text{ref}}}\,\Delta T$$
Default open-rack glass/cell/polymer parameters (King et al. 2004, Table 1): $a = -3.56$, $b = -0.0750\ \text{s}\,\text{m}^{-1}$, $\Delta T = 3.0\,^\circ\text{C}$. (Roof-mount insulated-back preset: $a = -2.81$, $b = -0.0455$, $\Delta T = 0.0$.)

### 4.3 DC Array Output and System Losses (Dobos 2014, Eq. 10)

For DC nameplate rating $P_{\text{dc0}} > 0$ ($\text{kW}_{\text{dc}}$), temperature coefficient $\gamma_{\text{pdc}} < 0$ ($^\circ\text{C}^{-1}$; Standard $= -0.0047$, Premium $= -0.0035$, Thin-Film $= -0.0020$), and aggregate system loss fraction $L_{\text{sys}} \in [0, 1)$ (PVWatts v5 default $0.1408$):
$$P_{\text{dc}} = \max\!\left(0,\; \frac{I_{\text{POA,eff}}}{G_{\text{ref}}}\,P_{\text{dc0}}\Big[1 + \gamma_{\text{pdc}}(T_{\text{cell}} - T_{\text{ref}})\Big]\right)$$
$$P_{\text{dc,net}} = P_{\text{dc}}\,(1 - L_{\text{sys}})$$

### 4.4 Inverter Efficiency Curve and AC Clipping (Dobos 2014, Eq. 11–13)

Given DC-to-AC ratio $R_{\text{dc/ac}} > 0$ (default $1.20$) and nominal inverter efficiency $\eta_{\text{inv,nom}} \in (0, 1]$ (default $0.96$):
$$P_{\text{ac0}} = \frac{P_{\text{dc0}}}{R_{\text{dc/ac}}}, \qquad P_{\text{dc0,inv}} = \frac{P_{\text{ac0}}}{\eta_{\text{inv,nom}}}, \qquad \zeta = \frac{P_{\text{dc,net}}}{P_{\text{dc0,inv}}}$$
The PVWatts v5 normalized inverter efficiency curve (Dobos 2014, Eq. 11) is:
$$\eta(\zeta) = \frac{\eta_{\text{inv,nom}}}{\eta_{\text{inv,ref}}}\left(-0.0162\,\zeta - \frac{0.0059}{\zeta} + 0.9858\right), \qquad \eta_{\text{inv,ref}} = 0.9637$$
Note the exact calibration identity $\eta(1) = \eta_{\text{inv,nom}}$ since $-0.0162 - 0.0059 + 0.9858 = 0.9637$. Realized AC output $P_{\text{ac}}$ and clipped power $P_{\text{clip}}$ are:
$$P_{\text{ac}} = \begin{cases}
0, & \zeta \le 0 \;\text{ or }\; \big(0 < \zeta < 1 \text{ and } \eta(\zeta) \le 0\big) \\
\eta(\zeta)\, P_{\text{dc,net}}, & 0 < \zeta < 1 \;\text{ and }\; \eta(\zeta) > 0 \\
P_{\text{ac0}}, & \zeta \ge 1
\end{cases}$$
$$P_{\text{clip}} = \begin{cases}
P_{\text{ac0}}(\zeta - 1) = \eta_{\text{inv,nom}}\,P_{\text{dc,net}} - P_{\text{ac0}}, & \zeta > 1 \\
0, & \zeta \le 1
\end{cases}$$
The tare threshold $\eta(\zeta) = 0$ occurs at $\zeta_{\min} \approx 0.0059856$ (below ~0.6% rated DC load, inverter self-consumption exceeds input and $P_{\text{ac}} = 0$).

**Complexity:** $O(1)$ per observation.

---

## 5. Two-Parameter Weibull Wind-Speed MLE via Newton–Raphson

**Primary References:** Cohen (1965); Menon (1963); Johnson, Kotz & Balakrishnan (1994, Ch. 21); Ross (1996).

### 5.1 Statistical Model and Calm-Hour Treatment

For strictly positive wind speeds $v_1, \dots, v_n > 0$ ($\text{m}\,\text{s}^{-1}$), the 2-parameter Weibull distribution with shape $k > 0$ and scale $c > 0$ has density, CDF, mean, variance, and theoretical mean wind power density:
$$f(v; k, c) = \frac{k}{c}\left(\frac{v}{c}\right)^{k-1}\exp\!\left[-\left(\frac{v}{c}\right)^k\right], \qquad F(v; k, c) = 1 - \exp\!\left[-\left(\frac{v}{c}\right)^k\right]$$
$$\mathbb{E}[V] = c\,\Gamma\!\left(1 + \frac{1}{k}\right), \qquad \operatorname{Var}(V) = c^2\left[\Gamma\!\left(1 + \frac{2}{k}\right) - \Gamma^2\!\left(1 + \frac{1}{k}\right)\right]$$
$$\bar{P}_{\text{wind}} = \frac{1}{2}\rho\,\mathbb{E}[V^3] = \frac{1}{2}\rho\,c^3\,\Gamma\!\left(1 + \frac{3}{k}\right)$$
*(The Gamma function $\Gamma(z)$ is implemented in pure `std` via the 9-term Lanczos approximation with $g = 7$, accurate to $< 2 \times 10^{-15}$ relative error across $z > 0$.)*

**Calm hours ($v_i \le \epsilon_{\text{calm}}$):** Two explicit modes via `CalmHandling`:
- `RejectNonPositive`: every $v_i$ must satisfy $v_i > 0$ (required for exact synthetic/parity validation).
- `CensoredCalmFraction { threshold }`: observations with $v_i \le \text{threshold}$ are counted as $n_0$ calm hours (empirical calm probability $\hat{p}_0 = n_0 / N$), and the Weibull MLE is estimated on the $n = N - n_0$ strictly positive observations ($n \ge 2$ required).

### 5.2 Log-Likelihood, Concentrated Score Equation, and Exact Derivative

Let $x_i = \ln v_i$ for $i = 1, \dots, n$, $\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$, and $m = \max_{1 \le i \le n} x_i$. The full log-likelihood is:
$$\ell(k, c) = n\ln k - n k \ln c + (k - 1)\sum_{i=1}^n x_i - \sum_{i=1}^n \left(\frac{v_i}{c}\right)^k$$

Setting $\frac{\partial \ell}{\partial c} = -\frac{nk}{c} + \frac{k}{c}\sum_{i=1}^n \left(\frac{v_i}{c}\right)^k = 0$ yields the exact concentrated scale estimator:
$$\ln\hat{c}(k) = m + \frac{1}{k}\ln\!\left(\frac{1}{n}\sum_{i=1}^n \exp\big(k(x_i - m)\big)\right), \qquad \hat{c}(k) = \exp\!\big(\ln\hat{c}(k)\big)$$

Define the stabilized normalized weights $w_i(k) \in (0, 1]$ and weighted moments of $x = \ln v$:
$$u_i(k) = \exp\big(k(x_i - m)\big), \qquad W(k) = \sum_{i=1}^n u_i(k), \qquad w_i(k) = \frac{u_i(k)}{W(k)}$$
$$\mu_w(k) = \sum_{i=1}^n w_i(k)\,x_i, \qquad \sigma_w^2(k) = \sum_{i=1}^n w_i(k)\,\big(x_i - \mu_w(k)\big)^2 \ge 0$$

Substituting $\hat{c}(k)$ into $\frac{1}{n}\frac{\partial \ell}{\partial k} = 0$ yields the 1D concentrated score equation $g(k) = 0$:
$$g(k) = \frac{1}{k} + \bar{x} - \mu_w(k) = 0$$
with exact analytical derivative (proportional to the concentrated Hessian):
$$g'(k) = -\frac{1}{k^2} - \sigma_w^2(k) < 0 \qquad \forall k > 0$$

**Global Uniqueness Theorem:** Provided the sample is non-degenerate ($\max_i x_i > \min_i x_i$, i.e., sample variance $> 0$):
1. $\lim_{k \to 0^+} g(k) = +\infty$,
2. $\lim_{k \to \infty} g(k) = \bar{x} - m < 0$,
3. $g'(k) < 0$ strictly for all $k > 0$.

Hence a unique global maximum $(\hat{k}, \hat{c})$ exists in $(0, \infty)^2$.

### 5.3 Safeguarded Log-Space Newton–Raphson Algorithm

Reparameterize $\theta = \ln k \in \mathbb{R}$ (enforcing $k = e^\theta > 0$ identically):
$$h(\theta) = g(e^\theta) = e^{-\theta} + \bar{x} - \mu_w(e^\theta), \qquad h'(\theta) = e^\theta g'(e^\theta) = -e^{-\theta} - e^\theta\,\sigma_w^2(e^\theta) < 0$$

1. **Initialization (Menon 1963 exact log-Gumbel moment estimator):**
   Since $\ln V$ has variance $\frac{\pi^2}{6 k^2}$, initialize with sample standard deviation $s_x$ of $\{x_i\}$ (Bessel divisor $n-1$):
   $$k^{(0)} = \frac{\pi}{\sqrt{6}\,s_x}, \qquad \theta^{(0)} = \ln k^{(0)}$$
2. **Dynamic bracketing & Newton update:** Maintain an exact sign-changing bracket $[\theta_{\text{lo}}, \theta_{\text{hi}}]$ with $h(\theta_{\text{lo}}) > 0 > h(\theta_{\text{hi}})$ (expanded geometrically by $\pm 1$ if needed). At iteration $t$:
   $$\theta_{\text{new}} = \theta^{(t)} - \frac{h(\theta^{(t)})}{h'(\theta^{(t)})}$$
   If $\theta_{\text{new}} \notin (\theta_{\text{lo}}, \theta_{\text{hi}})$, fall back to safeguarded bisection $\theta_{\text{new}} = \frac{1}{2}(\theta_{\text{lo}} + \theta_{\text{hi}})$. Update the bracket using the sign of $h(\theta_{\text{new}})$.
3. **Convergence criterion:** Stop when $|h(\theta^{(t)})| \le \text{tol}_{\text{grad}}$ (default $10^{-13}$) AND $|e^{\theta^{(t+1)}} - e^{\theta^{(t)}}| \le \text{tol}_{\text{step}}(1 + e^{\theta^{(t)}})$ (default $10^{-13}$). Typical convergence: 4–7 iterations to full `f64` machine precision ($\sim 10^{-15}$).

### 5.4 Observed Fisher Information Matrix, Covariance, and Small-Sample Correction

At the MLE $(\hat{k}, \hat{c})$, let $z_i = (v_i / \hat{c})^{\hat{k}}$ (satisfying $\sum_{i=1}^n z_i = n$) and $\delta_i = \ln(v_i / \hat{c}) = x_i - \ln\hat{c}$. The exact $2 \times 2$ observed Fisher information matrix $\mathbf{I}(\hat{k}, \hat{c}) = -\nabla^2\ell(\hat{k}, \hat{c}) \in \mathbb{R}^{2 \times 2}$ is:
$$\mathbf{I}(\hat{k}, \hat{c}) = \begin{pmatrix}
I_{kk} & I_{kc} \\
I_{kc} & I_{cc}
\end{pmatrix} = \begin{pmatrix}
\dfrac{n}{\hat{k}^2} + \displaystyle\sum_{i=1}^n z_i\,\delta_i^2 & -\dfrac{\hat{k}}{\hat{c}}\displaystyle\sum_{i=1}^n z_i\,\delta_i \\[12pt]
-\dfrac{\hat{k}}{\hat{c}}\displaystyle\sum_{i=1}^n z_i\,\delta_i & \dfrac{n\,\hat{k}^2}{\hat{c}^2}
\end{pmatrix}$$
Asymptotic covariance matrix $\widehat{\mathbf{\Sigma}} = \mathbf{I}(\hat{k}, \hat{c})^{-1}$. Factoring out the scale-invariant centered weighted variance $\sigma_w^2(\hat{k}) = \frac{1}{n}\sum_{i=1}^n z_i \delta_i^2 - \bar{\delta}_w^2$ (with $\bar{\delta}_w = \frac{1}{n}\sum_{i=1}^n z_i \delta_i = \mu_s(\hat{k}) + m - \ln\hat{c}$) and setting $D_0 = \hat{k}^{-2} + \sigma_w^2(\hat{k}) > 0$ yields the exact, cancellation-free, overflow-safe inverse:
$$\det(\mathbf{I}) = \frac{n^2 \hat{k}^2}{\hat{c}^2}\,D_0 > 0$$
$$\operatorname{SE}(\hat{k}) = \frac{1}{\sqrt{n\,D_0}}, \qquad \operatorname{SE}(\hat{c}) = \frac{\hat{c}}{\hat{k}\sqrt{n}}\sqrt{1 + \frac{\bar{\delta}_w^2}{D_0}}, \qquad \widehat{\operatorname{Cov}}(\hat{k}, \hat{c}) = \frac{\hat{c}\,\bar{\delta}_w}{n\,\hat{k}\,D_0}$$

**Information Criteria & Small-Sample DOF Adjustment:**
- $\text{AIC} = 4 - 2\ell(\hat{k}, \hat{c})$, $\text{BIC} = 2\ln n - 2\ell(\hat{k}, \hat{c})$ ($p = 2$ free parameters).
- Small-sample bias-corrected shape estimator (Ross 1996, for $n \ge 3$):
  $$\hat{k}_{\text{unbiased}} = \hat{k}\cdot\frac{n - 2}{n - 0.68}$$
  reported alongside the exact MLE $\hat{k}$ (the exact MLE $\hat{k}$ is never overwritten).

**Edge Cases:** $n < 2$ (`EmptySeries`/`InvalidInput`), constant sample $\max_i v_i = \min_i v_i$ ($k \to \infty$, `InvalidInput`), non-finite or negative speeds (`NonFiniteValue`/`OutOfRange`).  
**Complexity:** $O(n \cdot N_{\text{iter}})$ with $N_{\text{iter}} \approx 5\text{--}8$; $O(n)$ memory.

---

## 6. IEC 61400-12-1 Cubic-Spline Wind Turbine Power Curve

**Primary References:** IEC 61400-12-1 (2017); Burden & Faires (2011, Ch. 3.5).

### 6.1 Air Density and Wind Shear Corrections

1. **Dry air density** from ambient temperature $T_{\text{air}}$ ($^\circ\text{C}$) and pressure $P$ ($\text{Pa}$):
   $$\rho = \frac{P}{R_d\,(T_{\text{air}} + 273.15)}$$
2. **Power-law vertical wind shear** from anemometer reference height $z_{\text{ref}} > 0$ to hub height $z_{\text{hub}} > 0$ with shear exponent $\alpha \in [0, 0.6]$ (default onshore $\alpha = 1/7 \approx 0.143$):
   $$v_{\text{hub}} = v_{\text{ref}}\left(\frac{z_{\text{hub}}}{z_{\text{ref}}}\right)^{\alpha}$$
3. **IEC 61400-12-1 air-density equivalent wind speed** (for pitch-controlled variable-speed turbines):
   $$v_{\text{eq}} = v_{\text{hub}}\left(\frac{\rho}{\rho_0}\right)^{1/3}, \qquad \rho_0 = 1.225\ \text{kg}\,\text{m}^{-3}$$

### 6.2 $C^2$ Cubic Spline Construction via Tridiagonal Linear System

Given $m + 1 \ge 3$ strictly increasing speed knots $v_0 < v_1 < \dots < v_m$ and corresponding power values $P_0, P_1, \dots, P_m \in [0, P_{\text{rated}}]$, define interval widths $h_j = v_{j+1} - v_j > 0$ for $j = 0, \dots, m-1$. On each subinterval $[v_j, v_{j+1}]$:
$$S_j(v) = a_j + b_j(v - v_j) + c_j(v - v_j)^2 + d_j(v - v_j)^3$$

Let $M_j = S''(v_j)$ denote the second derivative (moment) at knot $j$. Enforcing $C^0, C^1, C^2$ continuity at interior knots $j = 1, \dots, m-1$ yields the $(m+1) \times (m+1)$ linear system $\mathbf{A}\mathbf{M} = \mathbf{r}$:
$$h_{j-1} M_{j-1} + 2(h_{j-1} + h_j) M_j + h_j M_{j+1} = 6\left(\frac{P_{j+1} - P_j}{h_j} - \frac{P_j - P_{j-1}}{h_{j-1}}\right), \qquad j = 1, \dots, m-1$$

Supported boundary conditions (`SplineBoundary`):
1. **Natural (default):** $M_0 = 0,\; M_m = 0$. The reduced $(m-1) \times (m-1)$ interior matrix is strictly diagonally dominant ($2(h_{j-1}+h_j) > h_{j-1} + h_j$), guaranteeing exact stability for the $O(m)$ Thomas tridiagonal solver without pivoting.
2. **Clamped** ($S'(v_0) = s_0,\; S'(v_m) = s_m$):
   $$2 h_0 M_0 + h_0 M_1 = 6\left(\frac{P_1 - P_0}{h_0} - s_0\right), \qquad h_{m-1} M_{m-1} + 2 h_{m-1} M_m = 6\left(s_m - \frac{P_m - P_{m-1}}{h_{m-1}}\right)$$
   also strictly diagonally dominant in $(m+1) \times (m+1)$.
3. **Not-a-knot** (requires $m \ge 3$): enforces third-derivative continuity at $v_1$ and $v_{m-1}$:
   $$h_1 M_0 - (h_0 + h_1) M_1 + h_0 M_2 = 0, \qquad h_{m-1} M_{m-2} - (h_{m-2} + h_{m-1}) M_{m-1} + h_{m-2} M_m = 0$$
   eliminated into the tridiagonal system or solved via scaled partial-pivoting LU (`lu_solve`).

Once $\mathbf{M}$ is obtained, the spline coefficients on $[v_j, v_{j+1}]$ are:
$$a_j = P_j, \qquad b_j = \frac{P_{j+1} - P_j}{h_j} - \frac{h_j}{6}(2 M_j + M_{j+1}), \qquad c_j = \frac{M_j}{2}, \qquad d_j = \frac{M_{j+1} - M_j}{6 h_j}$$

### 6.3 Evaluation and Physical Operating Envelope

For any density-adjusted wind speed $v_{\text{eq}}$:
$$P(v_{\text{eq}}) = \begin{cases}
0, & v_{\text{eq}} < v_{\text{cut-in}} \;\text{ or }\; v_{\text{eq}} > v_{\text{cut-out}} \\
\operatorname{clamp}\!\big(S_j(v_{\text{eq}}),\; 0,\; P_{\text{rated}}\big), & v_{\text{cut-in}} \le v_{\text{eq}} \le v_{\text{cut-out}}
\end{cases}$$
where knot interval $j$ is located in $O(\log m)$ via binary search (`partition_point`), and $S_j(v_{\text{eq}})$ is evaluated via Horner's form $a_j + \Delta(b_j + \Delta(c_j + \Delta\,d_j))$ with $\Delta = v_{\text{eq}} - v_j$.

**Complexity:** $O(m)$ preprocessing (or $O(m^3)$ if general dense LU is used for not-a-knot, with $m \approx 25\text{--}50$); $O(\log m)$ per hourly evaluation.

---

## 7. Jensen / Katic Wake-Loss Array Factor

**Primary References:** Jensen (1983, Risø-M-2411); Katic, Højstrup & Jensen (1986, EWEC).

Consider a wind farm of $N_t \ge 1$ identical turbines with rotor diameter $D > 0$ (radius $r_0 = D/2$), coordinates $\mathbf{r}_i = (x_i, y_i) \in \mathbb{R}^2$ (East, North in meters), wake expansion decay constant $k_w > 0$ (standard: $k_w = 0.075$ onshore, $k_w = 0.04$ offshore), and thrust coefficient curve $C_T(v) \in [0, 1)$.

### 7.1 Wind-Aligned Frame Transformation

For meteorological wind direction $\theta_w$ (radians clockwise from North, direction wind blows *from*), the unit downwind propagation vector $\hat{u}_{\text{down}}$ and orthogonal crosswind vector $\hat{u}_{\text{cross}}$ in $(E, N)$ coordinates are:
$$\hat{u}_{\text{down}} = \begin{pmatrix} -\sin\theta_w \\ -\cos\theta_w \end{pmatrix}, \qquad \hat{u}_{\text{cross}} = \begin{pmatrix} \cos\theta_w \\ -\sin\theta_w \end{pmatrix}$$
For every ordered turbine pair $(i, j)$ ($i \ne j$), let $\Delta\mathbf{r}_{ij} = \mathbf{r}_j - \mathbf{r}_i$:
$$x_{ij} = \Delta\mathbf{r}_{ij}\cdot\hat{u}_{\text{down}}, \qquad d_{ij} = \big|\Delta\mathbf{r}_{ij}\cdot\hat{u}_{\text{cross}}\big|$$
Turbine $j$ lies downstream of turbine $i$ if and only if $x_{ij} > 0$.

### 7.2 Exact Partial Rotor–Wake Overlap Area

At downwind distance $x_{ij} > 0$, the top-hat wake radius expands linearly (Jensen 1983):
$$r_w(x_{ij}) = r_0 + k_w\,x_{ij}$$
The geometric intersection area $A_{\text{overlap}}(R_1, R_2, d)$ between rotor disk ($R_1 = r_0$) and wake disk ($R_2 = r_w(x_{ij})$) separated by crosswind distance $d = d_{ij} \ge 0$ is exact:
$$A_{\text{overlap}}(R_1, R_2, d) = \begin{cases}
0, & d \ge R_1 + R_2 \\[4pt]
\pi\min(R_1, R_2)^2, & d \le |R_1 - R_2| \\[4pt]
R_1^2\arccos\!\left(\dfrac{d^2 + R_1^2 - R_2^2}{2 d R_1}\right) + R_2^2\arccos\!\left(\dfrac{d^2 + R_2^2 - R_1^2}{2 d R_2}\right) - \dfrac{1}{2}\sqrt{\Lambda}, & |R_1 - R_2| < d < R_1 + R_2
\end{cases}$$
where the factored Heron-form discriminant $\Lambda = (-d + R_1 + R_2)(d + R_1 - R_2)(d - R_1 + R_2)(d + R_1 + R_2) > 0$ avoids catastrophic cancellation near grazing tangency. The fractional overlap on the downstream rotor is $\phi_{ij} = A_{\text{overlap}}(r_0, r_w(x_{ij}), d_{ij}) / (\pi r_0^2) \in [0, 1]$.

### 7.3 Single-Wake Deficit, Multi-Wake Superposition, and Array Factor

By axial momentum conservation (Jensen 1983; Katic et al. 1986, Eq. 2), the fractional velocity deficit induced by upstream turbine $i$ on downstream turbine $j$ is:
$$\delta v_{ij} = \begin{cases}
\left(1 - \sqrt{1 - C_T(v_i)}\right)\left(\dfrac{r_0}{r_0 + k_w x_{ij}}\right)^2 \phi_{ij}, & x_{ij} > 0 \\
0, & x_{ij} \le 0
\end{cases}$$
where turbines are evaluated in topological upwind-to-downwind order (sorted ascending by $\mathbf{r}_i \cdot \hat{u}_{\text{down}}$) when $C_T$ is speed-dependent (using $v_i = v_{\text{eff}, i}$, or free-stream $v_\infty$ when constant $C_T$ is specified).

Multi-wake superposition at turbine $j$:
- **Quadratic / Energy-balance superposition (Katic et al. 1986, default):**
  $$\delta V_j = \sqrt{\sum_{i:\, x_{ij} > 0} \delta v_{ij}^2}$$
- **Linear superposition (optional):**
  $$\delta V_j = \sum_{i:\, x_{ij} > 0} \delta v_{ij}$$

Effective inflow velocity, net farm power, and **Jensen Wake-Loss Array Factor** $\eta_{\text{array}}$:
$$v_{\text{eff}, j} = v_\infty \cdot \max(0,\; 1 - \delta V_j)$$
$$P_{\text{gross}} = N_t\,P(v_\infty, \rho), \qquad P_{\text{net}} = \sum_{j=1}^{N_t} P(v_{\text{eff}, j}, \rho)$$
$$\eta_{\text{array}} = \begin{cases} \dfrac{P_{\text{net}}}{P_{\text{gross}}}, & P_{\text{gross}} > 0 \\ 1, & P_{\text{gross}} = 0 \end{cases}, \qquad L_{\text{wake}} = 1 - \eta_{\text{array}}$$

**Edge Cases:** $N_t = 1$ ($\eta_{\text{array}} = 1$, $L_{\text{wake}} = 0$ identically), $C_T = 0$ (zero wake), $C_T \ge 1$ (`OutOfRange`, violating momentum theory), coincident turbines $x_{ij} = 0, d_{ij} = 0$ (`InvalidInput` during layout validation).  
**Complexity:** $O(N_t^2)$ per wind state; for a 20-turbine farm over 8,760 hours, $400 \times 8{,}760 \approx 3.5 \times 10^6$ pairwise checks per site ($\sim$ milliseconds in release Rust).

---

## 8. Merchant Economics: Capacity Factor, Capture Price & Value Factor

**Primary Reference:** Hirth (2013, *Energy Economics*, "The market value of variable renewables: The effect of solar wind power variability on their relative price").

For a site with hourly generation $G_t \ge 0$ ($\text{MW}$), time-step duration $\Delta t > 0$ (default $1.0\ \text{h}$), installed AC nameplate capacity $C > 0$ ($\text{MW}$), and wholesale locational marginal price (LMP) $p_t \in \mathbb{R}$ ($\text{USD}\,\text{MWh}^{-1}$; negative prices allowed) across $t = 1, \dots, T$:

### 8.1 Core Market Valuation Equations

Let $E_t = G_t\,\Delta t$ ($\text{MWh}$) be energy delivered in hour $t$, and $E_{\text{tot}} = \sum_{t=1}^T E_t$.

1. **Capacity Factor (CF):**
   $$\text{CF} = \frac{\sum_{t=1}^T G_t\,\Delta t}{C \cdot T\,\Delta t} = \frac{1}{T}\sum_{t=1}^T \frac{G_t}{C} \in [0, 1]$$
2. **Time-Weighted Baseload Price:**
   $$\bar{p} = \frac{1}{T}\sum_{t=1}^T p_t$$
3. **Merchant Gross Revenue and Generation-Weighted Capture Price:**
   $$R_{\text{tot}} = \sum_{t=1}^T E_t\,p_t, \qquad p_{\text{cap}} = \frac{\sum_{t=1}^T E_t\,p_t}{\sum_{t=1}^T E_t} = \frac{R_{\text{tot}}}{E_{\text{tot}}} \quad (E_{\text{tot}} > 0)$$
4. **Value Factor (Hirth 2013, Eq. 1) and Profile Cost:**
   $$\text{VF} = \frac{p_{\text{cap}}}{\bar{p}} \quad (\bar{p} \ne 0), \qquad c_{\text{profile}} = \bar{p} - p_{\text{cap}} = \bar{p}(1 - \text{VF})$$
5. **Exact Covariance Decomposition (Hirth 2013; cannibalization identity):**
   Using population moments (divisor $1/T$) so the identity holds algebraically to machine precision:
   $$\text{VF} = 1 + \frac{\operatorname{Cov}_{\text{pop}}(G, p)}{\bar{G}\,\bar{p}} = 1 + \rho(G, p)\cdot\frac{\sigma_G}{\bar{G}}\cdot\frac{\sigma_p}{\bar{p}}$$
   where $\rho(G, p) \in [-1, 1]$ is the Pearson correlation between hourly generation and price, $\sigma_G / \bar{G}$ is the coefficient of variation of generation, and $\sigma_p / \bar{p}$ is the price coefficient of variation. High solar penetration drives $\rho(G, p) < 0 \implies \text{VF} < 1$ (merit-order cannibalization).
6. **Economic Curtailment Delta:** For zero-marginal-cost renewables able to curtail during negative-LMP intervals ($p_t < 0$):
   $$\Delta R_{\text{curt}} = \sum_{t:\, p_t < 0} E_t\,(-p_t) \ge 0, \qquad R_{\text{curt}} = R_{\text{tot}} + \Delta R_{\text{curt}} = \sum_{t=1}^T E_t\max(0, p_t)$$

All sums ($E_{\text{tot}}, R_{\text{tot}}, \sum p_t$) are accumulated with `KahanSum` (Neumaier compensated summation), and $\rho(G, p)$ uses two-variable Welford online covariance.

**Edge Cases:** $E_{\text{tot}} = 0$ (zero generation -> `InvalidInput` or explicit zero-generation guard), $\bar{p} = 0$ (`VF` undefined -> returns `InvalidInput` or `Option`/checked error; documented per API), negative LMPs fully supported.  
**Complexity:** $O(T)$ time, $O(1)$ auxiliary memory per site.

---

## 9. 30-Year Block-Bootstrap P50 / P90 / P99 Revenue Risk

**Primary References:** Künsch (1989); Politis & Romano (1994, *JASA*, Stationary Bootstrap); Hyndman & Fan (1996, *American Statistician*); Blackman & Vigna (2018).

Hourly renewable output and LMPs exhibit strong diurnal ($24\ \text{h}$), synoptic weather-front ($3\text{--}7\ \text{days}$), and seasonal ($8{,}760\ \text{h}$) serial dependence, as well as cross-site spatial correlation across regional weather systems and electricity grids. Independent hourly resampling destroys autocorrelation and underestimates multi-year revenue dispersion; block bootstrapping preserves joint temporal dependence of $(G_t, p_t)$.

### 9.1 Exceedance Probability Convention (Project Finance Standard)

In renewable energy finance and debt-sizing (DSCR / P90 sizing), **$\text{P}\alpha$** denotes the **$\alpha\%$ exceedance level**, i.e., the value exceeded with probability $\alpha / 100$:
$$\mathbb{P}\!\left(X \ge X_{\text{P}\alpha}\right) = \frac{\alpha}{100} \iff X_{\text{P}\alpha} = F_X^{-1}\!\left(1 - \frac{\alpha}{100}\right)$$
Therefore:
- **P50** $= q_{0.50}$ (median / central base case),
- **P90** $= q_{0.10}$ (conservative downside case exceeded 90% of the time),
- **P99** $= q_{0.01}$ (severe 1-in-100 downside stress case),
- **P10** $= q_{0.90}$ (upside case),
satisfying $X_{\text{P99}} \le X_{\text{P90}} \le X_{\text{P50}} \le X_{\text{P10}}$ identically.

### 9.2 Block Resampling Schemes

Let the empirical series have length $T_{\text{obs}} \ge \ell$ hours (typically $T_{\text{obs}} = 8{,}760$ or multi-year $M \times 8{,}760$), project horizon $Y = 30$ years, $T_y = 8{,}760$ hours/year, annual degradation rate $d \in [0, 1)$, real discount rate $r > -1$, and $B$ bootstrap replications (e.g., $B = 1{,}000$ or $2{,}000$).

Supported resampling kernels (`BootstrapMethod`):
1. **Circular Block Bootstrap (CBB; Politis & Romano 1992; default):** Fixed block length $\ell$ (default $\ell = 168\ \text{h} = 1\ \text{week}$). Starting indices $s \sim \text{Uniform}\{0, \dots, T_{\text{obs}} - 1\}$ wrap modulo $T_{\text{obs}}$: $\tau_k = (s + k) \bmod T_{\text{obs}}$ for $k = 0, \dots, \ell - 1$. Zero edge-effect bias because every hour has equal selection probability $1 / T_{\text{obs}}$.
2. **Moving Block Bootstrap (MBB; Künsch 1989):** Fixed block length $\ell$; starting indices $s \sim \text{Uniform}\{0, \dots, T_{\text{obs}} - \ell\}$ without wrap-around.
3. **Stationary Block Bootstrap (SB; Politis & Romano 1994):** Random geometric block lengths $L \sim \text{Geometric}(q)$ with $q = 1 / \bar{\ell}$ ($\mathbb{E}[L] = \bar{\ell}$): at each step, continue to $(\tau + 1) \bmod T_{\text{obs}}$ with probability $1 - q$, or jump to a fresh uniform index with probability $q$. Yields strictly stationary resampled series.
4. **Calendar-Year Block Bootstrap (`AnnualCalendarBlock`):** When $T_{\text{obs}} = M \cdot T_y$ with $M \ge 2$ full historical years, resamples entire calendar years $y^* \sim \text{Uniform}\{0, \dots, M - 1\}$ to preserve exact 8,760-hour seasonality.

### 9.3 30-Year Cashflow Aggregation and Spatial Synchronization

For replication $b \in \{1, \dots, B\}$ and project year $y \in \{1, \dots, Y\}$:
- Let $\tau(b, y, t)$ be the resampled hourly index for hour $t \in \{1, \dots, T_y\}$.
- Realized year-$y$ energy (with geometric degradation factor $\delta_y = (1 - d)^{y - 1}$) and merchant revenue for site $s$:
  $$E_{s, y}^{(b)} = \delta_y \sum_{t=1}^{T_y} G_{s,\tau(b,y,t)}\,\Delta t, \qquad R_{s, y}^{(b)} = \delta_y \sum_{t=1}^{T_y} G_{s,\tau(b,y,t)}\,p_{s,\tau(b,y,t)}\,\Delta t$$
- 30-year discounted Net Present Value (NPV) of gross merchant revenue and annualized mean revenue:
  $$\text{NPV}_s^{(b)} = \sum_{y=1}^{Y} \frac{R_{s, y}^{(b)}}{(1 + r)^y}, \qquad \bar{R}_s^{(b)} = \frac{1}{Y}\sum_{y=1}^{Y} R_{s, y}^{(b)}, \qquad \text{CF}_s^{(b)} = \frac{\sum_{y=1}^{Y} E_{s,y}^{(b)}}{C_s\, Y\, T_y\,\Delta t}$$
  $$p_{\text{cap}, s}^{(b)} = \frac{\sum_{y=1}^Y R_{s,y}^{(b)}}{\sum_{y=1}^Y E_{s,y}^{(b)}}, \qquad \text{VF}_s^{(b)} = \frac{p_{\text{cap}, s}^{(b)}}{\bar{p}_s^{(b)}}$$

**Synchronized Portfolio Mode (`synchronize_sites = true`):** For a multi-site portfolio ($S = 500$ sites sharing a common calendar clock), a single block-index sequence $\tau(b, y, t)$ is drawn per replication and applied across all $S$ sites simultaneously:
$$R_{\text{port}, y}^{(b)} = \sum_{s=1}^{S} R_{s, y}^{(b)}, \qquad \text{NPV}_{\text{port}}^{(b)} = \sum_{s=1}^{S} \text{NPV}_s^{(b)}$$
This preserves contemporaneous spatial weather correlation and LMP co-movement, allowing exact quantification of the **portfolio diversification benefit** $\text{NPV}_{\text{port, P90}} - \sum_{s=1}^S \text{NPV}_{s, \text{P90}} \ge 0$.

**O(1) Block Precomputation Optimization:** For CBB and MBB with fixed block length $\ell$, precompute circular prefix sums of hourly generation $E_t$, revenue $E_t p_t$, and price $p_t$ in $O(T_{\text{obs}})$ time per site. Each block sum over $[s, s + \ell)$ then evaluates in **$O(1)$** time rather than $O(\ell)$! Thus a full 30-year, $B = 2{,}000$-replication bootstrap over 500 sites draws $K = \lceil 8760 / 168 \rceil = 53$ blocks/year $\times 30$ years $\times 2{,}000$ reps $= 3.18 \times 10^6$ block lookups per site — a **168× algorithmic speedup** with mathematically identical results (up to floating-point associativity, mitigated by `KahanSum` block prefix tables)!

### 9.4 Quantile, Expected Shortfall (CVaR), and Higher Moments

Given sorted bootstrap draws $x_{(0)} \le x_{(1)} \le \dots \le x_{(B-1)}$:

1. **Hyndman & Fan (1996) Type-7 Quantile** (matches R `quantile(..., type=7)` and NumPy `percentile(..., method="linear")`):
   For quantile level $q \in [0, 1]$ (where $q = 1 - \alpha / 100$ for exceedance $\text{P}\alpha$):
   $$h = q\,(B - 1), \qquad j = \lfloor h \rfloor, \qquad \gamma = h - j$$
   $$\hat{Q}_7(q) = (1 - \gamma)\,x_{(j)} + \gamma\,x_{(\min(j+1,\, B-1))}$$
2. **Downside Expected Shortfall (CVaR below $\text{P}\alpha$):**
   Let $k_\alpha = \max\!\big(1,\; \lfloor (1 - \alpha/100)\,B \rfloor\big)$. The empirical tail mean below $\text{P}\alpha$ is:
   $$\text{CVaR}_{\text{P}\alpha} = \frac{1}{k_\alpha}\sum_{i=0}^{k_\alpha - 1} x_{(i)}$$
3. **Sample Moments (Exact Finite-Sample DOF):**
   Mean $\bar{x}$, unbiased variance $s^2 = \frac{1}{B-1}\sum (x_i - \bar{x})^2$, adjusted Fisher–Pearson skewness $G_1 = \frac{B}{(B-1)(B-2)}\sum\left(\frac{x_i - \bar{x}}{s}\right)^3$ ($B \ge 3$), and excess kurtosis $G_2$ ($B \ge 4$).

### 9.5 Deterministic Parallel PRNG (`std::thread::scope`)

To guarantee bitwise reproducibility independent of worker thread count $W$:
- Each site $s \in \{0, \dots, S-1\}$ (or replication $b$ in synchronized portfolio mode) derives an independent 256-bit `Xoshiro256PlusPlus` stream via `SplitMix64(master_seed ^ (stream_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)))`.
- Uniform bounded integers in $[0, N)$ use Lemire's unbiased rejection method (zero modulo bias).
- Parallel execution partitions sites across $W$ OS threads using Rust `std::thread::scope` with zero external crates.

**Complexity:**
- Prefix-accelerated CBB/MBB: $O\!\big(S\,(T_{\text{obs}} + B\,Y\,\lceil T_y/\ell \rceil + B\log B)\big)$ total work, divided linearly by $W$ cores.
- Stationary Bootstrap: $O\!\big(S\,(B\,Y\,T_y + B\log B)\big)$ (or $O(B\,Y\,(T_y/\bar{\ell}))$ with geometric block-length draws + prefix sums!).
  *(Using prefix sums for geometric lengths $L_k = \min(\text{Geom}(1/\bar{\ell}),\; \text{remaining})$ accelerates Stationary Bootstrap identically to $O(B\,Y\,T_y / \bar{\ell})$!)*

---

## 10. Parity Verification Targets

Every estimator is verified against independent Python/NumPy/SciPy reference implementations to tolerance $\le 10^{-8}$:

| Module | Quantity | Tolerance | Comparison Norm |
|---|---|---|---|
| `solar` | Declination $\delta$, EoT, zenith $\theta_z$, azimuth $\gamma_s$, $AM_r, AM_a$ | $10^{-8}$ | Absolute (rad / deg / dimless) |
| `solar` | Erbs & DISC DNI, DHI, $k_t$, $k_d$, $k_n$ | $10^{-8}$ | Max abs / rel ($\text{W}\,\text{m}^{-2}$) |
| `solar` | Hay–Davies AOI $\theta$, $A_i$, $R_b$, $I_{b,\text{POA}}$, $I_{d,\text{sky}}$, $I_{\text{POA}}$ | $10^{-8}$ | Max abs / rel ($\text{W}\,\text{m}^{-2}$) |
| `solar` | PVWatts v5 $T_{\text{cell}}$, $P_{\text{dc}}$, $P_{\text{ac}}$, $P_{\text{clip}}$ | $10^{-8}$ | Max abs / rel ($^\circ\text{C}$ / kW) |
| `wind` | Weibull MLE $\hat{k}, \hat{c}$, $\ell(\hat{k}, \hat{c})$, $\operatorname{SE}(\hat{k}), \operatorname{SE}(\hat{c})$ | $10^{-8}$ | Relative against `scipy.stats.weibull_min` & analytical Fisher info |
| `wind` | Cubic-spline turbine power $P(v_{\text{eq}})$ | $10^{-8}$ | Max abs / rel against `scipy.interpolate.CubicSpline` |
| `wind` | Jensen overlap $\phi_{ij}$, $\delta V_j$, $v_{\text{eff}, j}$, $\eta_{\text{array}}$ | $10^{-8}$ | Max abs / rel |
| `economics` | CF, $\bar{p}$, $p_{\text{cap}}$, VF, $\rho(G, p)$, CVaR | $10^{-8}$ | Max abs / rel |
| `economics` | Block-bootstrap moments & P50/P90/P99 (fixed block table parity + statistical convergence) | $10^{-8}$ (given identical draw sequence) | Exact quantile & prefix-sum parity |

---

## 11. Academic References

1. **Bennett, G. G. (1982).** The calculation of astronomical refraction in marine navigation. *Journal of Navigation*, 35(2), 255–259.
2. **Blackman, D., & Vigna, S. (2018).** Scrambled linear pseudorandom number generators. *ACM Transactions on Mathematical Software*, 47(4), Article 36.
3. **Burden, R. L., & Faires, J. D. (2011).** *Numerical Analysis* (9th ed.). Brooks/Cole.
4. **Cohen, A. C. (1965).** Maximum likelihood estimation in the Weibull distribution based on complete and on censored samples. *Technometrics*, 7(4), 579–588.
5. **Dobos, A. P. (2014).** *PVWatts Version 5 Manual*. NREL Technical Report NREL/TP-6A20-62641, National Renewable Energy Laboratory, Golden, CO.
6. **Duffie, J. A., & Beckman, W. A. (2013).** *Solar Engineering of Thermal Processes* (4th ed.). John Wiley & Sons.
7. **Erbs, D. G., Klein, S. A., & Duffie, J. A. (1982).** Estimation of the diffuse radiation fraction for hourly, daily and monthly-average global radiation. *Solar Energy*, 28(4), 293–302.
8. **Hay, J. E., & Davies, J. A. (1980).** Calculation of the solar radiation incident on an inclined surface. In *Proceedings of the First Canadian Solar Radiation Data Workshop*, 59–72.
9. **Hirth, L. (2013).** The market value of variable renewables: The effect of solar wind power variability on their relative price. *Energy Economics*, 38, 218–236.
10. **Hyndman, R. J., & Fan, Y. (1996).** Sample quantiles in statistical packages. *The American Statistician*, 50(4), 361–365.
11. **IEC 61400-12-1 (2017).** *Wind energy generation systems — Part 12-1: Power performance measurements of electricity producing wind turbines* (Ed. 2.0). International Electrotechnical Commission.
12. **Iqbal, M. (1983).** *An Introduction to Solar Radiation*. Academic Press.
13. **Jensen, N. O. (1983).** *A Note on Wind Generator Interaction*. Risø-M-2411, Risø National Laboratory, Roskilde, Denmark.
14. **Johnson, N. L., Kotz, S., & Balakrishnan, N. (1994).** *Continuous Univariate Distributions, Vol. 1* (2nd ed.). John Wiley & Sons.
15. **Kasten, F., & Young, A. T. (1989).** Revised optical air mass tables and approximation formula. *Applied Optics*, 28(22), 4735–4738.
16. **Katic, I., Højstrup, J., & Jensen, N. O. (1986).** A simple model for cluster efficiency. In *Proceedings of the European Wind Energy Association Conference and Exhibition (EWEC '86)*, Rome, Italy, 407–410.
17. **King, D. L., Boyson, W. E., & Kratochvil, J. A. (2004).** *Photovoltaic Array Performance Model*. Sandia Report SAND2004-3535, Sandia National Laboratories.
18. **Künsch, H. R. (1989).** The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*, 17(3), 1217–1241.
19. **Maxwell, E. L. (1987).** *A Quasi-Physical Model for Converting Hourly Global Horizontal to Direct Normal Insolation*. Technical Report SERI/TR-215-3087, Solar Energy Research Institute (NREL).
20. **Menon, M. V. (1963).** Estimation of the shape and scale parameters of the Weibull distribution. *Technometrics*, 5(2), 175–182.
21. **Neumaier, A. (1974).** Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen. *Zeitschrift für Angewandte Mathematik und Mechanik*, 54(1), 39–51.
22. **Politis, D. N., & Romano, J. P. (1992).** A circular block-resampling procedure for stationary data. In *Exploring the Limits of Bootstrap*, 263–270, John Wiley & Sons.
23. **Politis, D. N., & Romano, J. P. (1994).** The stationary bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313.
24. **Ross, R. (1996).** Bias and standard deviation due to Weibull parameter estimation for small data sets. *IEEE Transactions on Dielectrics and Electrical Insulation*, 3(1), 28–42.
25. **Spencer, J. W. (1971).** Fourier series representation of the position of the sun. *Search*, 2(5), 172.
26. **Welford, B. P. (1962).** Note on a method for calculating corrected sums of squares and products. *Technometrics*, 4(3), 419–420.
