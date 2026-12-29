* Independent StataNow 19.5 SE reference oracle & benchmark for windsolar-rs
*
* Uses ONLY built-in Stata commands (import delimited, stset, streg, summarize,
* correlate, timer, file) and built-in Mata (zero SSC packages required).
*
* Implements from primary literature (matching docs/MATH_SPEC.md & bench_python.py):
*   - Spencer (1971) / Duffie & Beckman (2013) solar zenith, azimuth, EoT, Kasten-Young AM
*   - Erbs, Klein & Duffie (1982) and Maxwell (1987) NREL DISC decomposition
*   - Hay & Davies (1980) anisotropic plane-of-array (POA) irradiance
*   - Dobos (2014) NREL PVWatts v5 cell temp, DC output, inverter efficiency & clipping
*   - 2-parameter Weibull MLE via safeguarded log-space Newton-Raphson + exact Fisher info,
*     cross-checked on parity.csv against built-in Stata `streg, distribution(weibull) time`
*   - IEC 61400-12-1 natural C^2 cubic-spline turbine power curve via lusolve()
*   - Jensen (1983) / Katic (1986) wake-loss array efficiency with Heron circle overlap
*   - Hirth (2013) capacity factor, capture price, value factor & covariance decomposition
*   - 30-year Circular Block Bootstrap (O(1) doubled prefix sums + Mata matrix multiply)
*     with Hyndman & Fan (1996) Type-7 quantiles & CVaR
*
* Outputs: benchmarks/stata_results.json

clear all
set more off
set seed 20260101
timer clear
macro drop WS_*
timer on 4

// Resolve paths cleanly whether invoked from repo root or benchmarks/
capture confirm file "benchmarks/data/parity.csv"
if _rc == 0 {
    local bench_prefix "benchmarks/"
}
else {
    capture confirm file "data/parity.csv"
    if _rc == 0 {
        local bench_prefix ""
    }
    else {
        display as error "Missing benchmarks/data/parity.csv (checked repo root and benchmarks/)"
        exit 601
    }
}
local parity_file "`bench_prefix'data/parity.csv"
local scale_file  "`bench_prefix'data/scale.csv"
local out_file    "`bench_prefix'stata_results.json"
confirm file "`scale_file'"

// ---------------------------------------------------------------------------
// Mata Reference Physics, Weibull MLE, Wake Model & Block-Bootstrap Kernels
// ---------------------------------------------------------------------------
mata:
mata clear

struct WSConstants {
    real scalar solar_constant
    real scalar std_pressure_pa
    real scalar std_air_density
    real scalar dry_air_rd
    real scalar min_cos_z
    real scalar rb_max_zenith_deg
    real scalar pvwatts_t_ref
    real scalar pvwatts_g_ref
    real scalar pvwatts_inv_eff_ref
    real scalar jensen_k_onshore
    real scalar turbine_rated_kw
    real scalar turbine_rotor_d
    real scalar turbine_hub_h
    real scalar turbine_cut_in
    real scalar turbine_cut_out
    real scalar turbine_ct
    real scalar anemometer_h
    real scalar shear_alpha
    real scalar deg2rad
    real scalar rad2deg
    real scalar two_pi
}

struct WSConstants scalar ws_consts()
{
    struct WSConstants scalar c
    c.solar_constant      = 1367.0
    c.std_pressure_pa     = 101325.0
    c.std_air_density     = 1.225
    c.dry_air_rd          = 287.058
    c.min_cos_z           = 0.065
    c.rb_max_zenith_deg   = 85.0
    c.pvwatts_t_ref       = 25.0
    c.pvwatts_g_ref       = 1000.0
    c.pvwatts_inv_eff_ref = 0.9637
    c.jensen_k_onshore    = 0.075
    c.turbine_rated_kw    = 3400.0
    c.turbine_rotor_d     = 130.0
    c.turbine_hub_h       = 110.0
    c.turbine_cut_in      = 3.0
    c.turbine_cut_out     = 25.0
    c.turbine_ct          = 0.8
    c.anemometer_h        = 10.0
    c.shear_alpha         = 1.0 / 7.0
    c.deg2rad             = pi() / 180.0
    c.rad2deg             = 180.0 / pi()
    c.two_pi              = 2.0 * pi()
    return(c)
}

string scalar jnum(real scalar x)
{
    string scalar s
    if (missing(x)) {
        return("null")
    }
    if (x == 0) {
        return("0")
    }
    s = strtrim(strofreal(x, "%24.17g"))
    if (substr(s, 1, 1) == ".") {
        s = "0" + s
    }
    else if (substr(s, 1, 2) == "-.") {
        s = "-0." + substr(s, 3, .)
    }
    return(s)
}

string scalar jint(real scalar x)
{
    if (missing(x)) {
        return("null")
    }
    return(strtrim(strofreal(round(x), "%24.0f")))
}

string scalar jstr(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, `"""', `"\""', .)
    return(`"""' + out + `"""')
}

real colvector ws_clamp_vec(real colvector v, real scalar lo, real scalar hi)
{
    real colvector out, idx
    out = v
    idx = selectindex(out :> hi)
    if (length(idx) > 0) out[idx] = J(length(idx), 1, hi)
    idx = selectindex(out :< lo)
    if (length(idx) > 0) out[idx] = J(length(idx), 1, lo)
    return(out)
}

real colvector ws_max0_vec(real colvector v)
{
    real colvector out, idx
    out = v
    idx = selectindex(out :< 0)
    if (length(idx) > 0) out[idx] = J(length(idx), 1, 0)
    return(out)
}

real colvector ws_standard_pressure(real colvector elev_m, struct WSConstants scalar c)
{
    return(c.std_pressure_pa :* ((1.0 :- 2.25577e-5 :* elev_m) :^ 5.25588))
}

struct WSSolarOut {
    real colvector zenith_deg
    real colvector azimuth_deg
    real colvector air_mass_relative
    real colvector air_mass_absolute
    real colvector dni_w_m2
    real colvector dhi_w_m2
    real colvector poa_global_w_m2
    real colvector aoi_deg
    real colvector cell_temp_c
    real colvector p_dc_kw
    real colvector p_ac_kw
    real colvector clipped_kw
}

struct WSSolarOut scalar ws_solar_physics(
    real colvector doy,
    real colvector hour_utc,
    real colvector lat_deg,
    real colvector lon_deg,
    real colvector elev_m,
    real colvector ghi,
    real colvector temp_air,
    real colvector ws,
    real colvector cap_mw,
    real colvector tilt_deg,
    real colvector azimuth_deg,
    string scalar model,
    real scalar need_details,
    struct WSConstants scalar c
)
{
    struct WSSolarOut scalar out
    real scalar n, cos_z_cap
    real colvector pressure_pa, b, sin_b, cos_b, sin_2b, cos_2b, sin_3b, cos_3b
    real colvector e0, g_on, dec, eot, tst, omega, idx_w
    real colvector phi, sin_phi, cos_phi, sin_dec, cos_dec, sin_om, cos_om
    real colvector cos_z, zenith_rad, zenith_deg, sin_z
    real colvector y_s, x_s, az_rad, sing_idx
    real colvector day_z, zd, cz, amr, am_rel, am_abs
    real colvector mu, active, ga, go, ma, cza, kt, kd, i_low, i_mid, km, dhi_a, dni_a, cap_idx
    real colvector act_d, ama, amp, k_nc, lo_kt, hi_kt, kl, kh, a_c, b_c, c_c, delta_kn, kn, ma_lim
    real colvector dni, dhi, beta, sin_beta, cos_beta, gamma_p, cos_aoi, cos_aoi_pos
    real colvector czp, mu_rb, rb, poa_direct, ai, poa_sky, poa_ground, poa_global
    real colvector t_mod, t_cell, dc_cap_kw, p_dc, p_dc_net, p_ac0, p_dc0_inv, zeta
    real colvector p_ac, p_clip, high_idx, mid_idx, zm, eta, ok_idx

    n = rows(ghi)
    pressure_pa = ws_standard_pressure(elev_m, c)

    b = (c.two_pi / 365.0) :* (doy :- 1.0 :+ (hour_utc :- 12.0) :/ 24.0)
    sin_b  = sin(b)
    cos_b  = cos(b)
    sin_2b = sin(2.0 :* b)
    cos_2b = cos(2.0 :* b)
    sin_3b = sin(3.0 :* b)
    cos_3b = cos(3.0 :* b)

    e0 = 1.000110 :+ 0.034221 :* cos_b :+ 0.001280 :* sin_b :+ 0.000719 :* cos_2b :+ 0.000077 :* sin_2b
    g_on = c.solar_constant :* e0

    dec = 0.006918 :- 0.399912 :* cos_b :+ 0.070257 :* sin_b :- 0.006758 :* cos_2b :+ 0.000907 :* sin_2b :- 0.002697 :* cos_3b :+ 0.001480 :* sin_3b
    eot = 229.18 :* (0.000075 :+ 0.001868 :* cos_b :- 0.032077 :* sin_b :- 0.014615 :* cos_2b :- 0.04089 :* sin_2b)

    tst = 60.0 :* hour_utc :+ 4.0 :* lon_deg :+ eot
    omega = mod(c.deg2rad :* (tst :/ 4.0 :- 180.0) :+ pi(), c.two_pi) :- pi()
    idx_w = selectindex(omega :<= -pi())
    if (length(idx_w) > 0) omega[idx_w] = J(length(idx_w), 1, pi())

    phi     = lat_deg :* c.deg2rad
    sin_phi = sin(phi)
    cos_phi = cos(phi)
    sin_dec = sin(dec)
    cos_dec = cos(dec)
    sin_om  = sin(omega)
    cos_om  = cos(omega)

    cos_z = ws_clamp_vec(sin_phi :* sin_dec :+ cos_phi :* cos_dec :* cos_om, -1.0, 1.0)
    zenith_rad = acos(cos_z)
    zenith_deg = zenith_rad :* c.rad2deg
    sin_z = sin(zenith_rad)

    // Note: Mata atan2(x, y) reverses C/Python atan2(y, x) argument order!
    y_s = -cos_dec :* sin_om
    x_s = cos_phi :* sin_dec :- sin_phi :* cos_dec :* cos_om
    az_rad = mod(atan2(x_s, y_s), c.two_pi)
    sing_idx = selectindex((x_s :* x_s :+ y_s :* y_s) :< 1e-30)
    if (length(sing_idx) > 0) az_rad[sing_idx] = J(length(sing_idx), 1, pi())

    am_rel = J(0, 1, .)
    am_abs = J(0, 1, .)
    if (need_details | model == "disc") {
        day_z = selectindex(zenith_deg :< 90.0)
        am_rel = J(n, 1, .)
        am_abs = J(n, 1, .)
        if (length(day_z) > 0) {
            zd = zenith_deg[day_z]
            cz = cos_z[day_z]
            amr = 1.0 :/ (cz :+ 0.50572 :* ((96.07995 :- zd) :^ (-1.6364)))
            am_rel[day_z] = amr
            am_abs[day_z] = amr :* (pressure_pa[day_z] :/ c.std_pressure_pa)
        }
    }

    // GHI -> (DNI, DHI) decomposition
    mu = cos_z
    idx_w = selectindex(mu :< c.min_cos_z)
    if (length(idx_w) > 0) mu[idx_w] = J(length(idx_w), 1, c.min_cos_z)

    dni = J(n, 1, 0.0)
    dhi = J(n, 1, 0.0)

    if (model == "erbs") {
        active = selectindex((ghi :> 0.0) :& (cos_z :> 0.0))
        if (length(active) > 0) {
            ga  = ghi[active]
            go  = g_on[active]
            ma  = mu[active]
            cza = cos_z[active]
            kt  = ws_clamp_vec(ga :/ (go :* ma), 0.0, 1.0)

            kd = J(length(kt), 1, 0.165)
            i_low = selectindex(kt :<= 0.22)
            i_mid = selectindex((kt :> 0.22) :& (kt :<= 0.80))
            if (length(i_low) > 0) {
                kd[i_low] = 1.0 :- 0.09 :* kt[i_low]
            }
            if (length(i_mid) > 0) {
                km = kt[i_mid]
                kd[i_mid] = 0.9511 :+ km :* (-0.1604 :+ km :* (4.388 :+ km :* (-16.638 :+ 12.336 :* km)))
            }

            dhi_a = kd :* ga
            dni_a = (ga :- dhi_a) :/ ma
            cap_idx = selectindex(dni_a :> go)
            if (length(cap_idx) > 0) {
                dni_a[cap_idx] = go[cap_idx]
                dhi_a[cap_idx] = ws_max0_vec(ga[cap_idx] :- go[cap_idx] :* cza[cap_idx])
            }
            dni[active] = dni_a
            dhi[active] = dhi_a
        }
    }
    else {
        act_d = selectindex((ghi :> 0.0) :& (cos_z :> 0.0) :& (zenith_deg :< 90.0))
        if (length(act_d) > 0) {
            ga  = ghi[act_d]
            go  = g_on[act_d]
            ma  = mu[act_d]
            cza = cos_z[act_d]
            kt  = ws_clamp_vec(ga :/ (go :* ma), 0.0, 1.0)

            ama = am_abs[act_d]
            amp = ama
            idx_w = selectindex(amp :> 12.0)
            if (length(idx_w) > 0) amp[idx_w] = J(length(idx_w), 1, 12.0)
            k_nc = 0.866 :+ amp :* (-0.122 :+ amp :* (0.0121 :+ amp :* (-0.000653 :+ 0.0000144 :* amp)))

            a_c = J(length(kt), 1, 0.0)
            b_c = J(length(kt), 1, 0.0)
            c_c = J(length(kt), 1, 0.0)
            lo_kt = selectindex(kt :<= 0.60)
            hi_kt = selectindex(kt :> 0.60)
            if (length(lo_kt) > 0) {
                kl = kt[lo_kt]
                a_c[lo_kt] = 0.512 :+ kl :* (-1.56 :+ kl :* (2.286 :- 2.222 :* kl))
                b_c[lo_kt] = 0.370 :+ 0.962 :* kl
                c_c[lo_kt] = -0.280 :+ kl :* (0.932 :- 2.048 :* kl)
            }
            if (length(hi_kt) > 0) {
                kh = kt[hi_kt]
                a_c[hi_kt] = -5.743 :+ kh :* (21.77 :+ kh :* (-27.49 :+ 11.56 :* kh))
                b_c[hi_kt] = 41.40 :+ kh :* (-118.5 :+ kh :* (66.05 :+ 31.90 :* kh))
                c_c[hi_kt] = -47.01 :+ kh :* (184.2 :+ kh :* (-222.0 :+ 73.81 :* kh))
            }

            delta_kn = a_c :+ b_c :* exp(c_c :* ama)
            kn = ws_max0_vec(k_nc :- delta_kn)
            dni_a = go :* kn
            ma_lim = ga :/ ma
            idx_w = selectindex(dni_a :> ma_lim)
            if (length(idx_w) > 0) dni_a[idx_w] = ma_lim[idx_w]
            dhi_a = ws_max0_vec(ga :- dni_a :* cza)
            dni[act_d] = dni_a
            dhi[act_d] = dhi_a
        }
    }

    // Hay & Davies (1980) POA
    beta     = tilt_deg :* c.deg2rad
    sin_beta = sin(beta)
    cos_beta = cos(beta)
    gamma_p  = azimuth_deg :* c.deg2rad

    cos_aoi = ws_clamp_vec(cos_z :* cos_beta :+ sin_z :* sin_beta :* cos(az_rad :- gamma_p), -1.0, 1.0)
    cos_aoi_pos = ws_max0_vec(cos_aoi)

    poa_direct = J(n, 1, 0.0)
    rb = J(n, 1, 0.0)
    czp = selectindex(cos_z :> 0.0)
    if (length(czp) > 0) {
        poa_direct[czp] = dni[czp] :* cos_aoi_pos[czp]
        cos_z_cap = cos(c.rb_max_zenith_deg * c.deg2rad)
        mu_rb = cos_z[czp]
        idx_w = selectindex(mu_rb :< cos_z_cap)
        if (length(idx_w) > 0) mu_rb[idx_w] = J(length(idx_w), 1, cos_z_cap)
        rb[czp] = cos_aoi_pos[czp] :/ mu_rb
    }

    ai = ws_clamp_vec(dni :/ g_on, 0.0, 1.0)
    poa_sky = dhi :* (ai :* rb :+ (1.0 :- ai) :* 0.5 :* (1.0 :+ cos_beta))
    poa_ground = ghi :* (0.2 * 0.5) :* (1.0 :- cos_beta)
    poa_global = poa_direct :+ poa_sky :+ poa_ground

    // PVWatts v5 thermal, DC & inverter clipping AC power
    t_mod  = poa_global :* exp(-3.56 :- 0.0750 :* ws) :+ temp_air
    t_cell = t_mod :+ (poa_global :/ c.pvwatts_g_ref) :* 3.0

    dc_cap_kw = cap_mw :* (1000.0 * 1.20)
    p_dc = ws_max0_vec((poa_global :/ c.pvwatts_g_ref) :* dc_cap_kw :* (1.0 :+ (-0.0047) :* (t_cell :- c.pvwatts_t_ref)))
    p_dc_net = p_dc :* (1.0 - 0.1408)

    p_ac0 = dc_cap_kw :/ 1.20
    p_dc0_inv = p_ac0 :/ 0.96
    zeta = p_dc_net :/ p_dc0_inv

    p_ac   = J(n, 1, 0.0)
    p_clip = J(n, 1, 0.0)
    high_idx = selectindex(zeta :>= 1.0)
    if (length(high_idx) > 0) {
        p_ac[high_idx]   = p_ac0[high_idx]
        p_clip[high_idx] = p_ac0[high_idx] :* (zeta[high_idx] :- 1.0)
    }
    mid_idx = selectindex((zeta :> 0.0) :& (zeta :< 1.0))
    if (length(mid_idx) > 0) {
        zm = zeta[mid_idx]
        eta = (0.96 / c.pvwatts_inv_eff_ref) :* (-0.0162 :* zm :- 0.0059 :/ zm :+ 0.9858)
        ok_idx = selectindex(eta :> 0.0)
        if (length(ok_idx) > 0) {
            p_ac[mid_idx[ok_idx]] = eta[ok_idx] :* p_dc_net[mid_idx[ok_idx]]
        }
    }

    out.poa_global_w_m2 = poa_global
    out.p_ac_kw         = p_ac
    out.clipped_kw      = p_clip
    if (need_details) {
        out.zenith_deg        = zenith_deg
        out.azimuth_deg       = az_rad :* c.rad2deg
        out.air_mass_relative = am_rel
        out.air_mass_absolute = am_abs
        out.dni_w_m2          = dni
        out.dhi_w_m2          = dhi
        out.aoi_deg           = acos(cos_aoi) :* c.rad2deg
        out.cell_temp_c       = t_cell
        out.p_dc_kw           = p_dc
    }
    return(out)
}

// ---------------------------------------------------------------------------
// Weibull 2-Parameter MLE (Safeguarded Log-Space Newton-Raphson + Fisher Info)
// ---------------------------------------------------------------------------
struct WSWeibullOut {
    real scalar n_valid
    real scalar n_censored_calm
    real scalar shape_k
    real scalar scale_c
    real scalar bias_corrected_k
    real scalar std_err_k
    real scalar std_err_c
    real scalar cov_kc
    real scalar log_likelihood
    real scalar aic
    real scalar bic
    real scalar mean_speed
    real scalar variance
    real scalar mean_power_density_w_m2
    real scalar iterations
    real scalar score_residual
}

struct WSWeibullOut scalar ws_fit_weibull_nr(
    real colvector speeds,
    real scalar censor_calm,
    struct WSConstants scalar cst
)
{
    struct WSWeibullOut scalar out
    real colvector pos, log_v, sx, u, diff, z, delta
    real scalar n, n_calm, max_x, sum_x, mean_sx, k0, theta, t_lo, t_hi
    real scalar k_val, w, mu, h, sig_sq, hp, cand, next_t, k_prev, k_next
    real scalar iter, ln_c, c_val, i_kk, i_kc, i_cc, det, ll, g1, g2, g3

    if (censor_calm) {
        pos = select(speeds, speeds :> 0.0)
        n_calm = rows(speeds) - rows(pos)
    }
    else {
        pos = speeds
        n_calm = 0
    }
    n = rows(pos)
    log_v = ln(pos)
    max_x = max(log_v)
    sum_x = sum(log_v)
    sx = log_v :- max_x
    mean_sx = mean(sx)

    k0 = pi() / (sqrt(6.0) * sqrt(variance(log_v)))
    theta = ln(k0)
    t_lo = theta
    t_hi = theta

    k_val = exp(theta)
    u = exp(k_val :* sx)
    w = sum(u)
    mu = sum(u :* sx) / w
    h = exp(-theta) + mean_sx - mu
    diff = sx :- mu
    sig_sq = sum(u :* diff :* diff) / w
    if (sig_sq < 0) sig_sq = 0
    hp = -exp(-theta) - k_val * sig_sq

    if (h > 0.0) {
        for (iter = 1; iter <= 120; iter++) {
            t_hi = t_hi + 1.0
            k_val = exp(t_hi)
            u = exp(k_val :* sx)
            w = sum(u)
            mu = sum(u :* sx) / w
            if (exp(-t_hi) + mean_sx - mu < 0.0) break
            t_lo = t_hi
        }
    }
    else if (h < 0.0) {
        for (iter = 1; iter <= 120; iter++) {
            t_lo = t_lo - 1.0
            k_val = exp(t_lo)
            u = exp(k_val :* sx)
            w = sum(u)
            mu = sum(u :* sx) / w
            if (exp(-t_lo) + mean_sx - mu > 0.0) break
            t_hi = t_lo
        }
    }

    // Re-evaluate at theta so u, w, h, hp match theta cleanly
    k_val = exp(theta)
    u = exp(k_val :* sx)
    w = sum(u)
    mu = sum(u :* sx) / w
    h = exp(-theta) + mean_sx - mu
    diff = sx :- mu
    sig_sq = sum(u :* diff :* diff) / w
    if (sig_sq < 0) sig_sq = 0
    hp = -exp(-theta) - k_val * sig_sq

    out.iterations = 0
    if (abs(h) > 1e-13) {
        for (iter = 1; iter <= 100; iter++) {
            out.iterations = iter
            if (h > 0.0) t_lo = theta
            else t_hi = theta

            if (!missing(hp) & hp < 0.0) cand = theta - h / hp
            else cand = 0.5 * (t_lo + t_hi)

            if (!missing(cand) & cand > t_lo & cand < t_hi) next_t = cand
            else next_t = 0.5 * (t_lo + t_hi)

            k_prev = exp(theta)
            k_next = exp(next_t)
            theta = next_t

            k_val = k_next
            u = exp(k_val :* sx)
            w = sum(u)
            mu = sum(u :* sx) / w
            h = exp(-theta) + mean_sx - mu
            diff = sx :- mu
            sig_sq = sum(u :* diff :* diff) / w
            if (sig_sq < 0) sig_sq = 0
            hp = -exp(-theta) - k_val * sig_sq

            if (abs(h) <= 1e-15 | (abs(h) <= 1e-13 & abs(k_next - k_prev) <= 1e-13 * (1.0 + k_prev))) {
                break
            }
        }
    }

    k_val = exp(theta)
    ln_c = max_x + ln(w / n) / k_val
    c_val = exp(ln_c)

    z = u :* (n / w)
    delta = log_v :- ln_c
    i_kk = n / (k_val * k_val) + sum(z :* delta :* delta)
    i_kc = -(k_val / c_val) * sum(z :* delta)
    i_cc = (n * k_val * k_val) / (c_val * c_val)
    det = i_kk * i_cc - i_kc * i_kc

    ll = n * ln(k_val) - n * k_val * ln_c + (k_val - 1.0) * sum_x - n
    g1 = exp(lngamma(1.0 + 1.0 / k_val))
    g2 = exp(lngamma(1.0 + 2.0 / k_val))
    g3 = exp(lngamma(1.0 + 3.0 / k_val))

    out.n_valid                 = n
    out.n_censored_calm         = n_calm
    out.shape_k                 = k_val
    out.scale_c                 = c_val
    out.bias_corrected_k        = (n >= 3 ? k_val * (n - 2.0) / (n - 0.68) : k_val)
    out.std_err_k               = sqrt(i_cc / det)
    out.std_err_c               = sqrt(i_kk / det)
    out.cov_kc                  = -i_kc / det
    out.log_likelihood          = ll
    out.aic                     = 4.0 - 2.0 * ll
    out.bic                     = 2.0 * ln(n) - 2.0 * ll
    out.mean_speed              = c_val * g1
    out.variance                = max((0.0, c_val * c_val * (g2 - g1 * g1)))
    out.mean_power_density_w_m2 = 0.5 * cst.std_air_density * (c_val ^ 3) * g3
    out.score_residual          = abs(h)
    return(out)
}

real matrix ws_fit_weibull_matrix(real matrix speeds_mat)
{
    real scalar n_h, n_s, j, iter, max_x, mean_sx, sd_x, theta, next_t, k_val, k_next, w, mu, inv_k, h, var_w, hp, step, conv
    real colvector lv, sx, d0, u, dd
    real matrix out

    n_h = rows(speeds_mat)
    n_s = cols(speeds_mat)
    out = J(n_s, 2, 0.0)
    for (j = 1; j <= n_s; j++) {
        lv = ln(speeds_mat[, j])
        max_x = max(lv)
        sx = lv :- max_x
        mean_sx = mean(sx)
        d0 = sx :- mean_sx
        sd_x = sqrt(sum(d0 :* d0) / (n_h - 1.0))
        theta = ln(pi() / (sqrt(6.0) * sd_x))
        if (theta > 700.0) theta = 700.0
        else if (theta < -700.0) theta = -700.0

        conv = 0
        for (iter = 1; iter <= 100; iter++) {
            k_val = exp(theta)
            u = exp(k_val :* sx)
            w = sum(u)
            mu = sum(u :* sx) / w
            inv_k = exp(-theta)
            h = inv_k + mean_sx - mu
            dd = sx :- mu
            var_w = sum(u :* dd :* dd) / w
            hp = -inv_k - k_val * var_w
            step = h / hp
            if (step > 2.0) step = 2.0
            else if (step < -2.0) step = -2.0
            next_t = theta - step
            if (next_t > 700.0) next_t = 700.0
            else if (next_t < -700.0) next_t = -700.0
            k_next = exp(next_t)
            theta = next_t
            if (abs(h) <= 1e-13 & abs(k_next - k_val) <= 1e-13 * (1.0 + k_val)) {
                conv = 1
                break
            }
        }
        k_val = exp(theta)
        u = exp(k_val :* sx)
        if (!conv & abs(exp(-theta) + mean_sx - sum(u :* sx) / sum(u)) > 1e-13) {
            _error(3498, "ws_fit_weibull_matrix failed to converge")
        }
        out[j, 1] = k_val
        out[j, 2] = exp(max_x + ln(mean(u)) / k_val)
    }
    return(out)
}

// ---------------------------------------------------------------------------
// IEC 61400-12-1 Natural C^2 Cubic Spline & Jensen/Katic Wake Model
// ---------------------------------------------------------------------------
struct WSSpline {
    real colvector knots_x
    real colvector a
    real colvector b
    real colvector c
    real colvector d
}

struct WSSpline scalar ws_build_turbine_spline()
{
    struct WSSpline scalar sp
    real colvector x, y, h, rhs, m_inner, m
    real matrix A
    real scalar n, seg, j, k

    x = (3.0 \ 4.0 \ 5.0 \ 6.0 \ 7.0 \ 8.0 \ 9.0 \ 10.0 \ 11.0 \ 15.0 \ 25.0)
    y = (0.0 \ 180.0 \ 420.0 \ 780.0 \ 1280.0 \ 1920.0 \ 2650.0 \ 3200.0 \ 3400.0 \ 3400.0 \ 3400.0)
    n = rows(x)
    seg = n - 1
    h = x[2::n] :- x[1::seg]

    k = seg - 1
    A = J(k, k, 0.0)
    rhs = J(k, 1, 0.0)
    for (j = 1; j <= k; j++) {
        if (j > 1) A[j, j - 1] = h[j]
        A[j, j] = 2.0 * (h[j] + h[j + 1])
        if (j < k) A[j, j + 1] = h[j + 1]
        rhs[j] = 6.0 * ((y[j + 2] - y[j + 1]) / h[j + 1] - (y[j + 1] - y[j]) / h[j])
    }
    m_inner = lusolve(A, rhs)
    m = 0.0 \ m_inner \ 0.0

    sp.knots_x = x
    sp.a = y[1::seg]
    sp.b = (y[2::n] :- y[1::seg]) :/ h :- (h :/ 6.0) :* (2.0 :* m[1::seg] :+ m[2::n])
    sp.c = 0.5 :* m[1::seg]
    sp.d = (m[2::n] :- m[1::seg]) :/ (6.0 :* h)
    return(sp)
}

real colvector ws_eval_turbine_kw(
    struct WSSpline scalar sp,
    real colvector v_hub,
    real colvector air_density,
    struct WSConstants scalar cst
)
{
    real colvector v_eq, out, env, ve, idx, dx, vals
    real scalar j

    v_eq = v_hub :* ((air_density :/ cst.std_air_density) :^ (1.0 / 3.0))
    out = J(rows(v_eq), 1, 0.0)
    env = selectindex((v_eq :>= cst.turbine_cut_in) :& (v_eq :<= cst.turbine_cut_out))
    if (length(env) > 0) {
        ve = v_eq[env]
        idx = J(rows(ve), 1, 1)
        for (j = 2; j <= 10; j++) {
            idx = idx :+ (ve :>= sp.knots_x[j])
        }
        dx = ve :- sp.knots_x[idx]
        vals = sp.a[idx] :+ dx :* (sp.b[idx] :+ dx :* (sp.c[idx] :+ dx :* sp.d[idx]))
        out[env] = ws_clamp_vec(vals, 0.0, cst.turbine_rated_kw)
    }
    return(out)
}

real colvector ws_circle_overlap_vec(real scalar r1, real colvector r2, real colvector d)
{
    real colvector out, full_ov, part, rp, dp, r2_sq, d_sq, c1, c2, lam, area, r_min, val
    real scalar inv_area, r1_sq

    out = J(rows(d), 1, 0.0)
    inv_area = 1.0 / (pi() * r1 * r1)
    r1_sq = r1 * r1

    full_ov = selectindex(d :<= abs(r1 :- r2))
    if (length(full_ov) > 0) {
        r_min = r2[full_ov]
        val = selectindex(r_min :> r1)
        if (length(val) > 0) r_min[val] = J(length(val), 1, r1)
        out[full_ov] = ws_clamp_vec((pi() :* r_min :* r_min) :* inv_area, 0.0, 1.0)
    }

    part = selectindex((d :< (r1 :+ r2)) :& (d :> abs(r1 :- r2)))
    if (length(part) > 0) {
        rp = r2[part]
        dp = d[part]
        r2_sq = rp :* rp
        d_sq  = dp :* dp
        c1 = ws_clamp_vec((d_sq :+ r1_sq :- r2_sq) :/ (2.0 * r1 :* dp), -1.0, 1.0)
        c2 = ws_clamp_vec((d_sq :+ r2_sq :- r1_sq) :/ (2.0 :* dp :* rp), -1.0, 1.0)
        lam = ws_max0_vec((-dp :+ r1 :+ rp) :* (dp :+ r1 :- rp) :* (dp :- r1 :+ rp) :* (dp :+ r1 :+ rp))
        area = r1_sq :* acos(c1) :+ r2_sq :* acos(c2) :- 0.5 :* sqrt(lam)
        out[part] = ws_clamp_vec(area :* inv_area, 0.0, 1.0)
    }
    return(out)
}

struct WSWakeOut {
    real colvector gross_kw
    real colvector net_kw
    real matrix deficits
}

struct WSWakeOut scalar ws_eval_farm_wake(
    real matrix coords,
    real colvector v_hub,
    real colvector wind_dir_deg,
    real colvector air_density,
    struct WSSpline scalar sp,
    real scalar return_deficits,
    struct WSConstants scalar cst
)
{
    struct WSWakeOut scalar out
    real scalar n_t, n_obs, r0, base_def, i, j, rx, ry
    real colvector theta_w, u_dx, u_dy, u_cx, u_cy, dv_sq, x_ij, down, xd, r_wake, d_ij, phi, dv, def_j, v_eff_j, net_kw

    n_t = rows(coords)
    n_obs = rows(v_hub)
    r0 = 0.5 * cst.turbine_rotor_d
    base_def = 1.0 - sqrt(1.0 - cst.turbine_ct)

    theta_w = wind_dir_deg :* cst.deg2rad
    u_dx = -sin(theta_w)
    u_dy = -cos(theta_w)
    u_cx = cos(theta_w)
    u_cy = -sin(theta_w)

    net_kw = J(n_obs, 1, 0.0)
    if (return_deficits) out.deficits = J(n_obs, n_t, 0.0)

    for (j = 1; j <= n_t; j++) {
        dv_sq = J(n_obs, 1, 0.0)
        for (i = 1; i <= n_t; i++) {
            if (i == j) continue
            rx = coords[j, 1] - coords[i, 1]
            ry = coords[j, 2] - coords[i, 2]
            x_ij = rx :* u_dx :+ ry :* u_dy
            down = selectindex(x_ij :> 0.0)
            if (length(down) == 0) continue
            xd = x_ij[down]
            r_wake = r0 :+ cst.jensen_k_onshore :* xd
            d_ij = abs(rx :* u_cx[down] :+ ry :* u_cy[down])
            phi = ws_circle_overlap_vec(r0, r_wake, d_ij)
            dv = base_def :* ((r0 :/ r_wake) :^ 2) :* phi
            dv_sq[down] = dv_sq[down] :+ dv :* dv
        }
        def_j = sqrt(dv_sq)
        if (return_deficits) out.deficits[, j] = def_j
        v_eff_j = v_hub :* ws_max0_vec(1.0 :- def_j)
        net_kw = net_kw :+ ws_eval_turbine_kw(sp, v_eff_j, air_density, cst)
    }

    out.gross_kw = n_t :* ws_eval_turbine_kw(sp, v_hub, air_density, cst)
    out.net_kw   = net_kw
    return(out)
}

// ---------------------------------------------------------------------------
// Hirth (2013) Economics & 30-Year Circular Block Bootstrap
// ---------------------------------------------------------------------------
struct WSMarketOut {
    real scalar total_generation_mwh
    real scalar total_revenue_usd
    real scalar capacity_factor
    real scalar baseload_price_usd_mwh
    real scalar capture_price_usd_mwh
    real scalar value_factor
    real scalar profile_cost_usd_mwh
    real scalar gen_price_correlation
    real scalar negative_price_hours
    real scalar curtailed_revenue_delta_usd
}

struct WSMarketOut scalar ws_market_metrics(
    real colvector gen_mw,
    real colvector price,
    real scalar capacity_mw,
    real scalar dt_hours
)
{
    struct WSMarketOut scalar out
    real colvector e, neg_idx
    real scalar n, tot_e, tot_r, p_base, p_cap, sg, sp

    n = rows(gen_mw)
    e = gen_mw :* dt_hours
    tot_e = sum(e)
    tot_r = sum(e :* price)
    p_base = mean(price)
    p_cap  = tot_r / tot_e

    out.total_generation_mwh   = tot_e
    out.total_revenue_usd      = tot_r
    out.capacity_factor        = tot_e / (capacity_mw * n * dt_hours)
    out.baseload_price_usd_mwh = p_base
    out.capture_price_usd_mwh  = p_cap
    out.value_factor           = (abs(p_base) <= 1e-15 ? . : p_cap / p_base)
    out.profile_cost_usd_mwh   = p_base - p_cap

    sg = variance(gen_mw)
    sp = variance(price)
    if (sg > 0.0 & sp > 0.0) {
        out.gen_price_correlation = correlation((gen_mw, price))[1, 2]
    }
    else {
        out.gen_price_correlation = 0.0
    }

    neg_idx = selectindex(price :< 0.0)
    out.negative_price_hours = length(neg_idx)
    out.curtailed_revenue_delta_usd = (length(neg_idx) > 0 ? sum(e[neg_idx] :* (-price[neg_idx])) : 0.0)
    return(out)
}

real scalar ws_quantile_type7_sorted(real colvector s, real scalar q)
{
    real scalar b, h, j, g, j1, j2
    b = rows(s)
    if (b == 1) return(s[1])
    h = q * (b - 1.0)
    j = floor(h)
    g = h - j
    j1 = j + 1
    j2 = (j1 < b ? j1 + 1 : b)
    return((1.0 - g) * s[j1] + g * s[j2])
}

struct WSQuantiles {
    real scalar mean
    real scalar std_dev
    real scalar p99
    real scalar p95
    real scalar p90
    real scalar p75
    real scalar p50
    real scalar p25
    real scalar p10
    real scalar p05
    real scalar p01
    real scalar cvar_p90
    real scalar cvar_p99
}

struct WSQuantiles scalar ws_summarize_quantiles(real colvector samples)
{
    struct WSQuantiles scalar out
    real colvector s
    real scalar b, k90, k99

    s = sort(samples, 1)
    b = rows(s)
    out.mean     = mean(s)
    out.std_dev  = (b >= 2 ? sqrt(variance(s)) : 0.0)
    out.p99      = ws_quantile_type7_sorted(s, 0.01)
    out.p95      = ws_quantile_type7_sorted(s, 0.05)
    out.p90      = ws_quantile_type7_sorted(s, 0.10)
    out.p75      = ws_quantile_type7_sorted(s, 0.25)
    out.p50      = ws_quantile_type7_sorted(s, 0.50)
    out.p25      = ws_quantile_type7_sorted(s, 0.75)
    out.p10      = ws_quantile_type7_sorted(s, 0.90)
    out.p05      = ws_quantile_type7_sorted(s, 0.95)
    out.p01      = ws_quantile_type7_sorted(s, 0.99)
    k90          = max((1, floor(0.10 * b)))
    k99          = max((1, floor(0.01 * b)))
    out.cvar_p90 = mean(s[1::k90])
    out.cvar_p99 = mean(s[1::k99])
    return(out)
}

real matrix ws_circ_block_sums(real matrix mat, real scalar block_len)
{
    real scalar t_obs, n_s, j
    real colvector idx_hi, idx_lo, tail_idx, v, p
    real matrix out

    t_obs = rows(mat)
    n_s   = cols(mat)
    out   = J(t_obs, n_s, 0.0)
    idx_hi   = (block_len + 1) :: (t_obs + block_len)
    idx_lo   = 1 :: t_obs
    tail_idx = 1 :: block_len

    for (j = 1; j <= n_s; j++) {
        v = mat[, j]
        p = 0.0 \ runningsum(v \ v[tail_idx])
        out[, j] = p[idx_hi] :- p[idx_lo]
    }
    return(out)
}

struct WSBootOut {
    struct WSQuantiles rowvector site_npv_q
    struct WSQuantiles rowvector site_cf_q
    struct WSQuantiles scalar port_npv_q
    struct WSQuantiles scalar port_ar_q
    real scalar sum_standalone_p90
    real scalar div_benefit_p90
    real scalar p90_to_p50_ratio
}

struct WSBootOut scalar ws_circular_block_bootstrap(
    real matrix gen_mw,
    real matrix price_mat,
    real rowvector caps_mw,
    real scalar horizon_years,
    real scalar hours_per_year,
    real scalar block_len_hours,
    real scalar n_reps,
    real scalar discount_rate,
    real scalar annual_degrad,
    real scalar compute_site_cf
)
{
    struct WSBootOut scalar out
    real scalar t_obs, n_sites, bpy, n_full, tail_len, r, y, k, s_idx, tot_hrs
    real colvector degrad, discount, deg_disc, deg_ann, port_npv, port_ar, site_p90s, br_sum_full, br_sum_tail
    real matrix rev_mat, b_r_full, b_r_tail, b_e_full, b_e_tail
    real matrix w_npv_full, w_npv_tail, w_ar_full, w_ar_tail, w_e_full, w_e_tail
    real matrix site_npv, site_cf, starts

    t_obs   = rows(gen_mw)
    n_sites = cols(gen_mw)
    bpy     = ceil(hours_per_year / block_len_hours)
    n_full  = bpy - 1
    tail_len = hours_per_year - block_len_hours * n_full

    rev_mat  = gen_mw :* price_mat
    b_r_tail = ws_circ_block_sums(rev_mat, tail_len)
    if (n_full > 0) b_r_full = ws_circ_block_sums(rev_mat, block_len_hours)
    rev_mat = J(0, 0, .)

    if (compute_site_cf) {
        b_e_tail = ws_circ_block_sums(gen_mw, tail_len)
        if (n_full > 0) b_e_full = ws_circ_block_sums(gen_mw, block_len_hours)
    }

    degrad   = (1.0 - annual_degrad) :^ ((1 :: horizon_years) :- 1.0)
    discount = (1.0 / (1.0 + discount_rate)) :^ (1 :: horizon_years)
    deg_disc = degrad :* discount
    deg_ann  = degrad :/ horizon_years

    w_npv_tail = J(n_reps, t_obs, 0.0)
    w_ar_tail  = J(n_reps, t_obs, 0.0)
    if (n_full > 0) {
        w_npv_full = J(n_reps, t_obs, 0.0)
        w_ar_full  = J(n_reps, t_obs, 0.0)
    }
    if (compute_site_cf) {
        w_e_tail = J(n_reps, t_obs, 0.0)
        if (n_full > 0) w_e_full = J(n_reps, t_obs, 0.0)
    }

    for (r = 1; r <= n_reps; r++) {
        starts = runiformint(horizon_years, bpy, 1, t_obs)
        for (y = 1; y <= horizon_years; y++) {
            for (k = 1; k <= n_full; k++) {
                s_idx = starts[y, k]
                w_npv_full[r, s_idx] = w_npv_full[r, s_idx] + deg_disc[y]
                w_ar_full[r, s_idx]  = w_ar_full[r, s_idx]  + deg_ann[y]
                if (compute_site_cf) w_e_full[r, s_idx] = w_e_full[r, s_idx] + degrad[y]
            }
            s_idx = starts[y, bpy]
            w_npv_tail[r, s_idx] = w_npv_tail[r, s_idx] + deg_disc[y]
            w_ar_tail[r, s_idx]  = w_ar_tail[r, s_idx]  + deg_ann[y]
            if (compute_site_cf) w_e_tail[r, s_idx] = w_e_tail[r, s_idx] + degrad[y]
        }
    }

    site_npv = w_npv_tail * b_r_tail
    br_sum_tail = rowsum(b_r_tail)
    port_ar = w_ar_tail * br_sum_tail
    w_npv_tail = J(0, 0, .)
    w_ar_tail  = J(0, 0, .)
    b_r_tail   = J(0, 0, .)
    if (n_full > 0) {
        site_npv = site_npv + w_npv_full * b_r_full
        br_sum_full = rowsum(b_r_full)
        port_ar = port_ar + w_ar_full * br_sum_full
        w_npv_full = J(0, 0, .)
        w_ar_full  = J(0, 0, .)
        b_r_full   = J(0, 0, .)
    }

    if (compute_site_cf) {
        site_cf = w_e_tail * b_e_tail
        w_e_tail = J(0, 0, .)
        b_e_tail = J(0, 0, .)
        if (n_full > 0) {
            site_cf = site_cf + w_e_full * b_e_full
            w_e_full = J(0, 0, .)
            b_e_full = J(0, 0, .)
        }
    }

    port_npv = rowsum(site_npv)
    site_p90s = J(n_sites, 1, 0.0)
    for (s_idx = 1; s_idx <= n_sites; s_idx++) {
        site_p90s[s_idx] = ws_quantile_type7_sorted(sort(site_npv[, s_idx], 1), 0.10)
    }

    if (n_sites <= 8) {
        out.site_npv_q = WSQuantiles(n_sites)
        for (s_idx = 1; s_idx <= n_sites; s_idx++) {
            out.site_npv_q[s_idx] = ws_summarize_quantiles(site_npv[, s_idx])
        }
        if (compute_site_cf) {
            tot_hrs = horizon_years * hours_per_year
            out.site_cf_q = WSQuantiles(n_sites)
            for (s_idx = 1; s_idx <= n_sites; s_idx++) {
                out.site_cf_q[s_idx] = ws_summarize_quantiles(site_cf[, s_idx] :/ (caps_mw[s_idx] * tot_hrs))
            }
        }
    }

    out.port_npv_q         = ws_summarize_quantiles(port_npv)
    out.port_ar_q          = ws_summarize_quantiles(port_ar)
    out.sum_standalone_p90 = sum(site_p90s)
    out.div_benefit_p90    = out.port_npv_q.p90 - out.sum_standalone_p90
    out.p90_to_p50_ratio   = (abs(out.port_npv_q.p50) > 1e-15 ? out.port_npv_q.p90 / out.port_npv_q.p50 : 0.0)
    return(out)
}

real scalar ws_median_vec(real colvector v)
{
    real colvector s
    real scalar n, mid
    s = sort(v, 1)
    n = rows(s)
    mid = floor(n / 2)
    if (mod(n, 2) == 1) return(s[mid + 1])
    return(0.5 * (s[mid] + s[mid + 1]))
}

// ---------------------------------------------------------------------------
// Parity Pipeline Execution + Stata Built-in Cross-Check Helpers
// ---------------------------------------------------------------------------
void ws_run_parity(string scalar path_str)
{
    struct WSConstants scalar cst
    struct WSSolarOut scalar erbs, disc
    struct WSMarketOut scalar solar_m, wind_m
    struct WSWeibullOut scalar wb_hub, wb_ref
    struct WSSpline scalar sp
    struct WSWakeOut scalar farm4, f2, f4
    struct WSBootOut scalar risk
    real colvector doy, hr, ghi, temp, ws, wd, lmp
    real colvector lat_v, lon_v, elev_v, cap_v, tilt_v, az_v
    real colvector day_idx, solar_gen_mw, wind_gen_mw, hub_speeds, rho, sp_eval, sp_vals, s_idx_vec
    real scalar n, lat, lon, elev, cap_mw, tilt, az, peak_idx0, step, cur, idx0, idx1
    real scalar pressure_pa, spacing, wind_gross_mwh, wind_net_mwh, wind_eff, wind_cap_mw, i
    real matrix coords_4, coords_2, gen_pair, price_pair

    cst = ws_consts()
    n = st_nobs()

    doy  = st_data(., "day_of_year")
    hr   = st_data(., "hour_utc")
    ghi  = st_data(., "ghi_w_m2")
    temp = st_data(., "temp_air_c")
    ws   = st_data(., "wind_speed_m_s")
    wd   = st_data(., "wind_dir_deg")
    lmp  = st_data(., "lmp_usd_mwh")

    lat    = st_data(1, "latitude_deg")
    lon    = st_data(1, "longitude_deg")
    elev   = st_data(1, "elevation_m")
    cap_mw = st_data(1, "capacity_mw")
    tilt   = st_data(1, "tilt_deg")
    az     = st_data(1, "azimuth_deg")

    lat_v  = J(n, 1, lat)
    lon_v  = J(n, 1, lon)
    elev_v = J(n, 1, elev)
    cap_v  = J(n, 1, cap_mw)
    tilt_v = J(n, 1, tilt)
    az_v   = J(n, 1, az)

    erbs = ws_solar_physics(doy, hr, lat_v, lon_v, elev_v, ghi, temp, ws, cap_v, tilt_v, az_v, "erbs", 1, cst)
    disc = ws_solar_physics(doy, hr, lat_v, lon_v, elev_v, ghi, temp, ws, cap_v, tilt_v, az_v, "disc", 1, cst)

    solar_gen_mw = erbs.p_ac_kw :* 1e-3
    solar_m = ws_market_metrics(solar_gen_mw, lmp, cap_mw, 1.0)
    day_idx = selectindex(erbs.air_mass_relative :< .)

    // Sample hours matching Rust cmd_parity & bench_python.py
    s_idx_vec = J(0, 1, 0)
    maxindex(ghi, 1, s_idx_vec, .)
    peak_idx0 = s_idx_vec[1] - 1
    s_idx_vec = J(0, 1, 0)
    step = max((1, floor(n / 6)))
    cur = 0
    while (cur < n & rows(s_idx_vec) < 6) {
        s_idx_vec = s_idx_vec \ cur
        cur = cur + step
    }
    if (!anyof(s_idx_vec, peak_idx0)) s_idx_vec = s_idx_vec \ peak_idx0
    s_idx_vec = sort(s_idx_vec, 1)

    // Wind physics
    hub_speeds = ws :* ((cst.turbine_hub_h / cst.anemometer_h) ^ cst.shear_alpha)
    wb_hub = ws_fit_weibull_nr(hub_speeds, any(ws :<= 0.0), cst)
    wb_ref = ws_fit_weibull_nr(ws, any(ws :<= 0.0), cst)

    sp = ws_build_turbine_spline()
    pressure_pa = cst.std_pressure_pa * ((1.0 - 2.25577e-5 * elev) ^ 5.25588)
    rho = pressure_pa :/ (cst.dry_air_rd :* (temp :+ 273.15))
    spacing = 7.0 * cst.turbine_rotor_d
    coords_4 = (0.0, 0.0 \ spacing, 0.0 \ 0.0, spacing \ spacing, spacing)
    coords_2 = (0.0, 0.0 \ spacing, 0.0)

    farm4 = ws_eval_farm_wake(coords_4, hub_speeds, wd, rho, sp, 0, cst)
    wind_gross_mwh = sum(farm4.gross_kw) * 1e-3
    wind_net_mwh   = sum(farm4.net_kw) * 1e-3
    wind_eff = (wind_gross_mwh > 0.0 ? min((1.0, max((0.0, wind_net_mwh / wind_gross_mwh)))) : 1.0)
    wind_cap_mw = 4.0 * cst.turbine_rated_kw * 1e-3
    wind_gen_mw = farm4.net_kw :* 1e-3
    wind_m = ws_market_metrics(wind_gen_mw, lmp, wind_cap_mw, 1.0)

    sp_eval = (8.0 \ 8.5 \ 11.0)
    sp_vals = ws_eval_turbine_kw(sp, sp_eval, J(3, 1, cst.std_air_density), cst)
    f2 = ws_eval_farm_wake(coords_2, 8.5, 270.0, cst.std_air_density, sp, 1, cst)
    f4 = ws_eval_farm_wake(coords_4, 8.5, 270.0, cst.std_air_density, sp, 0, cst)

    gen_pair   = (solar_gen_mw, wind_gen_mw)
    price_pair = (lmp, lmp)
    risk = ws_circular_block_bootstrap(gen_pair, price_pair, (cap_mw, wind_cap_mw), 30, min((n, 8760)), min((168, n)), 1000, 0.06, 0.005, 1)

    // Store parity metrics into Stata globals for JSON serialization
    st_global("WS_p_input", jstr(path_str))
    st_global("WS_p_site_id", jstr(st_sdata(1, "site_id")))
    st_global("WS_p_n_sites", jint(1))
    st_global("WS_p_n_rows", jint(n))
    st_global("WS_p_n_hours", jint(n))

    st_global("WS_s_daylight_hours", jint(length(day_idx)))
    st_global("WS_s_mean_zenith_deg", jnum(mean(erbs.zenith_deg)))
    st_global("WS_s_mean_azimuth_deg", jnum(mean(erbs.azimuth_deg)))
    st_global("WS_s_mean_am_rel", (length(day_idx) > 0 ? jnum(mean(erbs.air_mass_relative[day_idx])) : "null"))
    st_global("WS_s_mean_am_abs", (length(day_idx) > 0 ? jnum(mean(erbs.air_mass_absolute[day_idx])) : "null"))
    st_global("WS_s_total_ghi", jnum(sum(ghi) * 1e-3))
    st_global("WS_s_erbs_dni", jnum(sum(erbs.dni_w_m2) * 1e-3))
    st_global("WS_s_erbs_dhi", jnum(sum(erbs.dhi_w_m2) * 1e-3))
    st_global("WS_s_erbs_poa", jnum(sum(erbs.poa_global_w_m2) * 1e-3))
    st_global("WS_s_disc_dni", jnum(sum(disc.dni_w_m2) * 1e-3))
    st_global("WS_s_disc_dhi", jnum(sum(disc.dhi_w_m2) * 1e-3))
    st_global("WS_s_disc_poa", jnum(sum(disc.poa_global_w_m2) * 1e-3))
    st_global("WS_s_mean_tcell", jnum(mean(erbs.cell_temp_c)))
    st_global("WS_s_total_dc", jnum(sum(erbs.p_dc_kw) * 1e-3))
    st_global("WS_s_total_ac", jnum(sum(erbs.p_ac_kw) * 1e-3))
    st_global("WS_s_total_clip", jnum(sum(erbs.clipped_kw) * 1e-3))
    st_global("WS_s_cf", jnum(solar_m.capacity_factor))
    st_global("WS_s_pbase", jnum(solar_m.baseload_price_usd_mwh))
    st_global("WS_s_pcap", jnum(solar_m.capture_price_usd_mwh))
    st_global("WS_s_vf", jnum(solar_m.value_factor))
    st_global("WS_s_pcost", jnum(solar_m.profile_cost_usd_mwh))
    st_global("WS_s_corr", jnum(solar_m.gen_price_correlation))
    st_global("WS_s_neghrs", jint(solar_m.negative_price_hours))
    st_global("WS_s_curt", jnum(solar_m.curtailed_revenue_delta_usd))

    st_global("WS_sh_count", strofreal(rows(s_idx_vec)))
    for (i = 1; i <= rows(s_idx_vec); i++) {
        idx0 = s_idx_vec[i]
        idx1 = idx0 + 1
        st_global("WS_sh_" + strofreal(i) + "_hour_idx", jint(idx0))
        st_global("WS_sh_" + strofreal(i) + "_doy", jint(doy[idx1]))
        st_global("WS_sh_" + strofreal(i) + "_hour_utc", jnum(hr[idx1]))
        st_global("WS_sh_" + strofreal(i) + "_zenith", jnum(erbs.zenith_deg[idx1]))
        st_global("WS_sh_" + strofreal(i) + "_azimuth", jnum(erbs.azimuth_deg[idx1]))
        st_global("WS_sh_" + strofreal(i) + "_am_rel", jnum(erbs.air_mass_relative[idx1]))
        st_global("WS_sh_" + strofreal(i) + "_am_abs", jnum(erbs.air_mass_absolute[idx1]))
        st_global("WS_sh_" + strofreal(i) + "_erbs_dni", jnum(erbs.dni_w_m2[idx1]))
        st_global("WS_sh_" + strofreal(i) + "_erbs_dhi", jnum(erbs.dhi_w_m2[idx1]))
        st_global("WS_sh_" + strofreal(i) + "_disc_dni", jnum(disc.dni_w_m2[idx1]))
        st_global("WS_sh_" + strofreal(i) + "_disc_dhi", jnum(disc.dhi_w_m2[idx1]))
        st_global("WS_sh_" + strofreal(i) + "_poa", jnum(erbs.poa_global_w_m2[idx1]))
        st_global("WS_sh_" + strofreal(i) + "_aoi", jnum(erbs.aoi_deg[idx1]))
        st_global("WS_sh_" + strofreal(i) + "_tcell", jnum(erbs.cell_temp_c[idx1]))
        st_global("WS_sh_" + strofreal(i) + "_pdc", jnum(erbs.p_dc_kw[idx1]))
        st_global("WS_sh_" + strofreal(i) + "_pac", jnum(erbs.p_ac_kw[idx1]))
        st_global("WS_sh_" + strofreal(i) + "_clip", jnum(erbs.clipped_kw[idx1]))
    }

    st_global("WS_w_n_valid", jint(wb_hub.n_valid))
    st_global("WS_w_n_calm", jint(wb_hub.n_censored_calm))
    st_global("WS_w_hub_k", jnum(wb_hub.shape_k))
    st_global("WS_w_hub_c", jnum(wb_hub.scale_c))
    st_global("WS_w_hub_bk", jnum(wb_hub.bias_corrected_k))
    st_global("WS_w_hub_sek", jnum(wb_hub.std_err_k))
    st_global("WS_w_hub_sec", jnum(wb_hub.std_err_c))
    st_global("WS_w_hub_cov", jnum(wb_hub.cov_kc))
    st_global("WS_w_hub_ll", jnum(wb_hub.log_likelihood))
    st_global("WS_w_hub_aic", jnum(wb_hub.aic))
    st_global("WS_w_hub_bic", jnum(wb_hub.bic))
    st_global("WS_w_hub_mean", jnum(wb_hub.mean_speed))
    st_global("WS_w_hub_var", jnum(wb_hub.variance))
    st_global("WS_w_hub_mpd", jnum(wb_hub.mean_power_density_w_m2))
    st_global("WS_w_ref_k", jnum(wb_ref.shape_k))
    st_global("WS_w_ref_c", jnum(wb_ref.scale_c))
    st_global("WS_w_ref_sek", jnum(wb_ref.std_err_k))
    st_global("WS_w_ref_sec", jnum(wb_ref.std_err_c))
    st_global("WS_w_ref_ll", jnum(wb_ref.log_likelihood))
    st_global("WS_w_sp8", jnum(sp_vals[1]))
    st_global("WS_w_sp85", jnum(sp_vals[2]))
    st_global("WS_w_sp11", jnum(sp_vals[3]))
    st_global("WS_w_d2", jnum(f2.deficits[1, 2]))
    st_global("WS_w_e2", jnum(f2.net_kw[1] / f2.gross_kw[1]))
    st_global("WS_w_e4", jnum(f4.net_kw[1] / f4.gross_kw[1]))
    st_global("WS_w_gross", jnum(wind_gross_mwh))
    st_global("WS_w_net", jnum(wind_net_mwh))
    st_global("WS_w_eff", jnum(wind_eff))
    st_global("WS_w_loss", jnum(1.0 - wind_eff))
    st_global("WS_w_cf", jnum(wind_m.capacity_factor))
    st_global("WS_w_pcap", jnum(wind_m.capture_price_usd_mwh))
    st_global("WS_w_vf", jnum(wind_m.value_factor))
    st_global("WS_w_pcost", jnum(wind_m.profile_cost_usd_mwh))
    st_global("WS_w_corr", jnum(wind_m.gen_price_correlation))

    st_global("WS_r_horizon", jint(30))
    st_global("WS_r_reps", jint(1000))
    st_global("WS_r_block", jint(min((168, n))))
    st_global("WS_r_s_mean", jnum(risk.site_npv_q[1].mean))
    st_global("WS_r_s_std", jnum(risk.site_npv_q[1].std_dev))
    st_global("WS_r_s_p50", jnum(risk.site_npv_q[1].p50))
    st_global("WS_r_s_p90", jnum(risk.site_npv_q[1].p90))
    st_global("WS_r_s_p99", jnum(risk.site_npv_q[1].p99))
    st_global("WS_r_s_cvar90", jnum(risk.site_npv_q[1].cvar_p90))
    st_global("WS_r_s_cf50", jnum(risk.site_cf_q[1].p50))
    st_global("WS_r_s_cf90", jnum(risk.site_cf_q[1].p90))
    st_global("WS_r_w_mean", jnum(risk.site_npv_q[2].mean))
    st_global("WS_r_w_std", jnum(risk.site_npv_q[2].std_dev))
    st_global("WS_r_w_p50", jnum(risk.site_npv_q[2].p50))
    st_global("WS_r_w_p90", jnum(risk.site_npv_q[2].p90))
    st_global("WS_r_w_p99", jnum(risk.site_npv_q[2].p99))
    st_global("WS_r_w_cvar90", jnum(risk.site_npv_q[2].cvar_p90))
    st_global("WS_r_w_cf50", jnum(risk.site_cf_q[2].p50))
    st_global("WS_r_w_cf90", jnum(risk.site_cf_q[2].p90))
    st_global("WS_r_p_p50", jnum(risk.port_npv_q.p50))
    st_global("WS_r_p_p90", jnum(risk.port_npv_q.p90))
    st_global("WS_r_p_p99", jnum(risk.port_npv_q.p99))
    st_global("WS_r_div90", jnum(risk.div_benefit_p90))
}

void ws_run_scale_compute(real scalar n_sites, real scalar n_hours, real scalar reps)
{
    struct WSConstants scalar cst
    struct WSSolarOut scalar res_s
    struct WSSpline scalar sp
    struct WSWakeOut scalar farm_w
    struct WSBootOut scalar port_risk
    string colvector techs_s
    real colvector is_wind, idx_s, idx_w, lat_s, lon_s, elev_s, cap_s, tilt_s, az_s, site_rows
    real colvector doy_all, hr_all, ghi_all, temp_all, ws_all, wd_all, lmp_all
    real colvector s_rows, w_rows, press_w, rho_w, etas
    real colvector gross_per_site, net_per_site
    real matrix gen_mw, lmp_mat, coords_4, hub_w_mat, gross_mat, net_mat, wb_fit
    real rowvector caps_mw
    real scalar n_rows, n_s_s, n_w_s, k, start_r, end_r, spacing, shear_mult
    real scalar total_cap_mw, total_gen_mwh, total_rev_usd, fleet_cf, fleet_base, fleet_cap, fleet_vf
    real scalar total_clipped_mwh, mean_k, mean_c, mean_eta

    cst = ws_consts()
    n_rows = st_nobs()

    // Site-level metadata read strictly from the 500 site_start == 1 rows
    site_rows = selectindex(st_data(., "_site_start") :== 1)
    techs_s = strlower(st_sdata(site_rows, "technology"))
    lat_s   = st_data(site_rows, "latitude_deg")
    lon_s   = st_data(site_rows, "longitude_deg")
    elev_s  = st_data(site_rows, "elevation_m")
    cap_s   = st_data(site_rows, "capacity_mw")
    tilt_s  = st_data(site_rows, "tilt_deg")
    az_s    = st_data(site_rows, "azimuth_deg")

    is_wind = (strpos(techs_s, "wind") :> 0) :| (techs_s :== "wt") :| (techs_s :== "ws") :| (techs_s :== "wnd")
    idx_w = selectindex(is_wind)
    idx_s = selectindex(!is_wind)
    n_s_s = length(idx_s)
    n_w_s = length(idx_w)

    doy_all  = st_data(., "day_of_year")
    hr_all   = st_data(., "hour_utc")
    ghi_all  = st_data(., "ghi_w_m2")
    temp_all = st_data(., "temp_air_c")
    ws_all   = st_data(., "wind_speed_m_s")
    wd_all   = st_data(., "wind_dir_deg")
    lmp_all  = st_data(., "lmp_usd_mwh")

    gen_mw  = J(n_hours, n_sites, 0.0)
    caps_mw = J(1, n_sites, 0.0)
    total_clipped_mwh = 0.0
    mean_k = .
    mean_c = .
    mean_eta = .

    if (n_s_s > 0) {
        s_rows = J(n_s_s * n_hours, 1, 0)
        for (k = 1; k <= n_s_s; k++) {
            start_r = (idx_s[k] - 1) * n_hours + 1
            end_r   = start_r + n_hours - 1
            s_rows[((k - 1) * n_hours + 1)::(k * n_hours)] = start_r :: end_r
        }
        res_s = ws_solar_physics(
            doy_all[s_rows],
            hr_all[s_rows],
            vec(J(n_hours, 1, lat_s[idx_s]')),
            vec(J(n_hours, 1, lon_s[idx_s]')),
            vec(J(n_hours, 1, elev_s[idx_s]')),
            ghi_all[s_rows],
            temp_all[s_rows],
            ws_all[s_rows],
            vec(J(n_hours, 1, cap_s[idx_s]')),
            vec(J(n_hours, 1, tilt_s[idx_s]')),
            vec(J(n_hours, 1, az_s[idx_s]')),
            "erbs",
            0,
            cst
        )
        gen_mw[, idx_s] = rowshape(res_s.p_ac_kw :* 1e-3, n_s_s)'
        caps_mw[idx_s]  = cap_s[idx_s]'
        total_clipped_mwh = sum(res_s.clipped_kw) * 1e-3
        s_rows = J(0, 1, .)
        res_s.poa_global_w_m2 = J(0, 1, .)
        res_s.p_ac_kw = J(0, 1, .)
        res_s.clipped_kw = J(0, 1, .)
    }
    doy_all = J(0, 1, .)
    hr_all  = J(0, 1, .)
    ghi_all = J(0, 1, .)

    if (n_w_s > 0) {
        w_rows = J(n_w_s * n_hours, 1, 0)
        for (k = 1; k <= n_w_s; k++) {
            start_r = (idx_w[k] - 1) * n_hours + 1
            end_r   = start_r + n_hours - 1
            w_rows[((k - 1) * n_hours + 1)::(k * n_hours)] = start_r :: end_r
        }
        sp = ws_build_turbine_spline()
        spacing = 7.0 * cst.turbine_rotor_d
        coords_4 = (0.0, 0.0 \ spacing, 0.0 \ 0.0, spacing \ spacing, spacing)
        shear_mult = (cst.turbine_hub_h / cst.anemometer_h) ^ cst.shear_alpha

        hub_w_mat = rowshape(ws_all[w_rows] :* shear_mult, n_w_s)'
        wb_fit = ws_fit_weibull_matrix(hub_w_mat)
        mean_k = mean(wb_fit[, 1])
        mean_c = mean(wb_fit[, 2])

        press_w = ws_standard_pressure(vec(J(n_hours, 1, elev_s[idx_w]')), cst)
        rho_w = press_w :/ (cst.dry_air_rd :* (temp_all[w_rows] :+ 273.15))
        farm_w = ws_eval_farm_wake(coords_4, vec(hub_w_mat), wd_all[w_rows], rho_w, sp, 0, cst)

        net_mat   = rowshape(farm_w.net_kw, n_w_s)'
        gross_mat = rowshape(farm_w.gross_kw, n_w_s)'
        gen_mw[, idx_w] = net_mat :* 1e-3
        caps_mw[idx_w]  = J(1, n_w_s, 4.0 * cst.turbine_rated_kw * 1e-3)

        gross_per_site = colsum(gross_mat)'
        net_per_site   = colsum(net_mat)'
        etas = J(n_w_s, 1, 1.0)
        for (k = 1; k <= n_w_s; k++) {
            if (gross_per_site[k] > 0.0) {
                etas[k] = min((1.0, max((0.0, net_per_site[k] / gross_per_site[k]))))
            }
        }
        mean_eta = mean(etas)
        w_rows = J(0, 1, .)
        hub_w_mat = J(0, 0, .)
        press_w = J(0, 1, .)
        rho_w = J(0, 1, .)
        farm_w.gross_kw = J(0, 1, .)
        farm_w.net_kw = J(0, 1, .)
        net_mat = J(0, 0, .)
        gross_mat = J(0, 0, .)
    }
    temp_all = J(0, 1, .)
    ws_all   = J(0, 1, .)
    wd_all   = J(0, 1, .)

    lmp_mat = rowshape(lmp_all, n_sites)'
    total_cap_mw  = sum(caps_mw)
    total_gen_mwh = sum(gen_mw)
    total_rev_usd = sum(gen_mw :* lmp_mat)
    fleet_cf   = total_gen_mwh / (total_cap_mw * n_hours)
    fleet_base = mean(lmp_all)
    fleet_cap  = total_rev_usd / total_gen_mwh
    fleet_vf   = (abs(fleet_base) > 1e-15 ? fleet_cap / fleet_base : .)

    port_risk = ws_circular_block_bootstrap(gen_mw, lmp_mat, caps_mw, 30, min((n_hours, 8760)), min((168, n_hours)), reps, 0.06, 0.005, 0)

    st_global("WS_sc_num_sites", jint(n_sites))
    st_global("WS_sc_total_sh", jint(n_rows))
    st_global("WS_sc_solar_sites", jint(n_s_s))
    st_global("WS_sc_wind_sites", jint(n_w_s))
    st_global("WS_sc_tot_cap", jnum(total_cap_mw))
    st_global("WS_sc_tot_gen", jnum(total_gen_mwh))
    st_global("WS_sc_cf", jnum(fleet_cf))
    st_global("WS_sc_pbase", jnum(fleet_base))
    st_global("WS_sc_pcap", jnum(fleet_cap))
    st_global("WS_sc_vf", jnum(fleet_vf))
    st_global("WS_sc_mean_k", jnum(mean_k))
    st_global("WS_sc_mean_c", jnum(mean_c))
    st_global("WS_sc_mean_eta", jnum(mean_eta))
    st_global("WS_sc_tot_clip", jnum(total_clipped_mwh))
    st_global("WS_sc_npv_mean", jnum(port_risk.port_npv_q.mean))
    st_global("WS_sc_npv_std", jnum(port_risk.port_npv_q.std_dev))
    st_global("WS_sc_npv_p50", jnum(port_risk.port_npv_q.p50))
    st_global("WS_sc_npv_p90", jnum(port_risk.port_npv_q.p90))
    st_global("WS_sc_npv_p99", jnum(port_risk.port_npv_q.p99))
    st_global("WS_sc_cvar_p90", jnum(port_risk.port_npv_q.cvar_p90))
    st_global("WS_sc_ar_p50", jnum(port_risk.port_ar_q.p50))
    st_global("WS_sc_ar_p90", jnum(port_risk.port_ar_q.p90))
    st_global("WS_sc_sum_p90", jnum(port_risk.sum_standalone_p90))
    st_global("WS_sc_div_p90", jnum(port_risk.div_benefit_p90))
    st_global("WS_sc_ratio", jnum(port_risk.p90_to_p50_ratio))
}

end

// ---------------------------------------------------------------------------
// 1. Parity Run on benchmarks/data/parity.csv (Timer 1)
// ---------------------------------------------------------------------------
timer on 1
import delimited using "`parity_file'", clear asdouble
mata: ws_run_parity("benchmarks/data/parity.csv")
timer off 1
quietly timer list 1
local parity_ms = r(t1) * 1000.0

// Independent built-in Stata oracle check: `streg, distribution(weibull) time` on hub wind speed
preserve
gen double _v_hub = wind_speed_m_s * (110.0 / 10.0)^(1.0 / 7.0)
gen byte _fail = 1
quietly stset _v_hub, failure(_fail)
quietly streg, distribution(weibull) time
local streg_k = exp(_b[/ln_p])
local streg_c = exp(_b[_cons])
mata: st_global("WS_w_streg_k", jnum(`streg_k'))
mata: st_global("WS_w_streg_c", jnum(`streg_c'))
restore

// ---------------------------------------------------------------------------
// 2. Scale Runs on benchmarks/data/scale.csv (Timer 2, up to 3 warm iterations within 60s)
// ---------------------------------------------------------------------------
local scale_reps = 500
local max_runs = 3
local e2e_list ""
local comp_list ""
local n_runs = 0
local scale_note ""
local max_run_ms = 0.0
local scale_n = 0

forvalues r = 1/`max_runs' {
    if `r' > 1 {
        timer off 4
        quietly timer list 4
        local wall_ms = r(t4) * 1000.0
        timer on 4
        if (`max_run_ms' > 15000.0) | (`wall_ms' + `max_run_ms' > 48000.0) {
            local scale_note "Capped warm scale repetitions to `n_runs' of `max_runs' (full 4,380,000 rows processed) to stay cleanly within 60s Stata SE timeout"
            continue, break
        }
    }

    timer clear 2
    timer clear 3
    set seed 20260101
    timer on 2
    import delimited using "`scale_file'", clear asdouble

    timer on 3
    quietly count
    local n_rows = r(N)
    gen byte _site_start = (_n == 1) | (site_id != site_id[_n-1])
    quietly count if _site_start == 1
    local n_sites = r(N)
    local n_hours = `n_rows' / `n_sites'
    assert mod(`n_rows', `n_sites') == 0
    assert _site_start == (mod(_n - 1, `n_hours') == 0)

    mata: ws_run_scale_compute(`n_sites', `n_hours', `scale_reps')
    timer off 3
    timer off 2

    quietly timer list 2
    local run_e2e_ms = r(t2) * 1000.0
    quietly timer list 3
    local run_comp_ms = r(t3) * 1000.0

    if `run_e2e_ms' > `max_run_ms' {
        local max_run_ms = `run_e2e_ms'
    }
    local n_runs = `r'
    local scale_n = `n_rows'
    local e2e_list "`e2e_list' `run_e2e_ms'"
    local comp_list "`comp_list' `run_comp_ms'"
}

mata:
e2e_v  = strtoreal(tokens(st_local("e2e_list")))'
comp_v = strtoreal(tokens(st_local("comp_list")))'
st_global("WS_parity_ms", jnum(`parity_ms'))
st_global("WS_scale_ms_median", jnum(ws_median_vec(e2e_v)))
st_global("WS_scale_ms_min", jnum(min(e2e_v)))
st_global("WS_scale_comp_median", jnum(ws_median_vec(comp_v)))
st_global("WS_scale_comp_min", jnum(min(comp_v)))
e2e_s = ""
comp_s = ""
for (i = 1; i <= rows(e2e_v); i++) {
    if (i > 1) {
        e2e_s = e2e_s + ", "
        comp_s = comp_s + ", "
    }
    e2e_s = e2e_s + jnum(e2e_v[i])
    comp_s = comp_s + jnum(comp_v[i])
}
st_global("WS_scale_runs_json", "[" + e2e_s + "]")
st_global("WS_scale_comp_runs_json", "[" + comp_s + "]")
st_global("WS_stata_ver", jstr(strofreal(c("stata_version"))))
st_global("WS_scale_note_json", jstr(st_local("scale_note")))
end

// ---------------------------------------------------------------------------
// 3. Serialize Valid RFC 8259 JSON via Stata `file open` / `file write`
// ---------------------------------------------------------------------------
capture file close fh
file open fh using "`out_file'", write replace
file write fh `"{"' _n
file write fh `"  "engine": "StataNow 19.5 SE","' _n
file write fh `"  "stata_version": ${WS_stata_ver},"' _n
file write fh `"  "parity_metrics": {"' _n
file write fh `"    "input": ${WS_p_input},"' _n
file write fh `"    "site_id": ${WS_p_site_id},"' _n
file write fh `"    "n_sites": ${WS_p_n_sites},"' _n
file write fh `"    "n_rows": ${WS_p_n_rows},"' _n
file write fh `"    "n_hours": ${WS_p_n_hours},"' _n
file write fh `"    "solar": {"' _n
file write fh `"      "daylight_hours": ${WS_s_daylight_hours},"' _n
file write fh `"      "mean_zenith_deg": ${WS_s_mean_zenith_deg},"' _n
file write fh `"      "mean_azimuth_deg": ${WS_s_mean_azimuth_deg},"' _n
file write fh `"      "mean_air_mass_relative": ${WS_s_mean_am_rel},"' _n
file write fh `"      "mean_air_mass_absolute": ${WS_s_mean_am_abs},"' _n
file write fh `"      "total_ghi_kwh_m2": ${WS_s_total_ghi},"' _n
file write fh `"      "erbs_total_dni_kwh_m2": ${WS_s_erbs_dni},"' _n
file write fh `"      "erbs_total_dhi_kwh_m2": ${WS_s_erbs_dhi},"' _n
file write fh `"      "erbs_total_poa_kwh_m2": ${WS_s_erbs_poa},"' _n
file write fh `"      "disc_total_dni_kwh_m2": ${WS_s_disc_dni},"' _n
file write fh `"      "disc_total_dhi_kwh_m2": ${WS_s_disc_dhi},"' _n
file write fh `"      "disc_total_poa_kwh_m2": ${WS_s_disc_poa},"' _n
file write fh `"      "mean_cell_temp_c": ${WS_s_mean_tcell},"' _n
file write fh `"      "total_dc_mwh": ${WS_s_total_dc},"' _n
file write fh `"      "total_ac_mwh": ${WS_s_total_ac},"' _n
file write fh `"      "total_clipped_mwh": ${WS_s_total_clip},"' _n
file write fh `"      "capacity_factor": ${WS_s_cf},"' _n
file write fh `"      "baseload_price_usd_mwh": ${WS_s_pbase},"' _n
file write fh `"      "capture_price_usd_mwh": ${WS_s_pcap},"' _n
file write fh `"      "value_factor": ${WS_s_vf},"' _n
file write fh `"      "profile_cost_usd_mwh": ${WS_s_pcost},"' _n
file write fh `"      "gen_price_correlation": ${WS_s_corr},"' _n
file write fh `"      "negative_price_hours": ${WS_s_neghrs},"' _n
file write fh `"      "curtailed_revenue_delta_usd": ${WS_s_curt},"' _n
file write fh `"      "sample_hours": ["' _n

local sh_n = ${WS_sh_count}
forvalues i = 1/`sh_n' {
    local comma ","
    if `i' == `sh_n' {
        local comma ""
    }
    file write fh `"        {"' _n
    file write fh `"          "hour_idx": ${WS_sh_`i'_hour_idx},"' _n
    file write fh `"          "day_of_year": ${WS_sh_`i'_doy},"' _n
    file write fh `"          "hour_utc": ${WS_sh_`i'_hour_utc},"' _n
    file write fh `"          "zenith_deg": ${WS_sh_`i'_zenith},"' _n
    file write fh `"          "azimuth_deg": ${WS_sh_`i'_azimuth},"' _n
    file write fh `"          "air_mass_relative": ${WS_sh_`i'_am_rel},"' _n
    file write fh `"          "air_mass_absolute": ${WS_sh_`i'_am_abs},"' _n
    file write fh `"          "erbs_dni_w_m2": ${WS_sh_`i'_erbs_dni},"' _n
    file write fh `"          "erbs_dhi_w_m2": ${WS_sh_`i'_erbs_dhi},"' _n
    file write fh `"          "disc_dni_w_m2": ${WS_sh_`i'_disc_dni},"' _n
    file write fh `"          "disc_dhi_w_m2": ${WS_sh_`i'_disc_dhi},"' _n
    file write fh `"          "poa_global_w_m2": ${WS_sh_`i'_poa},"' _n
    file write fh `"          "aoi_deg": ${WS_sh_`i'_aoi},"' _n
    file write fh `"          "cell_temp_c": ${WS_sh_`i'_tcell},"' _n
    file write fh `"          "p_dc_kw": ${WS_sh_`i'_pdc},"' _n
    file write fh `"          "p_ac_kw": ${WS_sh_`i'_pac},"' _n
    file write fh `"          "clipped_kw": ${WS_sh_`i'_clip}"' _n
    file write fh `"        }`comma'"' _n
}

file write fh `"      ]"' _n
file write fh `"    },"' _n
file write fh `"    "wind": {"' _n
file write fh `"      "n_valid": ${WS_w_n_valid},"' _n
file write fh `"      "n_censored_calm": ${WS_w_n_calm},"' _n
file write fh `"      "weibull_hub_k": ${WS_w_hub_k},"' _n
file write fh `"      "weibull_hub_c": ${WS_w_hub_c},"' _n
file write fh `"      "weibull_hub_bias_corrected_k": ${WS_w_hub_bk},"' _n
file write fh `"      "weibull_hub_se_k": ${WS_w_hub_sek},"' _n
file write fh `"      "weibull_hub_se_c": ${WS_w_hub_sec},"' _n
file write fh `"      "weibull_hub_cov_kc": ${WS_w_hub_cov},"' _n
file write fh `"      "weibull_hub_log_likelihood": ${WS_w_hub_ll},"' _n
file write fh `"      "weibull_hub_aic": ${WS_w_hub_aic},"' _n
file write fh `"      "weibull_hub_bic": ${WS_w_hub_bic},"' _n
file write fh `"      "weibull_hub_mean_speed": ${WS_w_hub_mean},"' _n
file write fh `"      "weibull_hub_variance": ${WS_w_hub_var},"' _n
file write fh `"      "weibull_hub_mean_power_density_w_m2": ${WS_w_hub_mpd},"' _n
file write fh `"      "stata_streg_weibull_k_check": ${WS_w_streg_k},"' _n
file write fh `"      "stata_streg_weibull_c_check": ${WS_w_streg_c},"' _n
file write fh `"      "weibull_ref_k": ${WS_w_ref_k},"' _n
file write fh `"      "weibull_ref_c": ${WS_w_ref_c},"' _n
file write fh `"      "weibull_ref_se_k": ${WS_w_ref_sek},"' _n
file write fh `"      "weibull_ref_se_c": ${WS_w_ref_sec},"' _n
file write fh `"      "weibull_ref_log_likelihood": ${WS_w_ref_ll},"' _n
file write fh `"      "spline_eval_8ms_kw": ${WS_w_sp8},"' _n
file write fh `"      "spline_eval_8_5ms_kw": ${WS_w_sp85},"' _n
file write fh `"      "spline_eval_11ms_kw": ${WS_w_sp11},"' _n
file write fh `"      "canonical_2turbine_deficit": ${WS_w_d2},"' _n
file write fh `"      "canonical_2turbine_array_efficiency": ${WS_w_e2},"' _n
file write fh `"      "canonical_4turbine_array_efficiency": ${WS_w_e4},"' _n
file write fh `"      "gross_generation_mwh": ${WS_w_gross},"' _n
file write fh `"      "net_generation_mwh": ${WS_w_net},"' _n
file write fh `"      "mean_array_efficiency": ${WS_w_eff},"' _n
file write fh `"      "mean_wake_loss_frac": ${WS_w_loss},"' _n
file write fh `"      "capacity_factor": ${WS_w_cf},"' _n
file write fh `"      "capture_price_usd_mwh": ${WS_w_pcap},"' _n
file write fh `"      "value_factor": ${WS_w_vf},"' _n
file write fh `"      "profile_cost_usd_mwh": ${WS_w_pcost},"' _n
file write fh `"      "gen_price_correlation": ${WS_w_corr}"' _n
file write fh `"    },"' _n
file write fh `"    "risk": {"' _n
file write fh `"      "horizon_years": ${WS_r_horizon},"' _n
file write fh `"      "n_replications": ${WS_r_reps},"' _n
file write fh `"      "block_len_hours": ${WS_r_block},"' _n
file write fh `"      "rng": "Stata-mt64","' _n
file write fh `"      "solar_npv_mean_usd": ${WS_r_s_mean},"' _n
file write fh `"      "solar_npv_std_usd": ${WS_r_s_std},"' _n
file write fh `"      "solar_npv_p50_usd": ${WS_r_s_p50},"' _n
file write fh `"      "solar_npv_p90_usd": ${WS_r_s_p90},"' _n
file write fh `"      "solar_npv_p99_usd": ${WS_r_s_p99},"' _n
file write fh `"      "solar_cvar_p90_usd": ${WS_r_s_cvar90},"' _n
file write fh `"      "solar_cf_p50": ${WS_r_s_cf50},"' _n
file write fh `"      "solar_cf_p90": ${WS_r_s_cf90},"' _n
file write fh `"      "wind_npv_mean_usd": ${WS_r_w_mean},"' _n
file write fh `"      "wind_npv_std_usd": ${WS_r_w_std},"' _n
file write fh `"      "wind_npv_p50_usd": ${WS_r_w_p50},"' _n
file write fh `"      "wind_npv_p90_usd": ${WS_r_w_p90},"' _n
file write fh `"      "wind_npv_p99_usd": ${WS_r_w_p99},"' _n
file write fh `"      "wind_cvar_p90_usd": ${WS_r_w_cvar90},"' _n
file write fh `"      "wind_cf_p50": ${WS_r_w_cf50},"' _n
file write fh `"      "wind_cf_p90": ${WS_r_w_cf90},"' _n
file write fh `"      "portfolio_npv_p50_usd": ${WS_r_p_p50},"' _n
file write fh `"      "portfolio_npv_p90_usd": ${WS_r_p_p90},"' _n
file write fh `"      "portfolio_npv_p99_usd": ${WS_r_p_p99},"' _n
file write fh `"      "diversification_benefit_p90_usd": ${WS_r_div90}"' _n
file write fh `"    },"' _n
file write fh `"    "elapsed_ms": ${WS_parity_ms}"' _n
file write fh `"  },"' _n
file write fh `"  "parity_ms": ${WS_parity_ms},"' _n
file write fh `"  "scale_ms_median": ${WS_scale_ms_median},"' _n
file write fh `"  "scale_runs_ms": ${WS_scale_runs_json},"' _n
file write fh `"  "scale_compute_ms_median": ${WS_scale_comp_median},"' _n
file write fh `"  "scale_compute_runs_ms": ${WS_scale_comp_runs_json},"' _n
file write fh `"  "scale_n": `scale_n',"' _n
if `"`scale_note'"' != "" {
    file write fh `"  "scale_note": ${WS_scale_note_json},"' _n
}
file write fh `"  "scale_metrics": {"' _n
file write fh `"    "num_sites": ${WS_sc_num_sites},"' _n
file write fh `"    "total_site_hours": ${WS_sc_total_sh},"' _n
file write fh `"    "solar_sites": ${WS_sc_solar_sites},"' _n
file write fh `"    "wind_sites": ${WS_sc_wind_sites},"' _n
file write fh `"    "total_capacity_mw": ${WS_sc_tot_cap},"' _n
file write fh `"    "total_generation_mwh": ${WS_sc_tot_gen},"' _n
file write fh `"    "fleet_capacity_factor": ${WS_sc_cf},"' _n
file write fh `"    "fleet_baseload_price_usd_mwh": ${WS_sc_pbase},"' _n
file write fh `"    "fleet_capture_price_usd_mwh": ${WS_sc_pcap},"' _n
file write fh `"    "fleet_value_factor": ${WS_sc_vf},"' _n
file write fh `"    "mean_weibull_k": ${WS_sc_mean_k},"' _n
file write fh `"    "mean_weibull_c": ${WS_sc_mean_c},"' _n
file write fh `"    "mean_wake_array_efficiency": ${WS_sc_mean_eta},"' _n
file write fh `"    "total_clipped_mwh": ${WS_sc_tot_clip},"' _n
file write fh `"    "portfolio_npv_mean_usd": ${WS_sc_npv_mean},"' _n
file write fh `"    "portfolio_npv_std_usd": ${WS_sc_npv_std},"' _n
file write fh `"    "portfolio_npv_p50_usd": ${WS_sc_npv_p50},"' _n
file write fh `"    "portfolio_npv_p90_usd": ${WS_sc_npv_p90},"' _n
file write fh `"    "portfolio_npv_p99_usd": ${WS_sc_npv_p99},"' _n
file write fh `"    "portfolio_cvar_p90_usd": ${WS_sc_cvar_p90},"' _n
file write fh `"    "portfolio_annual_revenue_p50_usd": ${WS_sc_ar_p50},"' _n
file write fh `"    "portfolio_annual_revenue_p90_usd": ${WS_sc_ar_p90},"' _n
file write fh `"    "sum_standalone_p90_npv_usd": ${WS_sc_sum_p90},"' _n
file write fh `"    "diversification_benefit_p90_usd": ${WS_sc_div_p90},"' _n
file write fh `"    "portfolio_p90_to_p50_ratio": ${WS_sc_ratio},"' _n
file write fh `"    "input": "benchmarks/data/scale.csv","' _n
file write fh `"    "runs": `n_runs',"' _n
file write fh `"    "n_replications": `scale_reps',"' _n
file write fh `"    "horizon_years": 30,"' _n
file write fh `"    "median_e2e_ms": ${WS_scale_ms_median},"' _n
file write fh `"    "min_e2e_ms": ${WS_scale_ms_min},"' _n
file write fh `"    "median_compute_ms": ${WS_scale_comp_median},"' _n
file write fh `"    "min_compute_ms": ${WS_scale_comp_min},"' _n
file write fh `"    "warm_e2e_runs_ms": ${WS_scale_runs_json},"' _n
file write fh `"    "warm_compute_runs_ms": ${WS_scale_comp_runs_json}"' _n
file write fh `"  }"' _n
file write fh `"}"' _n
file close fh

display "STATA_DONE parity_ms=${WS_parity_ms} scale_ms_median=${WS_scale_ms_median} scale_n=`scale_n' runs=`n_runs'"
macro drop WS_*
exit, clear
