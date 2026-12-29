*! version 0.1.0  29dec2026
*! Zero-dependency Stata wrapper for windsolar-rs (pure Rust renewable physics & merchant economics)
*!
*! Usage:
*!   windsolar [varlist] [if] [in] [, subcmd(estimate|weibull|solar|wake|demo)
*!       input(filename) binary(path) reps(#) horizon(#) blockhours(#) seed(#)
*!       model(erbs|disc) tech(auto|solar|wind|mixed) threads(#)
*!       calmthreshold(#) col(varname) lat(#) lon(#) elev(#) doy(#) hour(#)
*!       ghi(#) temp(#) wind(#) tilt(#) turbines(#) spacing(#) speed(#)
*!       dir(#) kw(#) quietly]
*!
*! Marshals in-memory Stata data via temporary CSV + `shell`, invokes the
*! compiled `windsolar` binary (crate `windsolar-cli`), parses RFC 8259 JSON
*! in built-in Mata (zero SSC packages required), and stores all numeric
*! results in both `e()` and `r()` scalars (plus `e(b)`/`e(V)` for Weibull
*! MLE and `e(sites)` matrix for multi-site panels with <= 16 sites).

program define windsolar, eclass
    version 15.0

    syntax [varlist(default=none)] [if] [in] [, ///
        SUBcmd(string) ///
        BINary(string) ///
        INPut(string) ///
        REPs(integer 500) ///
        HORizon(integer 30) ///
        BLOckhours(integer 168) ///
        SEEd(integer 20260101) ///
        MODel(string) ///
        TECh(string) ///
        THReads(integer 0) ///
        CALmthreshold(real -1) ///
        COL(string) ///
        LAT(real 33.4484) ///
        LON(real -112.0740) ///
        ELEv(real 331.0) ///
        DOY(integer 172) ///
        HOUr(real 19.5) ///
        GHI(real 920.0) ///
        TEMp(real 34.0) ///
        WINd(real 3.5) ///
        TILt(real 25.0) ///
        TURbines(integer 16) ///
        SPAcing(real 7.0) ///
        SPEed(real 8.5) ///
        DIR(real 270.0) ///
        KW(real 0.075) ///
        QUIetly ]

    // Normalize subcommand & defaults
    if `"`subcmd'"' == "" {
        local subcmd "estimate"
    }
    local subcmd = lower(trim(`"`subcmd'"'))
    if !inlist(`"`subcmd'"', "estimate", "weibull", "weibull-mle", "solar", "solar-sim", "wake", "wake-eval", "demo") {
        display as error `"windsolar: invalid subcmd(`subcmd'); expected estimate, weibull, solar, wake, or demo"'
        exit 198
    }
    if `"`subcmd'"' == "weibull-mle" local subcmd "weibull"
    if `"`subcmd'"' == "solar-sim"   local subcmd "solar"
    if `"`subcmd'"' == "wake-eval"   local subcmd "wake"

    if `"`model'"' == "" local model "erbs"
    if `"`tech'"'  == "" local tech  "auto"

    // Resolve compiled Rust `windsolar` binary
    _windsolar_find_bin, binary(`"`binary'"')
    local bin `"`r(binary)'"'

    // Prepare temporary files for CSV marshaling, JSON stdout, and stderr log
    tempfile tmpcsv outjson errlog
    local has_touse = 0
    local n_obs = 0

    // Build CLI argument list and marshal data when needed
    local cli_args ""

    if `"`subcmd'"' == "estimate" {
        if `"`input'"' != "" {
            confirm file `"`input'"'
            local csv_arg `"`input'"'
        }
        else {
            marksample touse, novarlist
            quietly count if `touse'
            local n_obs = r(N)
            if `n_obs' == 0 {
                error 2000
            }
            local has_touse = 1
            preserve
            quietly keep if `touse'
            drop `touse'
            if `"`varlist'"' != "" {
                keep `varlist'
            }
            quietly export delimited using `"`tmpcsv'"', replace
            restore
            local csv_arg `"`tmpcsv'"'
        }

        local cli_args `"estimate --input "`csv_arg'" --reps `reps' --horizon `horizon' --block-hours `blockhours' --seed `seed' --model `model' --tech `tech'"'
        if `threads' > 0 {
            local cli_args `"`cli_args' --threads `threads'"'
        }
        if `calmthreshold' >= 0 {
            local cli_args `"`cli_args' --calm-threshold `calmthreshold'"'
        }
    }
    else if `"`subcmd'"' == "weibull" {
        if `"`input'"' != "" {
            confirm file `"`input'"'
            local csv_arg `"`input'"'
            if `"`col'"' == "" local col "wind_speed_m_s"
        }
        else {
            if `"`varlist'"' == "" {
                capture confirm numeric variable wind_speed_m_s
                if _rc != 0 {
                    display as error "windsolar subcmd(weibull): specify a numeric wind-speed variable or input(csv)"
                    exit 100
                }
                local speedvar "wind_speed_m_s"
            }
            else {
                local nvars : word count `varlist'
                if `nvars' != 1 {
                    display as error "windsolar subcmd(weibull): specify exactly one numeric wind-speed variable"
                    exit 103
                }
                local speedvar : word 1 of `varlist'
                confirm numeric variable `speedvar'
            }
            marksample touse, novarlist
            quietly replace `touse' = 0 if missing(`speedvar')
            quietly count if `touse'
            local n_obs = r(N)
            if `n_obs' < 2 {
                error 2001
            }
            local has_touse = 1
            preserve
            quietly keep if `touse'
            keep `speedvar'
            quietly export delimited `speedvar' using `"`tmpcsv'"', replace
            restore
            local csv_arg `"`tmpcsv'"'
            local col `"`speedvar'"'
        }

        local cli_args `"weibull-mle --input "`csv_arg'" --col "`col'""'
        if `calmthreshold' >= 0 {
            local cli_args `"`cli_args' --calm-threshold `calmthreshold'"'
        }
    }
    else if `"`subcmd'"' == "solar" {
        local cli_args `"solar-sim --lat `lat' --lon `lon' --elev `elev' --doy `doy' --hour `hour' --ghi `ghi' --temp `temp' --wind `wind' --tilt `tilt' --model `model'"'
    }
    else if `"`subcmd'"' == "wake" {
        local cli_args `"wake-eval --turbines `turbines' --spacing-d `spacing' --speed `speed' --dir `dir' --kw `kw'"'
    }
    else if `"`subcmd'"' == "demo" {
        local cli_args `"demo --json"'
        if `threads' > 0 {
            local cli_args `"`cli_args' --threads `threads'"'
        }
    }

    // Invoke Rust binary via shell, capturing JSON stdout and stderr separately
    if "`c(os)'" == "Windows" {
        quietly shell ""`bin'" `cli_args' > "`outjson'" 2> "`errlog'""
    }
    else {
        quietly shell "`bin'" `cli_args' > "`outjson'" 2> "`errlog'"
    }

    // Verify JSON output exists and is non-empty; surface Rust diagnostics if failed
    local _ws_parse_ok = 0
    local _ws_n_num = 0
    local _ws_n_str = 0
    local _ws_has_sites = 0
    capture matrix drop _ws_sites_mat

    mata: _windsolar_parse_json(`"`outjson'"', `"`errlog'"')

    if "`_ws_parse_ok'" != "1" {
        if `"`_ws_err_msg'"' != "" {
            display as error `"windsolar error: `_ws_err_msg'"'
        }
        else {
            display as error `"windsolar: Rust binary failed to produce valid JSON (binary: `bin')"'
        }
        exit 198
    }

    // Post estimation results to e()
    if `"`subcmd'"' == "weibull" {
        // Post b and diagonal Fisher variance matrix V for native `ereturn display`
        local _k_idx = 0
        local _c_idx = 0
        local _sek_idx = 0
        local _sec_idx = 0
        local _nval_idx = 0
        forvalues j = 1/`_ws_n_num' {
            if "`_ws_nk_`j''" == "shape_k"    local _k_idx = `j'
            if "`_ws_nk_`j''" == "scale_c"    local _c_idx = `j'
            if "`_ws_nk_`j''" == "se_k"       local _sek_idx = `j'
            if "`_ws_nk_`j''" == "se_c"       local _sec_idx = `j'
            if "`_ws_nk_`j''" == "n_valid"    local _nval_idx = `j'
        }
        if `_k_idx' > 0 & `_c_idx' > 0 & `_sek_idx' > 0 & `_sec_idx' > 0 {
            tempname b V
            matrix `b' = (scalar(_ws_nv_`_k_idx'), scalar(_ws_nv_`_c_idx'))
            matrix colnames `b' = shape_k scale_c
            matrix `V' = (scalar(_ws_nv_`_sek_idx')^2, 0 \ 0, scalar(_ws_nv_`_sec_idx')^2)
            matrix rownames `V' = shape_k scale_c
            matrix colnames `V' = shape_k scale_c
            local _npost = `n_obs'
            if `_nval_idx' > 0 {
                local _npost = round(scalar(_ws_nv_`_nval_idx'))
            }
            if `has_touse' {
                ereturn post `b' `V', esample(`touse') obs(`_npost')
            }
            else {
                ereturn post `b' `V', obs(`_npost')
            }
        }
        else {
            ereturn clear
        }
    }
    else {
        if `has_touse' {
            ereturn post, esample(`touse') obs(`n_obs')
        }
        else {
            ereturn clear
        }
    }

    // Store all parsed numeric scalars in e()
    if `_ws_n_num' > 0 {
        forvalues j = 1/`_ws_n_num' {
            ereturn scalar `_ws_nk_`j'' = scalar(_ws_nv_`j')
        }
    }
    if `n_obs' > 0 & missing(e(N)) {
        ereturn scalar N = `n_obs'
    }
    else if missing(e(N)) & !missing(e(total_site_hours)) {
        ereturn scalar N = e(total_site_hours)
    }
    else if missing(e(N)) & !missing(e(num_plants)) {
        ereturn scalar N = e(num_plants)
    }

    // Store parsed string macros and command metadata in e()
    if `_ws_n_str' > 0 {
        forvalues j = 1/`_ws_n_str' {
            ereturn local `_ws_sk_`j'' `"`_ws_sv_`j''"'
        }
    }
    if "`_ws_has_sites'" == "1" {
        ereturn matrix sites = _ws_sites_mat
    }
    ereturn local cmd "windsolar"
    ereturn local subcmd `"`subcmd'"'
    ereturn local binary `"`bin'"'

    // Display concise summary unless `quietly` was requested
    if "`quietly'" == "" {
        display as text ""
        display as result "windsolar-rs" as text " (pure Rust engine | subcmd: " as result "`subcmd'" as text ")"
        if `"`subcmd'"' == "weibull" {
            capture ereturn display
            if !missing(e(ll)) {
                display as text "Log-likelihood = " as result %12.4f e(ll) ///
                    as text "   AIC = " as result %12.4f e(aic) ///
                    as text "   BIC = " as result %12.4f e(bic)
            }
        }
        else if inlist(`"`subcmd'"', "estimate", "demo") {
            if `"`e(mode)'"' == "eia923_renewables" {
                display as text "EIA-923 Plants = " as result %9.0fc e(num_plants) ///
                    as text "  (Solar: " as result e(solar_plants) ///
                    as text ", Wind: " as result e(wind_plants) as text ")"
                display as text "Total Gen (MWh)= " as result %14.2fc e(total_generation_mwh) ///
                    as text "  Runtime (ms) = " as result %8.2f e(elapsed_ms)
            }
            else {
                display as text "Sites          = " as result %9.0fc e(num_sites) ///
                    as text "  Site-hours     = " as result %12.0fc e(total_site_hours)
                display as text "Fleet CF       = " as result %9.4f e(fleet_cf) ///
                    as text "  Capture $/MWh  = " as result %12.4f e(capture_price)
                if !missing(e(value_factor)) {
                    display as text "Value Factor   = " as result %9.4f e(value_factor) ///
                        as text "  Baseload $/MWh = " as result %12.4f e(baseload_price)
                }
                display as text "NPV P50 ($M)   = " as result %9.2f (e(npv_p50) / 1e6) ///
                    as text "  NPV P90 ($M)   = " as result %12.2f (e(npv_p90) / 1e6)
                display as text "NPV P99 ($M)   = " as result %9.2f (e(npv_p99) / 1e6) ///
                    as text "  Runtime (ms)   = " as result %12.2f e(elapsed_ms)
            }
        }
        else if `"`subcmd'"' == "solar" {
            display as text "Zenith (deg)   = " as result %9.4f e(zenith_deg) ///
                as text "  POA (W/m2)     = " as result %10.2f e(poa_global_w_m2)
            display as text "P_dc (kW)      = " as result %9.2f e(p_dc_kw) ///
                as text "  P_ac (kW)      = " as result %10.2f e(p_ac_kw)
        }
        else if `"`subcmd'"' == "wake" {
            display as text "Turbines       = " as result %9.0f e(n_turbines) ///
                as text "  Array Eff      = " as result %10.6f e(array_efficiency)
            display as text "Gross (kW)     = " as result %9.2f e(gross_power_kw) ///
                as text "  Net (kW)       = " as result %10.2f e(net_power_kw)
        }
    }

    // Mirror numeric scalars into r() via rclass helper, then drop scratch scalars
    local _keylist ""
    if `_ws_n_num' > 0 {
        forvalues j = 1/`_ws_n_num' {
            local _keylist `"`_keylist' `_ws_nk_`j''"'
        }
    }
    _windsolar_mirror_r, keys(`"`_keylist'"') n(`_ws_n_num') subcmd(`"`subcmd'"')

    if `_ws_n_num' > 0 {
        forvalues j = 1/`_ws_n_num' {
            capture scalar drop _ws_nv_`j'
        }
    }
    capture matrix drop _ws_sites_mat
end

// ---------------------------------------------------------------------------
// Helper: mirror parsed scalars into r() alongside e()
// ---------------------------------------------------------------------------
program define _windsolar_mirror_r, rclass
    version 15.0
    syntax , Keys(string) N(integer) SUBcmd(string)

    if `n' > 0 {
        forvalues j = 1/`n' {
            local k : word `j' of `keys'
            return scalar `k' = scalar(_ws_nv_`j')
        }
    }
    return local subcmd `"`subcmd'"'
end

// ---------------------------------------------------------------------------
// Helper: locate compiled `windsolar` binary
// ---------------------------------------------------------------------------
program define _windsolar_find_bin, rclass
    version 15.0
    syntax [, BINary(string)]

    local ext ""
    if "`c(os)'" == "Windows" {
        local ext ".exe"
    }

    if `"`binary'"' != "" {
        confirm file `"`binary'"'
        return local binary `"`binary'"'
        exit
    }

    local envbin : environment WINDSOLAR_BIN
    if `"`envbin'"' != "" {
        confirm file `"`envbin'"'
        return local binary `"`envbin'"'
        exit
    }

    local cargotgt : environment CARGO_TARGET_DIR
    if `"`cargotgt'"' != "" {
        foreach prof in release debug {
            foreach nm in windsolar windsolar-cli {
                local cand `"`cargotgt'/`prof'/`nm'`ext'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    return local binary `"`cand'"'
                    exit
                }
            }
        }
    }

    // Search relative to CWD and relative to the directory containing windsolar.ado
    local roots `""." ".." "../..""'
    capture quietly findfile windsolar.ado
    if _rc == 0 {
        local adopath_file `"`r(fn)'"'
        mata: _windsolar_ado_root(`"`adopath_file'"')
        if `"`_ws_ado_root'"' != "" {
            local roots `"`roots' "`_ws_ado_root'""'
        }
    }

    foreach root of local roots {
        foreach prof in release debug {
            foreach nm in windsolar windsolar-cli {
                local cand `"`root'/target/`prof'/`nm'`ext'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    return local binary `"`cand'"'
                    exit
                }
            }
        }
    }

    // Fall back to executable name on PATH
    return local binary `"windsolar`ext'"'
end

// ---------------------------------------------------------------------------
// Built-in Mata RFC 8259 JSON parser (zero SSC dependencies)
// ---------------------------------------------------------------------------
version 15.0
mata:
mata set matastrict on

void _windsolar_ado_root(string scalar adopath_file)
{
    string scalar norm, d1, d2, d3
    real scalar p

    norm = subinstr(adopath_file, char(92), "/", .)
    p = strrpos(norm, "/")
    if (p <= 1) {
        st_local("_ws_ado_root", "")
        return
    }
    d1 = substr(norm, 1, p - 1)
    p = strrpos(d1, "/")
    if (p <= 1) {
        st_local("_ws_ado_root", "")
        return
    }
    d2 = substr(d1, 1, p - 1)
    p = strrpos(d2, "/")
    if (p <= 1) {
        st_local("_ws_ado_root", "")
        return
    }
    d3 = substr(d2, 1, p - 1)
    st_local("_ws_ado_root", d3)
}

string scalar _ws_map_key(string scalar k)
{
    // Map verbose JSON keys to concise, <= 32-char idiomatic Stata scalar names
    if (k == "fleet_capacity_factor")            return("fleet_cf")
    if (k == "fleet_baseload_price_usd_mwh")     return("baseload_price")
    if (k == "fleet_capture_price_usd_mwh")      return("capture_price")
    if (k == "fleet_value_factor")               return("value_factor")
    if (k == "mean_weibull_k")                   return("weibull_k")
    if (k == "mean_weibull_c")                   return("weibull_c")
    if (k == "mean_wake_array_efficiency")       return("wake_eff")
    if (k == "portfolio_npv_mean_usd")           return("npv_mean")
    if (k == "portfolio_npv_std_usd")            return("npv_std")
    if (k == "portfolio_npv_p50_usd")            return("npv_p50")
    if (k == "portfolio_npv_p90_usd")            return("npv_p90")
    if (k == "portfolio_npv_p99_usd")            return("npv_p99")
    if (k == "portfolio_cvar_p90_usd")           return("cvar_p90")
    if (k == "portfolio_annual_revenue_p50_usd") return("ann_rev_p50")
    if (k == "portfolio_annual_revenue_p90_usd") return("ann_rev_p90")
    if (k == "sum_standalone_p90_npv_usd")       return("standalone_p90_npv")
    if (k == "diversification_benefit_p90_usd")  return("div_benefit_p90")
    if (k == "portfolio_p90_to_p50_ratio")       return("p90_p50_ratio")
    if (k == "std_err_k")                        return("se_k")
    if (k == "std_err_c")                        return("se_c")
    if (k == "log_likelihood")                   return("ll")
    if (k == "air_mass_absolute")                return("air_mass_abs")
    if (k == "annual_gen_weibull_k")             return("weibull_k")
    if (k == "annual_gen_weibull_c")             return("weibull_c")
    if (k == "annual_gen_weibull_se_k")          return("weibull_se_k")
    if (k == "annual_gen_weibull_se_c")          return("weibull_se_c")
    if (strlen(k) > 30)                          return(substr(k, 1, 30))
    return(k)
}

string scalar _ws_sanitize_rowname(string scalar raw)
{
    string scalar out, ch
    real scalar i, n, code

    out = ""
    n = strlen(raw)
    for (i = 1; i <= n; i++) {
        ch = substr(raw, i, 1)
        code = ascii(ch)
        if ((code >= 48 & code <= 57) | (code >= 65 & code <= 90) | (code >= 97 & code <= 122) | ch == "_") {
            out = out + ch
        }
        else {
            out = out + "_"
        }
    }
    if (strlen(out) == 0) out = "site"
    code = ascii(substr(out, 1, 1))
    if (code >= 48 & code <= 57) out = "S_" + out
    if (strlen(out) > 32) out = substr(out, 1, 32)
    return(out)
}

real scalar _ws_skip_ws(string scalar s, real scalar start_pos, real scalar n)
{
    string scalar ch
    real scalar i
    i = start_pos
    while (i <= n) {
        ch = substr(s, i, 1)
        if (ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) {
            i++
        }
        else {
            break
        }
    }
    return(i)
}

string scalar _ws_read_string(string scalar s, real scalar i, real scalar n)
{
    string scalar out, ch, esc
    out = ""
    i++ // consume opening quote
    while (i <= n) {
        ch = substr(s, i, 1)
        if (ch == char(34)) {
            i++
            return(out)
        }
        if (ch == char(92)) {
            i++
            if (i > n) break
            esc = substr(s, i, 1)
            if (esc == "n")      out = out + char(10)
            else if (esc == "r") out = out + char(13)
            else if (esc == "t") out = out + char(9)
            else                 out = out + esc
            i++
        }
        else {
            out = out + ch
            i++
        }
    }
    return(out)
}

void _ws_skip_nested(string scalar s, real scalar i, real scalar n)
{
    string scalar open_ch, close_ch, ch
    real scalar depth, in_str

    open_ch = substr(s, i, 1)
    close_ch = (open_ch == "{" ? "}" : "]")
    depth = 1
    in_str = 0
    i++
    while (i <= n & depth > 0) {
        ch = substr(s, i, 1)
        if (in_str) {
            if (ch == char(92)) {
                i = i + 2
                continue
            }
            if (ch == char(34)) in_str = 0
        }
        else {
            if (ch == char(34))       in_str = 1
            else if (ch == open_ch)   depth++
            else if (ch == close_ch)  depth--
        }
        i++
    }
}

void _ws_parse_sites_array(string scalar s, real scalar i, real scalar n)
{
    real matrix M
    real rowvector row
    string colvector rnames, cnames
    string scalar ch, k, sval, tok, sid
    real scalar val

    M = J(0, 8, .)
    rnames = J(0, 1, "")
    i++ // consume '['
    i = _ws_skip_ws(s, i, n)
    if (i <= n & substr(s, i, 1) == "]") {
        i++
        return
    }

    while (i <= n) {
        i = _ws_skip_ws(s, i, n)
        if (i > n | substr(s, i, 1) != "{") break
        i++ // consume '{'
        row = J(1, 8, .)
        sid = "site"

        while (i <= n) {
            i = _ws_skip_ws(s, i, n)
            if (i > n) break
            if (substr(s, i, 1) == "}") {
                i++
                break
            }
            if (substr(s, i, 1) == ",") {
                i++
                continue
            }
            k = _ws_read_string(s, i, n)
            i = _ws_skip_ws(s, i, n)
            if (i <= n & substr(s, i, 1) == ":") i++
            i = _ws_skip_ws(s, i, n)
            if (i > n) break
            ch = substr(s, i, 1)
            if (ch == char(34)) {
                sval = _ws_read_string(s, i, n)
                if (k == "site_id") sid = sval
            }
            else if (ch == "{" | ch == "[") {
                _ws_skip_nested(s, i, n)
            }
            else {
                tok = ""
                while (i <= n) {
                    ch = substr(s, i, 1)
                    if (ch == "," | ch == "}" | ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) break
                    tok = tok + ch
                    i++
                }
                if (tok != "null") {
                    val = strtoreal(tok)
                    if (k == "capacity_mw")           row[1] = val
                    if (k == "capacity_factor")       row[2] = val
                    if (k == "capture_price_usd_mwh") row[3] = val
                    if (k == "value_factor")          row[4] = val
                    if (k == "mean_array_efficiency") row[5] = val
                    if (k == "npv_p50_usd")           row[6] = val
                    if (k == "npv_p90_usd")           row[7] = val
                    if (k == "npv_p99_usd")           row[8] = val
                }
            }
        }

        M = M \ row
        rnames = rnames \ _ws_sanitize_rowname(sid)

        i = _ws_skip_ws(s, i, n)
        if (i <= n & substr(s, i, 1) == ",") {
            i++
        }
        else if (i <= n & substr(s, i, 1) == "]") {
            i++
            break
        }
    }

    if (rows(M) > 0) {
        cnames = ("capacity_mw" \ "capacity_factor" \ "capture_price" \ "value_factor" \
                  "array_eff" \ "npv_p50" \ "npv_p90" \ "npv_p99")
        st_matrix("_ws_sites_mat", M)
        st_matrixrowstripe("_ws_sites_mat", (J(rows(M), 1, ""), rnames))
        st_matrixcolstripe("_ws_sites_mat", (J(8, 1, ""), cnames))
        st_local("_ws_has_sites", "1")
    }
}

void _windsolar_parse_json(string scalar outjson, string scalar errlog)
{
    string colvector lines, elines, nkeys, skeys, svals
    real colvector nvals
    string scalar s, ch, k, sval, tok, errtxt
    real scalar i, n, val, j

    errtxt = ""
    if (fileexists(errlog)) {
        elines = cat(errlog)
        if (rows(elines) > 0) {
            errtxt = strtrim(invtokens(elines', " "))
        }
    }
    st_local("_ws_err_msg", errtxt)

    if (!fileexists(outjson)) {
        st_local("_ws_parse_ok", "0")
        return
    }
    lines = cat(outjson)
    if (rows(lines) == 0) {
        st_local("_ws_parse_ok", "0")
        return
    }
    s = strtrim(invtokens(lines', " "))
    n = strlen(s)
    i = _ws_skip_ws(s, 1, n)
    if (i > n | substr(s, i, 1) != "{") {
        st_local("_ws_parse_ok", "0")
        return
    }
    i++ // consume '{'

    nkeys = J(0, 1, "")
    nvals = J(0, 1, .)
    skeys = J(0, 1, "")
    svals = J(0, 1, "")

    while (i <= n) {
        i = _ws_skip_ws(s, i, n)
        if (i > n) break
        ch = substr(s, i, 1)
        if (ch == "}") break
        if (ch == ",") {
            i++
            continue
        }
        if (ch != char(34)) {
            st_local("_ws_parse_ok", "0")
            return
        }
        k = _ws_read_string(s, i, n)
        i = _ws_skip_ws(s, i, n)
        if (i > n | substr(s, i, 1) != ":") {
            st_local("_ws_parse_ok", "0")
            return
        }
        i++ // consume ':'
        i = _ws_skip_ws(s, i, n)
        if (i > n) break

        ch = substr(s, i, 1)
        if (ch == char(34)) {
            sval = _ws_read_string(s, i, n)
            skeys = skeys \ _ws_map_key(k)
            svals = svals \ sval
        }
        else if (ch == "[" & k == "sites") {
            _ws_parse_sites_array(s, i, n)
        }
        else if (ch == "{" | ch == "[") {
            _ws_skip_nested(s, i, n)
        }
        else {
            tok = ""
            while (i <= n) {
                ch = substr(s, i, 1)
                if (ch == "," | ch == "}" | ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) break
                tok = tok + ch
                i++
            }
            if (tok == "true") {
                nkeys = nkeys \ _ws_map_key(k)
                nvals = nvals \ 1
            }
            else if (tok == "false") {
                nkeys = nkeys \ _ws_map_key(k)
                nvals = nvals \ 0
            }
            else if (tok != "null" & strlen(tok) > 0) {
                val = strtoreal(tok)
                if (!missing(val)) {
                    nkeys = nkeys \ _ws_map_key(k)
                    nvals = nvals \ val
                }
            }
        }
    }

    st_local("_ws_n_num", strofreal(rows(nkeys)))
    for (j = 1; j <= rows(nkeys); j++) {
        st_local("_ws_nk_" + strofreal(j), nkeys[j])
        st_numscalar("_ws_nv_" + strofreal(j), nvals[j])
    }

    st_local("_ws_n_str", strofreal(rows(skeys)))
    for (j = 1; j <= rows(skeys); j++) {
        st_local("_ws_sk_" + strofreal(j), skeys[j])
        st_local("_ws_sv_" + strofreal(j), svals[j])
    }

    st_local("_ws_parse_ok", "1")
}

end
