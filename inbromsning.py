from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import linjär_interp as interp

# Skapa mappen "figurer_inbromsning" i samma katalog som detta skript
bas_mapp = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
fig_mapp = bas_mapp / "figurer_inbromsning"
fig_mapp.mkdir(parents=True, exist_ok=True)

# Konstanter (enheter i SI: m, kg, s, N, Pa)
L = 1.100        # Bakaxelns totallängd [m]
m = 200          # Massa [kg]
g = 9.81         # Tyngdacceleration [m/s^2]
h = 0.45         # Tyngdpunktens höjd [m]
h1 = 0.25        # Avstånd mellan TP och luftmotståndets angreppspunkt [m]
df = 1.0         # Avstånd framaxel till TP [m]
db = 0.4         # Avstånd bakaxel till TP [m]
rå = 1.225       # Densitet luft [kg/m^3]
c = 0.4          # Luftmotståndskoefficient [-]
A = 0.6          # Frontarea [m^2]
a1 = 6.0         # Acceleration [m/s^2]
a2 = 15.0        # Retardation [m/s^2]
b1 = 0.150       # Hjullagerposition från axelände [m]
bb = 0.5 * b1    # Bromsskivornas position från axelände [m] (< b1)
dh = 0.4         # Hjuldiameter [m]
rb = 0.3 * dh    # Bromsbackens angreppsradie [m] (< 0.35 * dh)
sigmas = 250e6   # Sträckgräns i Pascal (250 MPa = 250e6 Pa)
v = 120 / 3.6    # Utgångsfart vid inbromsning [m/s]
ns = 2.5         # Säkerhetsfaktor mot plastisk deformation [-]
tmax = v / a2    # Total bromstid till stillastående [s]
rho1 = 0.002     # Kälradie mellan D och 0.6D [m]

# Yttre krafter vid inbromsning (0 <= t <= tmax)
v_broms = lambda t: v - a2 * t
FL      = lambda t: 0.5 * rå * c * A * v_broms(t)**2
FR      = lambda t: m * a2 - FL(t)
NF      = lambda t: (m * g * db - FL(t) * (h + h1) + m * a2 * h) / (df + db)
NB      = lambda t: m * g - NF(t)
F_back  = lambda t: FR(t) * dh / (4 * rb)  # Tangentiell kraft per bromsskiva vid x = bb och x = L - bb

# Snittstorheter längs axeln x in [0, L]
def Tz(t, x):
    return np.where(x <= b1, -NB(t) / 2,
                    np.where(x >= L - b1, NB(t) / 2, 0))

def Ty(t, x):
    return np.where(x <= bb, -FR(t) / 2,
           np.where(x <= b1, -FR(t) / 2 + F_back(t),
           np.where(x < L - b1, 0,
           np.where(x < L - bb, FR(t) / 2 - F_back(t),
                    FR(t) / 2))))

def Mz(t, x):
    return np.where(x <= b1, -NB(t) * x / 2,
                    np.where(x <= L - b1, -NB(t) * b1 / 2,
                             -NB(t) * (L - x) / 2))

def My(t, x):
    return np.where(x <= bb, -FR(t) * x / 2,
           np.where(x <= b1, -FR(t) * x / 2 + F_back(t) * (x - bb),
           np.where(x <= L - b1, -FR(t) * b1 / 2 + F_back(t) * (b1 - bb),
           np.where(x <= L - bb, -FR(t) * (L - x) / 2 + F_back(t) * (L - bb - x),
                    -FR(t) * (L - x) / 2))))

def Mtot(t, x):
    return np.sqrt(Mz(t, x)**2 + My(t, x)**2)

def Mv(t, x):
    # Bromsmomentet ±(FR/2)*(dh/2) = ±FR*dh/4 tas upp i bromsskivorna vid x = bb och x = L - bb
    return np.where(x <= bb, -FR(t) * dh / 4,
                    np.where(x >= L - bb, FR(t) * dh / 4, 0.0))

# Lokal diameter längs axeln (0.6D vid hjul/lager, D i mitten)
def d_axel(x, D):
    return np.where((x <= b1) | (x >= L - b1), 0.6 * D, D)

# Separata spänningsfunktioner
def sigma_b(t, x, D):
    """Nominell maximal böjnormalspänning [Pa] längs axeln."""
    d_x = d_axel(x, D)
    W_b = (np.pi * d_x**3) / 32
    return Mtot(t, x) / W_b

def tau_v(t, x, D):
    """Nominell maximal skjuvspänning pga. vridning [Pa] längs axeln."""
    d_x = d_axel(x, D)
    W_v = (np.pi * d_x**3) / 16
    return np.abs(Mv(t, x)) / W_v

def sigma_eff(t, x, D):
    """Nominell effektivspänning enligt von Mises [Pa] längs axeln."""
    return np.sqrt(sigma_b(t, x, D)**2 + 3 * tau_v(t, x, D)**2)

def sigma_eff_spk(t, x, D):
    """Lokal effektivspänning [Pa] i hålkälen med Kt_böj och Kt_vrid."""
    Ktb = interp.Kt_boj(rho1, D)
    Ktv = interp.Kt_vrid(rho1, D)
    return np.sqrt((Ktb * sigma_b(t, x, D))**2 + 3 * (Ktv * tau_v(t, x, D))**2)


# Utan spänningskoncentration (utvärderas över hela bromsförloppet t_vec och axeln x_vec)
def D_axel(t_vec, x_vec):
    sigma_tillaten = sigmas / ns  # Max tillåten spänning [Pa]
    D_steg = 0.0002                # Steglängd: 0.2 mm (0.0002 m)
    T_grid = np.asarray(t_vec)[:, None]
    X_grid = np.asarray(x_vec)[None, :]

    # 1. Erforderlig diameter för enbart böjning
    D_boj = 0.005
    while np.max(sigma_b(T_grid, X_grid, D_boj)) > sigma_tillaten:
        D_boj += D_steg

    # 2. Erforderlig diameter för enbart vridning
    D_vrid = 0.005
    while np.max(np.sqrt(3) * tau_v(T_grid, X_grid, D_vrid)) > sigma_tillaten:
        D_vrid += D_steg

    # 3. Erforderlig diameter för kombinerad böjning och vridning
    D_komb = 0.005
    while np.max(sigma_eff(T_grid, X_grid, D_komb)) > sigma_tillaten:
        D_komb += D_steg

    print("--- Utan spänningskoncentration (inbromsning) ---")
    print(f"Krävd diameter (enbart böjning):      D = {D_boj*1000:.1f} mm (d = {0.6*D_boj*1000:.1f} mm)")
    print(f"Krävd diameter (enbart vridning):     D = {D_vrid*1000:.1f} mm (d = {0.6*D_vrid*1000:.1f} mm)")
    print(f"Krävd diameter (kombinerad last):     D = {D_komb*1000:.1f} mm (d = {0.6*D_komb*1000:.1f} mm)")

    return D_boj, D_vrid, D_komb


# Med spänningskoncentration (vid dimensionsövergångarna x = b1 och x = L - b1)
def D_axel_spk(t_vec):
    sigma_tillaten = sigmas / ns   # Max tillåten spänning [Pa]
    D_steg = 0.0002                # Steglängd: 0.2 mm (0.0002 m)
    T_grid = np.asarray(t_vec)[:, None]
    X_kal  = np.array([b1, L - b1])[None, :]  # Kritiska snitt: hålkälarna vid lagren (d = 0.6D)

    # 1. Erforderlig diameter för enbart böjning (med Kt_boj)
    D_boj_spk = 0.005
    while np.max(interp.Kt_boj(rho1, D_boj_spk) * sigma_b(T_grid, X_kal, D_boj_spk)) > sigma_tillaten:
        D_boj_spk += D_steg

    # 2. Erforderlig diameter för enbart vridning (med Kt_vrid; Mv = 0 vid x = b1 då bb < b1)
    D_vrid_spk = 0.005
    while np.max(np.sqrt(3) * interp.Kt_vrid(rho1, D_vrid_spk) * tau_v(T_grid, X_kal, D_vrid_spk)) > sigma_tillaten:
        D_vrid_spk += D_steg

    # 3. Erforderlig diameter för kombinerad böjning och vridning (med Kt_boj och Kt_vrid)
    D_komb_spk = 0.005
    while np.max(sigma_eff_spk(T_grid, X_kal, D_komb_spk)) > sigma_tillaten:
        D_komb_spk += D_steg

    print("\n--- Med spänningskoncentration i hålkälen (inbromsning) ---")
    print(f"Krävd diameter (enbart böjning):      D = {D_boj_spk*1000:.1f} mm (d = {0.6*D_boj_spk*1000:.1f} mm)")
    print(f"Krävd diameter (enbart vridning):     D = {D_vrid_spk*1000:.1f} mm (d = {0.6*D_vrid_spk*1000:.1f} mm)")
    print(f"Krävd diameter (kombinerad last):     D = {D_komb_spk*1000:.1f} mm (d = {0.6*D_komb_spk*1000:.1f} mm)")
    print(f"Resulterande formfaktorer vid D_komb_spk: Kt_boj = {interp.Kt_boj(rho1, D_komb_spk):.3f}, Kt_vrid = {interp.Kt_vrid(rho1, D_komb_spk):.3f}")

    return D_boj_spk, D_vrid_spk, D_komb_spk


# Utmattningsdimensionering och Haigh-diagram
def D_axel_utmattning(t_vec, x_vec, D_start = 0.040):
    """
    Kontrollerar utmattning vid roterande böjning (sigma_m = 0) i både:
      1) Snittet med störst nominell böjspänning (vid bromsskivan x = bb, utan hålkäl: Kf = 1)
      2) Hålkälen vid hjullagret (x = b1, med utmattningsanvisningsfaktor Kf)
    """
    sigma_ub  = 190e6   # Utmattningsgräns rent växlande [Pa]
    sigma_ubp = 170e6   # Pulserande utmattningsgräns (130 +- 130 MPa) [Pa]
    Rm       = 430e6   # Brottgräns (lägre värdet i 430/510 MPa) [Pa]
    nu       = 2.0     # Säkerhetsfaktor mot utmattning (Tabell 2)
    D_steg   = 0.00004  # Steglängd: 0.04 mm
    q        = 0.74    # Känselindex [-]
    K_d      = 1.136   # Dimensionsfaktor [-]
    K_r      = 1.075    # Ytjämnhetsfaktor [-]
    T_grid   = np.asarray(t_vec)[:, None]
    X_grid   = np.asarray(x_vec)[None, :]

    # Reduktion vid bromsskivan (x = bb, utan hålkäl -> Kf = 1)
    red_bb         = 1.0 / (K_d * K_r)
    sigma_ub_red_bb = sigma_ub * red_bb
    sigma_a_max_bb = sigma_ub_red_bb / nu

    D_u = D_start
    while True:
        Ktb = interp.Kt_boj(rho1, D_u)
        Kf  = 1.0 + q * (Ktb - 1.0)
        red_kal = 1.0 / (Kf * K_d * K_r)

        sigma_ub_red_kal = sigma_ub * red_kal
        sigma_a_max_kal = sigma_ub_red_kal / nu

        sigma_a_nom_bb  = np.max(sigma_b(T_grid, X_grid, D_u))  # Största nominella böjspänning (vid x = bb)
        sigma_a_nom_kal = np.max(sigma_b(T_grid, b1, D_u))      # Nominell böjspänning i hålkälen (vid x = b1)

        if (sigma_a_nom_bb <= sigma_a_max_bb) and (sigma_a_nom_kal <= sigma_a_max_kal):
            break
        D_u += D_steg

    print("\n--- Utmattningsdimensionering (Haigh, inbromsning) ---")
    print(f"Formfaktor & anvisning (x = b1): Kt_boj = {Ktb:.3f}, Kf = {Kf:.3f}")
    print(f"Bromsskiva (x = bb, Kf = 1):     sigma_a = {sigma_a_nom_bb/1e6:.1f} MPa <= {sigma_a_max_bb/1e6:.1f} MPa (sigma_ub,red = {sigma_ub_red_bb/1e6:.1f} MPa)")
    print(f"Hålkäl (x = b1, med Kf):         sigma_a = {sigma_a_nom_kal/1e6:.1f} MPa <= {sigma_a_max_kal/1e6:.1f} MPa (sigma_ub,red = {sigma_ub_red_kal/1e6:.1f} MPa)")
    print(f"Krävd axeldiameter (utmattn.):    D_u = {D_u*1000:.1f} mm (d = {0.6*D_u*1000:.1f} mm)")

    # --- Koordinater för Haigh-diagram [MPa] ---
    sm_slat = np.array([0, sigma_ubp/1e6, Rm / 1e6])
    sa_slat = np.array([sigma_ub / 1e6, sigma_ubp / 1e6, 0])

    # Utan hålkäl (bromsskiva x = bb, Kf = 1)
    sm_red_bb  = np.array([0, sigma_ubp/1e6, Rm / 1e6])
    sa_red_bb  = np.array([sigma_ub_red_bb / 1e6, (sigma_ubp * red_bb) / 1e6, 0])
    sm_till_bb = sm_red_bb / nu
    sa_till_bb = sa_red_bb / nu

    # Med hålkäl (hjullager x = b1, med Kf)
    sm_red_kal  = np.array([0, sigma_ubp/1e6, Rm / 1e6])
    sa_red_kal  = np.array([sigma_ub_red_kal / 1e6, (sigma_ubp * red_kal) / 1e6, 0])
    sm_till_kal = sm_red_kal / nu
    sa_till_kal = sa_red_kal / nu

    plt.figure('Haigh-diagram (Inbromsning)')
    plt.plot(sm_slat, sa_slat, '--', color='gray', label='Utmattningsgräns (slät provstav)')
    plt.plot(sm_red_bb, sa_red_bb, 'b--', linewidth=1.4, label='Reducerad gräns bromsskiva ($x = b_b$, $K_f = 1$)')
    plt.plot(sm_till_bb, sa_till_bb, 'b-', linewidth=2.0, label=f'Tillåten gräns bromsskiva ($n_u = {nu}$)')
    plt.plot(sm_red_kal, sa_red_kal, 'g--', linewidth=1.4, label=f'Reducerad gräns hålkäl ($x = b_1$, $K_f = {Kf:.2f}$)')
    plt.plot(sm_till_kal, sa_till_kal, 'g-', linewidth=2.0, label=f'Tillåten gräns hålkäl ($n_u = {nu}$)')
    plt.plot([0, sigmas / 1e6], [sigmas / 1e6, 0], 'r--', linewidth=1.5, label=f'Flytgräns $R_{{p0.2}} = {sigmas/1e6:.0f}$ MPa')

    plt.plot(0, sigma_a_nom_bb / 1e6, 'bo', markersize=8, zorder=5,
             label=f'Arbetspunkt bromsskiva $x = b_b$ (0; {sigma_a_nom_bb/1e6:.1f} MPa)')
    plt.plot(0, sigma_a_nom_kal / 1e6, 'gs', markersize=8, zorder=5,
             label=f'Arbetspunkt hålkäl $x = b_1$ (0; {sigma_a_nom_kal/1e6:.1f} MPa)')

    plt.xlim(-15, 450)
    plt.ylim(0, 270)
    plt.xlabel('Medelspänning $\\sigma_m$ [MPa]')
    plt.ylabel('Spänningsamplitud $\\sigma_a$ [MPa]')
    plt.title(f'Haigh-diagram – inbromsning (D = {D_u*1000:.1f} mm, d = {0.6*D_u*1000:.1f} mm)')
    plt.grid(True)
    plt.legend(loc='upper right', fontsize='x-small')
    plt.savefig(fig_mapp / "haigh_diagram.png", dpi=300, bbox_inches="tight")

    return D_u, sigma_a_max_bb, sigma_a_max_kal


# Kör beräkning och plotta
t = np.linspace(0, tmax, 1000)
x = np.linspace(0, L, 1000)

D_boj, D_vrid, D_komb = D_axel(t, x)
D_boj_spk, D_vrid_spk, D_komb_spk = D_axel_spk(t)
D_u, sigma_a_till_bb_ub, sigma_a_till_kal_ub = D_axel_utmattning(t, x)

# Slutgiltig dimensionerande diameter måste klara både plasticering och utmattning i alla snitt
D_slut = max(D_komb, D_komb_spk, D_u)
Ktb_u_slut = interp.Kt_boj(rho1, D_slut)
Kf_u_slut = 1.0 + 0.74 * (Ktb_u_slut - 1.0)
sigma_a_till_bb_slut  = (190e6 / (1.136 * 1.25)) / 2.0
sigma_a_till_kal_slut = (190e6 / (Kf_u_slut * 1.136 * 1.25)) / 2.0

print(f"\nDimensionerande slutdiameter (inbromsning): D_slut = {D_slut*1000:.1f} mm (d = {0.6*D_slut*1000:.1f} mm)")

# 1. Yttre krafter och hastighet under bromsförloppet
plt.figure('Krafter (Inbromsning)')
plt.plot(t, v_broms(t), label='Hastighet $v(t)$ [m/s]')
plt.plot(t, FR(t), label='Bromskraft bak $F_R$ [N]')
plt.plot(t, NB(t), label='Normalkraft bak $N_B$ [N]')
plt.plot(t, NF(t), label='Normalkraft fram $N_F$ [N]')
plt.xlabel('Tid t [s]')
plt.grid()
plt.legend()
plt.savefig(fig_mapp / "krafter.png", dpi=300, bbox_inches="tight")

# 2. Tvärkrafter vid t = tmax (då bromskraften FR är som störst)
plt.figure('Tvärkrafter (Inbromsning)')
plt.plot(x, Tz(tmax, x), label='Tvärkraft z-led $T_z$ [N]')
plt.plot(x, Ty(tmax, x), label='Tvärkraft y-led $T_y$ [N]')
plt.xlabel('Position x [m]')
plt.ylabel('Tvärkraft [N]')
plt.grid()
plt.legend()
plt.savefig(fig_mapp / "tvarkrafter.png", dpi=300, bbox_inches="tight")

# 3. Böj- och vridmoment vid t = tmax
plt.figure('Moment (Inbromsning)')
plt.plot(x, Mz(tmax, x), label='Böjmoment z-led $M_z$ [Nm]')
plt.plot(x, My(tmax, x), label='Böjmoment y-led $M_y$ [Nm]')
plt.plot(x, Mtot(tmax, x), label='Resulterande böjmoment $M_{\\mathrm{tot}}$ [Nm]')
plt.plot(x, Mv(tmax, x), label='Vridmoment $M_v$ [Nm]')
plt.xlabel('Position x [m]')
plt.ylabel('Moment [Nm]')
plt.grid()
plt.legend()
plt.savefig(fig_mapp / "moment.png", dpi=300, bbox_inches="tight")

# 4. Nominella spänningar vid D_komb
plt.figure('Nominella spänningar (vid D_komb)')
plt.plot(x, sigma_b(tmax, x, D_komb) / 1e6, label='Böjspänning $\\sigma_b$ [MPa]')
plt.plot(x, tau_v(tmax, x, D_komb) / 1e6, label='Vridspänning $\\tau_v$ [MPa]')
plt.plot(x, sigma_eff(tmax, x, D_komb) / 1e6, label='Effektivspänning $\\sigma_{\\mathrm{eff}}$ [MPa]', linewidth=2)
plt.axhline((sigmas / ns) / 1e6, color='r', linestyle='--', label='Tillåten spänning $\\sigma_{\\mathrm{till}}$ [MPa]')
plt.xlabel('Position x [m]')
plt.ylabel('Spänning [MPa]')
plt.title(f'Nominella spänningar längs axeln – inbromsning (D = {D_komb*1000:.1f} mm, d = {0.6*D_komb*1000:.1f} mm)')
plt.grid()
plt.legend()
plt.savefig(fig_mapp / "nominella_spanningar.png", dpi=300, bbox_inches="tight")

# 5. Spänningar vid D_komb_spk inkl. lokala toppar i hålkälarna
x_kal = np.array([b1, L - b1])
Ktb_spk = interp.Kt_boj(rho1, D_komb_spk)
Ktv_spk = interp.Kt_vrid(rho1, D_komb_spk)

sb_lokal   = (Ktb_spk * sigma_b(tmax, x_kal, D_komb_spk)) / 1e6
tv_lokal   = (Ktv_spk * tau_v(tmax, x_kal, D_komb_spk)) / 1e6
seff_lokal = sigma_eff_spk(tmax, x_kal, D_komb_spk) / 1e6

plt.figure('Spänningar med spänningskoncentration (vid D_komb_spk)')
plt.plot(x, sigma_b(tmax, x, D_komb_spk) / 1e6, color='C0', label='Nominell böjspänning $\\sigma_b$ [MPa]')
plt.plot(x, tau_v(tmax, x, D_komb_spk) / 1e6, color='C1', label='Nominell vridspänning $\\tau_v$ [MPa]')
plt.plot(x, sigma_eff(tmax, x, D_komb_spk) / 1e6, color='C2', linewidth=2, label='Nominell effektivspänning $\\sigma_{\\mathrm{eff}}$ [MPa]')

plt.vlines(x_kal, sigma_eff(tmax, x_kal, D_komb_spk) / 1e6, seff_lokal, color='C2', linestyle=':', linewidth=1.5)
plt.plot(x_kal, sb_lokal, 'o', color='C0', markersize=7, label=f'Lokal böjspänning $K_{{t,\\mathrm{{böj}}}}\\sigma_b$ ({sb_lokal[0]:.1f} MPa)')
plt.plot(x_kal, tv_lokal, 's', color='C1', markersize=7, label=f'Lokal vridspänning $K_{{t,\\mathrm{{vrid}}}}\\tau_v$ ({tv_lokal[0]:.1f} MPa)')
plt.plot(x_kal, seff_lokal, '^', color='C2', markersize=9, label=f'Lokal effektivspänning $\\sigma_{{\\mathrm{{eff,lokal}}}}$ ({seff_lokal[0]:.1f} MPa)')

plt.axhline((sigmas / ns) / 1e6, color='r', linestyle='--', label='Tillåten spänning $\\sigma_{\\mathrm{till}}$ [MPa]')
plt.xlabel('Position x [m]')
plt.ylabel('Spänning [MPa]')
plt.title(f'Spänningar inkl. spänningskoncentration – inbromsning (D = {D_komb_spk*1000:.1f} mm, d = {0.6*D_komb_spk*1000:.1f} mm)')
plt.grid()
plt.legend(loc='best', fontsize='small')
plt.savefig(fig_mapp / "spanningar_med_spk.png", dpi=300, bbox_inches="tight")

# 6. Slutgiltig kontrollplot vid D_slut med samtliga maxgränser
seff_nom_kal    = sigma_eff(tmax, x_kal, D_slut) / 1e6
seff_lokal_slut = sigma_eff_spk(tmax, x_kal, D_slut) / 1e6

plt.figure('Slutgiltig spänningskontroll (vid D_slut)')
plt.plot(x, sigma_b(tmax, x, D_slut) / 1e6, color='C0',
         label='Nominell böjspänning $\\sigma_b$ [MPa]')
plt.plot(x, tau_v(tmax, x, D_slut) / 1e6, color='C1',
         label='Nominell vridspänning $\\tau_v$ [MPa]')
plt.plot(x, sigma_eff(tmax, x, D_slut) / 1e6, color='C2', linewidth=2,
         label='Nominell effektivspänning $\\sigma_{\\mathrm{eff}}$ [MPa]')

plt.vlines(x_kal, seff_nom_kal, seff_lokal_slut, color='C2', linestyle=':', linewidth=1.5)
plt.plot(x_kal, seff_lokal_slut, '^', color='C2', markersize=9, zorder=5,
         label=f'Lokal effektivspänning $\\sigma_{{\\mathrm{{eff,lokal}}}}$ ({seff_lokal_slut[0]:.1f} MPa)')

plt.axhline((sigmas / ns) / 1e6, color='r', linestyle='--', linewidth=1.6,
            label=f'Maxgräns plasticering $\\sigma_{{\\mathrm{{till}}}} = \\sigma_s/n_s$ ({(sigmas/ns)/1e6:.1f} MPa)')
plt.axhline(sigma_a_till_bb_slut / 1e6, color='b', linestyle='--', linewidth=1.6,
            label=f'Maxgräns utmattning bromsskiva $K_f=1$ ({sigma_a_till_bb_slut/1e6:.1f} MPa)')
plt.axhline(sigma_a_till_kal_slut / 1e6, color='m', linestyle='--', linewidth=1.6,
            label=f'Maxgräns utmattning hålkäl $x=b_1$ ({sigma_a_till_kal_slut/1e6:.1f} MPa)')

plt.ylim(0, ((sigmas / ns) / 1e6) * 1.15)
plt.xlabel('Position x [m]')
plt.ylabel('Spänning [MPa]')
plt.title(f'Slutgiltiga spänningar och maxgränser – inbromsning (D = {D_slut*1000:.1f} mm, d = {0.6*D_slut*1000:.1f} mm)')
plt.grid(True)
plt.legend(loc='upper center', fontsize='x-small')
plt.savefig(fig_mapp / "slutgiltig_spanningskontroll.png", dpi=300, bbox_inches="tight")

print(f"\nAlla figurer har sparats i: {fig_mapp}")
print(Mtot(tmax,L/2))
plt.show()