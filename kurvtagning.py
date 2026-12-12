from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import linjär_interp as interp

# Skapa mappen "figurer_kurvtagning" i exakt samma katalog som detta skript
bas_mapp = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
fig_mapp = bas_mapp / "figurer_kurvtagning"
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
b1 = 0.150       # Hjullagerposition från axelände [m]
dh = 0.4         # Hjuldiameter [m]
r = dh / 2       # Hjulradie [m]
R = 10.0         # Kurvradie [m]
sigmas = 250e6   # Sträckgräns i Pascal (250 MPa = 250e6 Pa)
v = 120 / 3.6    # Maxfart rakt fram [m/s]
ns = 2.5         # Säkerhetsfaktor mot plastisk deformation [-]
rho1 = 0.002     # Kälradie mellan D och 0.6D [m]

# Tippgräns och vald fartfaktor gamma < gamma_grans (så att Vbi > 0)
gamma_grans = np.sqrt(g * R * L / (2 * h)) / v
gamma = 0.9 * gamma_grans

# Yttre och inre krafter som funktion av fartfaktorn gamma
Fl_funk = lambda gam: 0.5 * rå * c * A * (gam * v)**2
Fc_funk = lambda gam: m * (gam * v)**2 / R
Nb_funk = lambda gam: (m * g * df + Fl_funk(gam) * (h + h1)) / (df + db)
Nf_funk = lambda gam: m * g - Nb_funk(gam)

Vbi_funk = lambda gam: (0.5 * m * g - Fc_funk(gam) * h / L) * (Nb_funk(gam) / (m * g))
Vby_funk = lambda gam: (0.5 * m * g + Fc_funk(gam) * h / L) * (Nb_funk(gam) / (m * g))
Hbi_funk = lambda gam: (df * Fc_funk(gam) * Vbi_funk(gam)) / ((df + db) * (Vby_funk(gam) + Vbi_funk(gam)))
Hby_funk = lambda gam: (df * Fc_funk(gam) * Vby_funk(gam)) / ((df + db) * (Vby_funk(gam) + Vbi_funk(gam)))

# Utvärdera krafterna vid vald fartfaktor gamma
Fl = Fl_funk(gamma)
Fc = Fc_funk(gamma)
Nb = Nb_funk(gamma)
Nf = Nf_funk(gamma)

Vbi = Vbi_funk(gamma)
Vby = Vby_funk(gamma)
Hbi = Hbi_funk(gamma)
Hby = Hby_funk(gamma)

Rvi = ((Vbi + Vby) * b1 - (Hbi + Hby) * r - Vbi * L) / (2 * b1 - L)
Rvy = ((Vbi + Vby) * b1 + (Hbi + Hby) * r - Vby * L) / (2 * b1 - L)

print("--- Yttre och inre krafter (kurvtagning) ---")
print(f"Valt gamma:                   {gamma:.3f} (tippgräns: {gamma_grans:.3f}, fart: {gamma*v*3.6:.1f} km/h)")
print(f"Luftmotståndskraft Fl:        {Fl:.2f} N")
print(f"Centrifugalkraft Fc:          {Fc:.2f} N")
print(f"Axelnormalkrafter:            Nb = {Nb:.2f} N, Nf = {Nf:.2f} N")
print(f"Vertikala bakaxelkrafter:     Vbi = {Vbi:.2f} N, Vby = {Vby:.2f} N")
print(f"Horisontella bakaxelkrafter:  Hbi = {Hbi:.2f} N, Hby = {Hby:.2f} N")
print(f"Lagerreaktioner (vertikalt):  Rvi = {Rvi:.2f} N, Rvy = {Rvy:.2f} N")


# Snittstorheter längs axeln x in [0, L]
def Nx(x):
    # Vänster lager (x = b1) tar upp hela axialkraften Hbi + Hby
    return np.where(x <= b1, -Hbi, Hby)

def Tz(x):
    return np.where(x <= b1, -Vbi,
                    np.where(x >= L - b1, Rvi + Rvy - Vbi, Rvi - Vbi))

def Ty(x):
    return np.where(x <= b1, -Fl / 2,
                    np.where(x >= L - b1, Fl / 2, 0.0))

def Mz(x):
    return np.where(x <= b1, -Vbi * x - Hbi * r,
                    np.where(x <= L - b1, (Rvi - Vbi) * x - Rvi * b1 - Hbi * r,
                             (Rvi + Rvy - Vbi) * x - Rvi * b1 - Rvy * (L - b1) - Hbi * r))

def My(x):
    return np.where(x <= b1, -Fl * x / 2,
                    np.where(x <= L - b1, -Fl * b1 / 2,
                             (Fl * x / 2) - Fl * L / 2))

def Mtot(x):
    return np.sqrt(Mz(x)**2 + My(x)**2)

def Mv(x):
    return np.where(x <= L / 2, -Fl * r / 2, Fl * r / 2)


# Lokal diameter längs axeln (0.6D vid hjul/lager, D i mitten)
def d_axel(x, D):
    return np.where((x <= b1) | (x >= L - b1), 0.6 * D, D)


# Separata spänningsfunktioner
def sigma_b(x, D):
    """Nominell maximal böjnormalspänning [Pa] längs axeln."""
    d_x = d_axel(x, D)
    W_b = (np.pi * d_x**3) / 32
    return Mtot(x) / W_b

def sigma_n(x, D):
    """Nominell axiell normalspänning [Pa] längs axeln."""
    d_x = d_axel(x, D)
    A_x = (np.pi * d_x**2) / 4
    return np.abs(Nx(x)) / A_x

def tau_v(x, D):
    """Nominell maximal skjuvspänning pga. vridning [Pa] längs axeln."""
    d_x = d_axel(x, D)
    W_v = (np.pi * d_x**3) / 16
    return np.abs(Mv(x)) / W_v

def sigma_eff(x, D):
    """Nominell effektivspänning enligt von Mises [Pa] inkl. axialspänning."""
    return np.sqrt((sigma_b(x, D) + sigma_n(x, D))**2 + 3 * tau_v(x, D)**2)

def sigma_eff_spk(x, D):
    """Lokal effektivspänning [Pa] i hålkälen med Kt_böj och Kt_vrid."""
    Ktb = interp.Kt_boj(rho1, D)
    Ktv = interp.Kt_vrid(rho1, D)
    return np.sqrt((Ktb * (sigma_b(x, D) + sigma_n(x, D)))**2 + 3 * (Ktv * tau_v(x, D))**2)


# 1. Dimensionering utan spänningskoncentration
def D_axel(x_vec):
    sigma_tillaten = sigmas / ns
    D_steg = 0.0005

    D_boj = 0.005
    while np.max(sigma_b(x_vec, D_boj) + sigma_n(x_vec, D_boj)) > sigma_tillaten:
        D_boj += D_steg

    D_vrid = 0.005
    while np.max(np.sqrt(3) * tau_v(x_vec, D_vrid)) > sigma_tillaten:
        D_vrid += D_steg

    D_komb = 0.005
    while np.max(sigma_eff(x_vec, D_komb)) > sigma_tillaten:
        D_komb += D_steg

    print("\n--- Utan spänningskoncentration ---")
    print(f"Krävd diameter (enbart böj+axial):   D = {D_boj*1000:.1f} mm (d = {0.6*D_boj*1000:.1f} mm)")
    print(f"Krävd diameter (enbart vridning):    D = {D_vrid*1000:.1f} mm (d = {0.6*D_vrid*1000:.1f} mm)")
    print(f"Krävd diameter (kombinerad last):    D = {D_komb*1000:.1f} mm (d = {0.6*D_komb*1000:.1f} mm)")

    return D_boj, D_vrid, D_komb


# 2. Dimensionering med spänningskoncentration i hålkälarna (x = b1 och x = L - b1)
def D_axel_spk():
    sigma_tillaten = sigmas / ns
    D_steg = 0.0005
    x_kal = np.array([b1, L - b1])

    D_boj_spk = 0.005
    while np.max(interp.Kt_boj(rho1, D_boj_spk) * (sigma_b(x_kal, D_boj_spk) + sigma_n(x_kal, D_boj_spk))) > sigma_tillaten:
        D_boj_spk += D_steg

    D_vrid_spk = 0.005
    while np.max(np.sqrt(3) * interp.Kt_vrid(rho1, D_vrid_spk) * tau_v(x_kal, D_vrid_spk)) > sigma_tillaten:
        D_vrid_spk += D_steg

    D_komb_spk = 0.005
    while np.max(sigma_eff_spk(x_kal, D_komb_spk)) > sigma_tillaten:
        D_komb_spk += D_steg

    print("\n--- Med spänningskoncentration i hålkälen ---")
    print(f"Krävd diameter (enbart böj+axial):   D = {D_boj_spk*1000:.1f} mm (d = {0.6*D_boj_spk*1000:.1f} mm)")
    print(f"Krävd diameter (enbart vridning):    D = {D_vrid_spk*1000:.1f} mm (d = {0.6*D_vrid_spk*1000:.1f} mm)")
    print(f"Krävd diameter (kombinerad last):    D = {D_komb_spk*1000:.1f} mm (d = {0.6*D_komb_spk*1000:.1f} mm)")
    print(f"Resulterande formfaktorer vid D_komb: Kt_boj = {interp.Kt_boj(rho1, D_komb_spk):.3f}, Kt_vrid = {interp.Kt_vrid(rho1, D_komb_spk):.3f}")

    return D_boj_spk, D_vrid_spk, D_komb_spk


# 3. Utmattningsdimensionering och Haigh-diagram
def D_axel_utmattning(D_start=0.04):
    sigma_ub  = 190e6   # Utmattningsgräns rent växlande [Pa]
    sigma_ubp = 170e6   # Pulserande utmattningsgräns (130 +- 130 MPa) [Pa]
    Rm       = 430e6   # Brottgräns (lägre värdet i 430/510 MPa) [Pa]
    nu       = 2.0     # Säkerhetsfaktor mot utmattning (Tabell 2)
    D_steg   = 0.00004  # Steglängd: 0.04 mm
    q        = 0.74    # Känselindex [-]
    K_d      = 1.136   # Dimensionsfaktor [-]
    K_r      = 1.075    # Ytjämnhetsfaktor [-]

    D_u = D_start
    while True:
        Ktb = interp.Kt_boj(rho1, D_u)
        Kf  = 1.0 + q * (Ktb - 1.0)
        red_kal  = 1.0 / (Kf * K_d * K_r)
        red_hjul = 1.0 / (1.0 * K_d * K_r)

        sa_till_kal  = (sigma_ub * red_kal) / nu
        sa_till_hjul = (sigma_ub * red_hjul) / nu

        sa_kal  = sigma_b(L - b1, D_u)   # Nominell böjspänning vid ytterhålkäl (x = L - b1)
        sa_hjul = sigma_b(L, D_u)        # Nominell böjspänning vid ytterhjul (x = L)

        if sa_kal <= sa_till_kal and sa_hjul <= sa_till_hjul:
            break
        D_u += D_steg

    sigma_ub_red = sigma_ub * red_kal
    sigma_a_max = sa_till_kal

    print("\n--- Utmattningsdimensionering (Haigh) ---")
    print(f"Formfaktor & anvisning:       Kt_boj = {Ktb:.3f}, Kf = {Kf:.3f}")
    print(f"Ytterhålkäl (x = L - b1):     sigma_a = {sa_kal/1e6:.1f} MPa <= {sa_till_kal/1e6:.1f} MPa")
    print(f"Ytterhjul   (x = L):          sigma_a = {sa_hjul/1e6:.1f} MPa <= {sa_till_hjul/1e6:.1f} MPa")
    print(f"Krävd axeldiameter (utmattn.): D_u = {D_u*1000:.1f} mm (d = {0.6*D_u*1000:.1f} mm)")

    # Koordinater för Haigh-diagram [MPa]


    
    sm_slat = np.array([0, sigma_ubp/1e6, Rm / 1e6])
    sa_slat = np.array([sigma_ub / 1e6, sigma_ubp / 1e6, 0])

    sm_red = np.array([0, sigma_ubp/1e6, Rm / 1e6])
    sa_red = np.array([sigma_ub_red / 1e6, (sigma_ubp * red_kal) / 1e6, 0])

    # 3. Tillåten utmattningskurva i hålkälen (Kf > 1)
    sm_till_kal = sm_red / nu
    sa_till_kal_vec = sa_red / nu

    # 4. Tillåten utmattningskurva vid ytterhjulet (Kf = 1.0)
    sa_red_hjul = np.array([sigma_ub * red_hjul / 1e6, (sigma_ubp * red_hjul) / 1e6, 0])
    sm_till_hjul = np.array([0, sigma_ubp/1e6, Rm / 1e6]) / nu
    sa_till_hjul_vec = sa_red_hjul / nu

    plt.figure('Haigh-diagram')
    plt.plot(sm_slat, sa_slat, '--', color='gray', label='Utmattningsgräns (slät provstav)')
    plt.plot(sm_red, sa_red, 'b-', linewidth=1.8, label='Reducerad utmattningsgräns (hålkäl)')
    plt.plot(sm_till_hjul, sa_till_hjul_vec, 'm-', linewidth=2.0,
             label=f'Tillåten gräns ytterhjul ($K_f = 1$, $n_u = {nu}$)')
    plt.plot(sm_till_kal, sa_till_kal_vec, 'g-', linewidth=2.2,
             label=f'Tillåten gräns hålkäl ($K_f = {Kf:.2f}$, $n_u = {nu}$)')
    plt.plot([0, sigmas / 1e6], [sigmas / 1e6, 0], 'r--', linewidth=1.5,
             label=f'Flytgräns $R_{{p0.2}} = {sigmas/1e6:.0f}$ MPa')

    plt.plot(0, sa_hjul / 1e6, 'ms', markersize=8, zorder=5,
             label=f'Arbetspunkt ytterhjul (0; {sa_hjul/1e6:.1f} MPa)')
    plt.plot(0, sa_kal / 1e6, 'go', markersize=8, zorder=5,
             label=f'Arbetspunkt hålkäl (0; {sa_kal/1e6:.1f} MPa)')
    
    plt.xlim(-15, 450)
    plt.ylim(0, 270)
    plt.xlabel('Medelspänning $\\sigma_m$ [MPa]')
    plt.ylabel('Spänningsamplitud $\\sigma_a$ [MPa]')
    plt.title(f'Haigh-diagram – Kurvtagning (D = {D_u*1000:.1f} mm, d = {0.6*D_u*1000:.1f} mm)')
    plt.grid(True)
    plt.legend(loc='upper right', fontsize='small')
    plt.savefig(fig_mapp / "07_haigh_diagram.png", dpi=300, bbox_inches="tight")

    return D_u, sigma_a_max, sa_till_hjul


# --- Kör beräkning och spara samtliga figurer ---
x = np.linspace(0, L, 1000)
gam_vec = np.linspace(0, gamma_grans, 300)

# 1. Kör samtliga dimensioneringar (plasticering utan/med spk samt utmattning)
D_boj, D_vrid, D_komb = D_axel(x)
D_boj_spk, D_vrid_spk, D_komb_spk = D_axel_spk()
D_u, sa_till_kal_u, sa_till_hjul_u = D_axel_utmattning(D_start=0.005)

# 2. Välj den största dimensionerande diametern
D_slut = max(D_komb, D_komb_spk, D_u)
print(f"\nDimensionerande slutdiameter (kurvtagning): D_slut = {D_slut*1000:.1f} mm (d = {0.6*D_slut*1000:.1f} mm)")

# Figur 1: Yttre krafter på fordonet som funktion av fartfaktorn gamma
plt.figure('Yttre krafter på fordonet')
plt.plot(gam_vec, Fc_funk(gam_vec), color='C3', linewidth=2, label=f'Centrifugalkraft $F_c(\\gamma)$ ({Fc:.0f} N vid $\\gamma={gamma:.3f}$)')
plt.plot(gam_vec, Nb_funk(gam_vec), color='C0', linewidth=2, label=f'Axelnormalkraft bak $N_b(\\gamma)$ ({Nb:.0f} N)')
plt.plot(gam_vec, Nf_funk(gam_vec), color='C2', linestyle='--', linewidth=1.6, label=f'Axelnormalkraft fram $N_f(\\gamma)$ ({Nf:.0f} N)')
plt.plot(gam_vec, Fl_funk(gam_vec), color='C1', linewidth=1.6, label=f'Luftmotstånd / drivkraft $F_l(\\gamma) = F_D(\\gamma)$ ({Fl:.1f} N)')
plt.axvline(gamma, color='k', linestyle=':', linewidth=1.4, label=f'Vald driftpunkt $\\gamma = {gamma:.3f}$')
plt.axvline(gamma_grans, color='r', linestyle='--', linewidth=1.2, label=f'Tippgräns $\\gamma_{{\\mathrm{{gräns}}}} = {gamma_grans:.3f}$')
plt.xlabel('Fartfaktor $\\gamma$ [-]')
plt.ylabel('Kraft [N]')
plt.title(f'Yttre fordonskrafter vid kurvtagning ($R = {R:.0f}$ m, $v = {v*3.6:.0f}$ km/h)')
plt.grid(True)
plt.legend(loc='best', fontsize='small')
plt.savefig(fig_mapp / "01_yttre_krafter_fordon.png", dpi=300, bbox_inches="tight")

# Figur 2: Vertikala och horisontella hjulkrafter på bakaxeln (inner- och ytterhjul)
plt.figure('Hjulkrafter på bakaxeln')
plt.plot(gam_vec, Vby_funk(gam_vec), color='C0', linewidth=2, label=f'Vertikal ytterhjul $V_{{by}}$ ({Vby:.0f} N)')
plt.plot(gam_vec, Hby_funk(gam_vec), color='C1', linewidth=2, label=f'Horisontell ytterhjul $H_{{by}}$ ({Hby:.0f} N)')
plt.plot(gam_vec, Vbi_funk(gam_vec), color='C0', linestyle='--', linewidth=1.8, label=f'Vertikal innerhjul $V_{{bi}}$ ({Vbi:.0f} N)')
plt.plot(gam_vec, Hbi_funk(gam_vec), color='C1', linestyle='--', linewidth=1.8, label=f'Horisontell innerhjul $H_{{bi}}$ ({Hbi:.0f} N)')
plt.axvline(gamma, color='k', linestyle=':', linewidth=1.4, label=f'Vald driftpunkt $\\gamma = {gamma:.3f}$')
plt.axvline(gamma_grans, color='r', linestyle='--', linewidth=1.2, label=f'Tippgräns ($V_{{bi}} = 0$ vid $\\gamma = {gamma_grans:.3f}$)')
plt.xlabel('Fartfaktor $\\gamma$ [-]')
plt.ylabel('Hjulkraft [N]')
plt.title('Vertikala och horisontella krafter på bakaxeln (inner- och ytterhjul)')
plt.grid(True)
plt.legend(loc='best', fontsize='small')
plt.savefig(fig_mapp / "02_hjulkrafter_bakaxel.png", dpi=300, bbox_inches="tight")

# Figur 3: Normalkraft och tvärkrafter längs axeln
plt.figure('Normalkraft och tvärkrafter')
plt.plot(x, Nx(x), label='Axialkraft $N_x$ [N]')
plt.plot(x, Tz(x), label='Tvärkraft $T_z$ [N]')
plt.plot(x, Ty(x), label='Tvärkraft $T_y$ [N]')
plt.xlabel('Position $x$ [m]')
plt.ylabel('Snittkraft [N]')
plt.title('Axialkraft och tvärkrafter längs bakaxeln (kurvtagning)')
plt.grid(True)
plt.legend()
plt.savefig(fig_mapp / "03_normalkraft_tvarkrafter.png", dpi=300, bbox_inches="tight")

# Figur 4: Böjmoment och vridmoment
plt.figure('Moment')
plt.plot(x, Mz(x), label='Böjmoment $M_z$ [Nm]')
plt.plot(x, My(x), label='Böjmoment $M_y$ [Nm]')
plt.plot(x, Mtot(x), label='Resulterande böjmoment $M_{\\mathrm{tot}}$ [Nm]', linewidth=2)
plt.plot(x, Mv(x), label='Vridmoment $M_v$ [Nm]')
plt.xlabel('Position $x$ [m]')
plt.ylabel('Moment [Nm]')
plt.title('Böj- och vridmoment längs bakaxeln (kurvtagning)')
plt.grid(True)
plt.legend()
plt.savefig(fig_mapp / "04_moment.png", dpi=300, bbox_inches="tight")

# Figur 5: Nominella spänningar vid D_komb
plt.figure('Nominella spänningar (vid D_komb)')
plt.plot(x, sigma_b(x, D_komb) / 1e6, label='Böjspänning $\\sigma_b$ [MPa]')
plt.plot(x, sigma_n(x, D_komb) / 1e6, label='Axialspänning $\\sigma_n$ [MPa]')
plt.plot(x, tau_v(x, D_komb) / 1e6, label='Vridspänning $\\tau_v$ [MPa]')
plt.plot(x, sigma_eff(x, D_komb) / 1e6, label='Effektivspänning $\\sigma_{\\mathrm{eff}}$ [MPa]', linewidth=2)
plt.axhline((sigmas / ns) / 1e6, color='r', linestyle='--', label='Tillåten spänning $\\sigma_{\\mathrm{till}}$ [MPa]')
plt.xlabel('Position $x$ [m]')
plt.ylabel('Spänning [MPa]')
plt.title(f'Nominella spänningar längs axeln (D = {D_komb*1000:.1f} mm, d = {0.6*D_komb*1000:.1f} mm)')
plt.grid(True)
plt.legend()
plt.savefig(fig_mapp / "05_nominella_spanningar.png", dpi=300, bbox_inches="tight")

# Figur 6: Spänningar med spänningskoncentration vid D_komb_spk
x_kal = np.array([b1, L - b1])
Ktb_spk = interp.Kt_boj(rho1, D_komb_spk)
Ktv_spk = interp.Kt_vrid(rho1, D_komb_spk)

sb_lokal   = (Ktb_spk * (sigma_b(x_kal, D_komb_spk) + sigma_n(x_kal, D_komb_spk))) / 1e6
tv_lokal   = (Ktv_spk * tau_v(x_kal, D_komb_spk)) / 1e6
seff_lokal = sigma_eff_spk(x_kal, D_komb_spk) / 1e6

plt.figure('Spänningar med spänningskoncentration (vid D_komb_spk)')
plt.plot(x, sigma_b(x, D_komb_spk) / 1e6, color='C0', label='Nominell böjspänning $\\sigma_b$ [MPa]')
plt.plot(x, tau_v(x, D_komb_spk) / 1e6, color='C1', label='Nominell vridspänning $\\tau_v$ [MPa]')
plt.plot(x, sigma_eff(x, D_komb_spk) / 1e6, color='C2', linewidth=2, label='Nominell effektivspänning $\\sigma_{\\mathrm{eff}}$ [MPa]')

plt.vlines(x_kal, sigma_eff(x_kal, D_komb_spk) / 1e6, seff_lokal, color='C2', linestyle=':', linewidth=1.5)
plt.plot(x_kal, sb_lokal, 'o', color='C0', markersize=7, label=f'Lokal normalspänning $K_{{t,\\mathrm{{böj}}}}(\\sigma_b+\\sigma_n)$ (max {np.max(sb_lokal):.1f} MPa)')
plt.plot(x_kal, tv_lokal, 's', color='C1', markersize=7, label=f'Lokal vridspänning $K_{{t,\\mathrm{{vrid}}}}\\tau_v$ ({tv_lokal[0]:.1f} MPa)')
plt.plot(x_kal, seff_lokal, '^', color='C2', markersize=9, label=f'Lokal effektivspänning $\\sigma_{{\\mathrm{{eff,lokal}}}}$ (max {np.max(seff_lokal):.1f} MPa)')

plt.axhline((sigmas / ns) / 1e6, color='r', linestyle='--', label='Tillåten spänning $\\sigma_{\\mathrm{till}}$ [MPa]')
plt.xlabel('Position $x$ [m]')
plt.ylabel('Spänning [MPa]')
plt.title(f'Spänningar inkl. spänningskoncentration i hålkälen (D = {D_komb_spk*1000:.1f} mm, d = {0.6*D_komb_spk*1000:.1f} mm)')
plt.grid(True)
plt.legend(loc='best', fontsize='small')
plt.savefig(fig_mapp / "06_spanningar_med_spk.png", dpi=300, bbox_inches="tight")

# 3. Slutgiltig spänningskontroll vid D_slut med samtliga maxgränser
x_kal = np.array([b1, L - b1])
seff_nom_kal    = sigma_eff(x_kal, D_slut) / 1e6
seff_lokal_slut = sigma_eff_spk(x_kal, D_slut) / 1e6

plt.figure('Slutgiltig spänningskontroll (vid D_slut)')
plt.plot(x, sigma_b(x, D_slut) / 1e6, color='C0',
         label='Nominell böjspänning $\\sigma_b$ [MPa]')
plt.plot(x, tau_v(x, D_slut) / 1e6, color='C1',
         label='Nominell vridspänning $\\tau_v$ [MPa]')
plt.plot(x, sigma_eff(x, D_slut) / 1e6, color='C2', linewidth=2,
         label='Nominell effektivspänning $\\sigma_{\\mathrm{eff}}$ [MPa]')

# Markera lokal effektivspänning i hålkälarna (med Kt_boj och Kt_vrid)
plt.vlines(x_kal, seff_nom_kal, seff_lokal_slut, color='C2', linestyle=':', linewidth=1.5)
plt.plot(x_kal, seff_lokal_slut, '^', color='C2', markersize=9, zorder=5,
         label=f'Lokal effektivspänning $\\sigma_{{\\mathrm{{eff,lokal}}}}$ ({seff_lokal_slut[1]:.1f} MPa vid ytterhålkäl)')

# Maxgränser för plasticering och utmattning
plt.axhline((sigmas / ns) / 1e6, color='r', linestyle='--', linewidth=1.6,
            label=f'Maxgräns plasticering $\\sigma_{{\\mathrm{{till}}}} = \\sigma_s/n_s$ ({(sigmas/ns)/1e6:.1f} MPa)')
plt.axhline(sa_till_hjul_u / 1e6, color='m', linestyle='--', linewidth=1.6,
            label=f'Maxgräns utmattning ytterhjul ({sa_till_hjul_u/1e6:.1f} MPa)')
plt.axhline(sa_till_kal_u / 1e6, color='darkorange', linestyle='--', linewidth=1.6,
            label=f'Maxgräns utmattning hålkäl ({sa_till_kal_u/1e6:.1f} MPa)')

plt.ylim(0, ((sigmas / ns) / 1e6) * 1.15)
plt.xlabel('Position x [m]')
plt.ylabel('Spänning [MPa]')
plt.title(f'Slutgiltiga spänningar och maxgränser (D = {D_slut*1000:.1f} mm, d = {0.6*D_slut*1000:.1f} mm)')
plt.grid(True)
plt.legend(loc='upper left', fontsize='small')
plt.savefig(fig_mapp / "08_slutgiltig_spanningskontroll.png", dpi=300, bbox_inches="tight")

plt.show()