import matplotlib.pyplot as plt
import numpy as np
import linjär_interp as interp

# Konstanter (enheter i SI: m, kg, s, N, Pa)
L = 1.100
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
b1 = 0.150       # Hjullagerposition [m]
r = 0.2          # Hjulradie [m]
sigmas = 250e6   # Sträckgräns i Pascal (250 MPa = 250e6 Pa)
v = 120 / 3.6    # Maxfart [m/s]
ns = 2.5         # Säkerhetsfaktor mot plastisk deformation [-]
tmax = v / a1    # Tid till maxfart [s]
rho1 = 0.002     # Fasning mellan D och 0.6D

# Yttre krafter
FD = lambda t: (rå * c * A * (a1**2) * t**2) / 2 + a1 * m
NB = lambda t: m * g - (m * g * db - 0.5 * rå * c * a1**2 * t**2 * (h + h1) - m * a1 * h) / (df + db)

# Snittstorheter
def Tz(t, x):
    return np.where(x <= b1, -NB(t) / 2,
                    np.where(x >= L - b1, NB(t) / 2, 0))

def Ty(t, x):
    return np.where(x <= b1, -FD(t) / 2,
                    np.where(x >= L - b1, FD(t) / 2, 0))

def Mz(t, x):
    return np.where(x <= b1, -NB(t) * x / 2,
                    np.where(x <= L - b1, -NB(t) * b1 / 2,
                             -NB(t) * b1 / 2 + 0.5 * NB(t) * (x - L + b1)))

def My(t, x):
    return np.where(x <= b1, -FD(t) * x / 2,
                    np.where(x <= L - b1, -FD(t) * b1 / 2,
                             -FD(t) * b1 / 2 + 0.5 * FD(t) * (x - L + b1)))

def Mtot(t, x):
    return np.sqrt(Mz(t, x)**2 + My(t, x)**2)

def Mv(t, x):
    # Drivkraften FD fördelas lika på bakhjulen (FD/2 per hjul) -> vridmoment ±(FD/2)*r
    return np.where(x <= L / 2, -FD(t) * r / 2, FD(t) * r / 2)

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
    """Nominell effektivspänning enligt von Mises [Pa] längs axeln.
    Se 3.30 i boken: Detta fås då man anser den normerade spänningsvektorn ange en ny
    huvudriktning där simga_x' = sigma_eff, sigma_y'= 0 och sigma_z'= 0 """
    return np.sqrt(sigma_b(t, x, D)**2 + 3 * tau_v(t, x, D)**2)

def sigma_eff_spk(t, x, D):
    Ktb = interp.Kt_boj(rho1, D)
    Ktv = interp.Kt_vrid(rho1, D)
    return np.sqrt((Ktb* sigma_b(t, x, D))**2 + 3 * (Ktv*tau_v(t, x, D))**2)


# Utan spänningskoncentration
def D_axel(t_eval, x_vec):
    sigma_tillaten = sigmas / ns  # Max tillåten spänning [Pa]
    D_steg = 0.0005                # Steglängd: 1 mm (0.001 m)

    # 1. Erforderlig diameter för enbart böjning
    D_boj = 0.005
    while np.max(sigma_b(t_eval, x_vec, D_boj)) > sigma_tillaten:
        D_boj += D_steg

    # 2. Erforderlig diameter för enbart vridning
    D_vrid = 0.005
    while np.max(np.sqrt(3) * tau_v(t_eval, x_vec, D_vrid)) > sigma_tillaten:
        D_vrid += D_steg

    # 3. Erforderlig diameter för kombinerad böjning och vridning
    D_komb = 0.005
    while np.max(sigma_eff(t_eval, x_vec, D_komb)) > sigma_tillaten:
        D_komb += D_steg

    print(f"Krävd diameter (enbart böjning):      D = {D_boj*1000:.0f} mm (d = {0.6*D_boj*1000:.1f} mm)")
    print(f"Krävd diameter (enbart vridning):     D = {D_vrid*1000:.0f} mm (d = {0.6*D_vrid*1000:.1f} mm)")
    print(f"Krävd diameter (kombinerad last):     D = {D_komb*1000:.0f} mm (d = {0.6*D_komb*1000:.1f} mm)")
    
    return D_boj, D_vrid, D_komb

# Med spänningskoncentration (vid dimensionsövergångarna x = b1 och x = L - b1)
def D_axel_spk(t_eval):
    sigma_tillaten = sigmas / ns   # Max tillåten spänning [Pa]
    D_steg = 0.0005                # Steglängd: 0.5 mm (0.0005 m)
    x_kal = np.array([b1, L - b1]) # Kritiska snitt: hålkälarna vid lagren (d = 0.6D)

    # 1. Erforderlig diameter för enbart böjning (med Kt_boj)
    D_boj_spk = 0.005
    while np.max(interp.Kt_boj(rho1, D_boj_spk) * sigma_b(t_eval, x_kal, D_boj_spk)) > sigma_tillaten:
        D_boj_spk += D_steg

    # 2. Erforderlig diameter för enbart vridning (med Kt_vrid)
    D_vrid_spk = 0.005
    while np.max(np.sqrt(3) * interp.Kt_vrid(rho1, D_vrid_spk) * tau_v(t_eval, x_kal, D_vrid_spk)) > sigma_tillaten:
        D_vrid_spk += D_steg

    # 3. Erforderlig diameter för kombinerad böjning och vridning (med Kt_boj och Kt_vrid)
    D_komb_spk = 0.005
    while np.max(sigma_eff_spk(t_eval, x_kal, D_komb_spk)) > sigma_tillaten:
        D_komb_spk += D_steg

    print("\n--- Med spänningskoncentration i hålkälen ---")
    print(f"Krävd diameter (enbart böjning):      D = {D_boj_spk*1000:.1f} mm (d = {0.6*D_boj_spk*1000:.1f} mm)")
    print(f"Krävd diameter (enbart vridning):     D = {D_vrid_spk*1000:.1f} mm (d = {0.6*D_vrid_spk*1000:.1f} mm)")
    print(f"Krävd diameter (kombinerad last):     D = {D_komb_spk*1000:.1f} mm (d = {0.6*D_komb_spk*1000:.1f} mm)")
    print(f"Resulterande formfaktorer vid D_komb: Kt_boj = {interp.Kt_boj(rho1, D_komb_spk):.3f}, Kt_vrid = {interp.Kt_vrid(rho1, D_komb_spk):.3f}")

    return D_boj_spk, D_vrid_spk, D_komb_spk


# Kör beräkning och plotta
t = np.linspace(0, tmax, 1000)
x = np.linspace(0, L, 1000)

D_boj, D_vrid, D_komb = D_axel(tmax, x)
D_boj_spk, D_vrid_spk, D_komb_spk = D_axel_spk(tmax)

plt.figure('Krafter')
plt.plot(t, a1 * t, label='Hastighet [m/s]')
plt.plot(t, FD(t), label='Drevkraft [N]')
plt.plot(t, NB(t), label='Normalkraft [N]')
plt.grid()
plt.legend()

plt.figure('Tvärkrafter')
plt.plot(x, Tz(tmax, x), label='Tvärkraft z-led [N]')
plt.plot(x, Ty(tmax, x), label='Tvärkraft y-led [N]')
plt.xlabel('Position x [m]')
plt.ylabel('Tvärkraft [N]')
plt.grid()
plt.legend()

plt.figure('Moment')
plt.plot(x, Mz(tmax, x), label='Böjmoment z-led [Nm]')
plt.plot(x, My(tmax, x), label='Böjmoment y-led [Nm]')
plt.plot(x, Mtot(tmax, x), label='Böjmoment max-led [Nm]')
plt.plot(x, Mv(tmax, x), label='Vridmoment i x-led [Nm]')
plt.xlabel('Position x [m]')
plt.ylabel('Böjmoment [Nm]')
plt.grid()
plt.legend()

plt.figure('Nominella spänningar (vid D_komb)')
plt.plot(x, sigma_b(tmax, x, D_komb) / 1e6, label='Böjspänning $\\sigma_b$ [MPa]')
plt.plot(x, tau_v(tmax, x, D_komb) / 1e6, label='Vridspänning $\\tau_v$ [MPa]')
plt.plot(x, sigma_eff(tmax, x, D_komb) / 1e6, label='Effektivspänning $\\sigma_{\\mathrm{eff}}$ [MPa]', linewidth=2)
plt.axhline((sigmas / ns) / 1e6, color='r', linestyle='--', label='Tillåten spänning $\\sigma_{\\mathrm{till}}$ [MPa]')
plt.xlabel('Position x [m]')
plt.ylabel('Spänning [MPa]')
plt.title(f'Nominella spänningar längs axeln (D = {D_komb*1000:.1f} mm, d = {0.6*D_komb*1000:.1f} mm)')
plt.grid()
plt.legend()

# Sista figuren: Spänningar vid D_komb_spk inkl. lokala toppar i hålkälarna
x_kal = np.array([b1, L - b1])
Ktb_slut = interp.Kt_boj(rho1, D_komb_spk)
Ktv_slut = interp.Kt_vrid(rho1, D_komb_spk)

sb_lokal   = (Ktb_slut * sigma_b(tmax, x_kal, D_komb_spk)) / 1e6
tv_lokal   = (Ktv_slut * tau_v(tmax, x_kal, D_komb_spk)) / 1e6
seff_lokal = sigma_eff_spk(tmax, x_kal, D_komb_spk) / 1e6

plt.figure('Spänningar med spänningskoncentration (vid D_komb_spk)')
plt.plot(x, sigma_b(tmax, x, D_komb_spk) / 1e6, color='C0', label='Nominell böjspänning $\\sigma_b$ [MPa]')
plt.plot(x, tau_v(tmax, x, D_komb_spk) / 1e6, color='C1', label='Nominell vridspänning $\\tau_v$ [MPa]')
plt.plot(x, sigma_eff(tmax, x, D_komb_spk) / 1e6, color='C2', linewidth=2, label='Nominell effektivspänning $\\sigma_{\\mathrm{eff}}$ [MPa]')

# Markera lokala spänningstoppar i hålkälarna vid x = b1 och x = L - b1
plt.vlines(x_kal, sigma_eff(tmax, x_kal, D_komb_spk) / 1e6, seff_lokal, color='C2', linestyle=':', linewidth=1.5)
plt.plot(x_kal, sb_lokal, 'o', color='C0', markersize=7, label=f'Lokal böjspänning $K_{{t,\\mathrm{{böj}}}}\\sigma_b$ ({sb_lokal[0]:.1f} MPa)')
plt.plot(x_kal, tv_lokal, 's', color='C1', markersize=7, label=f'Lokal vridspänning $K_{{t,\\mathrm{{vrid}}}}\\tau_v$ ({tv_lokal[0]:.1f} MPa)')
plt.plot(x_kal, seff_lokal, '^', color='C2', markersize=9, label=f'Lokal effektivspänning $\\sigma_{{\\mathrm{{eff,lokal}}}}$ ({seff_lokal[0]:.1f} MPa)')

plt.axhline((sigmas / ns) / 1e6, color='r', linestyle='--', label='Tillåten spänning $\\sigma_{\\mathrm{till}}$ [MPa]')
plt.xlabel('Position x [m]')
plt.ylabel('Spänning [MPa]')
plt.title(f'Spänningar inkl. spänningskoncentration i hålkälen (D = {D_komb_spk*1000:.1f} mm, d = {0.6*D_komb_spk*1000:.1f} mm)')
plt.grid()
plt.legend(loc='best', fontsize='small')

plt.show()