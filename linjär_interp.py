import numpy as np
"""Detta är data tabeller från 'Stress_Concentration_tabells.pdf under kladd i projektdriven.
Jag har interpolerat värdena för D/d = 5/3 och använt modellerna för Kt i C-2 och C-3 för att
bestämma spänningskoncentrations faktorn i övergången vid böjning och vridning"""
# Tabellvärden från Figur C-2: Axel med dimensionsövergång i böjning (stigande D/d)
_DD_C2 = np.array([1.01, 1.02, 1.03, 1.05, 1.07, 1.10, 1.20, 1.50, 2.00, 3.00, 6.00])
_A_C2  = np.array([0.91938, 0.96048, 0.98061, 0.98137, 0.97527, 0.95120, 0.97098, 0.93836, 0.90879, 0.89334, 0.87868])
_B_C2  = np.array([-0.17032, -0.17711, -0.18381, -0.19653, -0.20958, -0.23757, -0.21796, -0.25759, -0.28598, -0.30860, -0.33243])

# Tabellvärden från Figur C-3: Axel med dimensionsövergång i vridning (stigande D/d)
_DD_C3 = np.array([1.09, 1.20, 1.33, 2.00])
_A_C3  = np.array([0.90337, 0.83425, 0.84897, 0.86331])
_B_C3  = np.array([-0.12692, -0.21649, -0.23161, -0.23865])


def hamta_konstanter(d_kvot=0.6):
    """
    Interpolerar fram konstanterna A och b ur Figur C-2 (böjning) och C-3 (vridning)
    för diameterförhållandet d/D = d_kvot (standard d = 0.6*D -> D/d = 1/0.6).
    """
    Dd_target = 1.0 / d_kvot

    A_boj  = float(np.interp(Dd_target, _DD_C2, _A_C2))
    b_boj  = float(np.interp(Dd_target, _DD_C2, _B_C2))

    A_vrid = float(np.interp(Dd_target, _DD_C3, _A_C3))
    b_vrid = float(np.interp(Dd_target, _DD_C3, _B_C3))

    return A_boj, b_boj, A_vrid, b_vrid


def Kt_boj(rho1, D, d_kvot=0.6):
    """
    Beräknar formfaktorn Kt för böjning (Figur C-2) vid hålkälen.
    Parametrar:
        rho1   : kälradie [m] (t.ex. 0.002 för 2 mm)
        D      : större axeldiameter [m]
        d_kvot : d/D (standard 0.6)
    """
    A_boj, b_boj, _, _ = hamta_konstanter(d_kvot)
    d = d_kvot * D
    return A_boj * (rho1 / d) ** b_boj


def Kt_vrid(rho1, D, d_kvot=0.6):
    """
    Beräknar formfaktorn Kt för vridning (Figur C-3) vid hålkälen.
    Parametrar:
        rho1   : kälradie [m] (t.ex. 0.002 för 2 mm)
        D      : större axeldiameter [m]
        d_kvot : d/D (standard 0.6)
    """
    _, _, A_vrid, b_vrid = hamta_konstanter(d_kvot)
    d = d_kvot * D
    return A_vrid * (rho1 / d) ** b_vrid


if __name__ == "__main__":
    # Testkörning: körs BARA om du startar denna fil direkt,
    # och körs INTE när filen importeras i ditt huvudskript.
    A_b, b_b, A_v, b_v = hamta_konstanter(0.6)
    print(f"Figur C-2 (Böjning):  A = {A_b:.4f}, b = {b_b:.4f}")
    print(f"Figur C-3 (Vridning): A = {A_v:.4f}, b = {b_v:.4f}")

    # Exempel med D = 30 mm och kälradie rho1 = 2 mm
    D_test = 0.030
    rho1_test = 0.002
    print(f"Kt_boj  (D=30 mm, rho1=2 mm) = {Kt_boj(rho1_test, D_test):.3f}")
    print(f"Kt_vrid (D=30 mm, rho1=2 mm) = {Kt_vrid(rho1_test, D_test):.3f}")