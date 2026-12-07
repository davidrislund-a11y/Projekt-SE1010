from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Skapa mappen "tabeller" i samma katalog som detta skript
bas_mapp = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
tabell_mapp = bas_mapp / "tabelle_acceleration"
tabell_mapp.mkdir(parents=True, exist_ok=True)


def rita_tabell(filnamn, rubrik, kolumner, rader, kolumnbredder, radhojd=0.42, font_size=9.5):
    """
    Renderar en vetenskapligt formaterad tabell (booktabs-stil) som högupplöst PNG-bild
    och sparar den i mappen "tabeller".
    """
    n_rader = len(rader) + 1  # inkl. rubrikrad
    fig_bredd = sum(kolumnbredder)
    fig_hojd = n_rader * radhojd + 0.55

    fig, ax = plt.subplots(figsize=(fig_bredd, fig_hojd), dpi=300)
    ax.axis('off')
    ax.set_xlim(0, fig_bredd)
    ax.set_ylim(0, fig_hojd)

    # Tabellrubrik ovanför tabellen
    y_top = fig_hojd - 0.35
    ax.text(0.05, y_top + 0.12, rubrik, fontsize=font_size + 0.5,
            fontweight='bold', va='bottom', ha='left', color='#111827')

    # Rita rubrikrad
    y_rad = y_top - radhojd
    ax.add_patch(plt.Rectangle((0, y_rad), fig_bredd, radhojd,
                               facecolor='#E2E8F0', edgecolor='none', zorder=1))
    # Övre booktabs-linje & linje under rubrikrad
    ax.plot([0, fig_bredd], [y_top, y_top], color='#0F172A', linewidth=1.6, zorder=3)
    ax.plot([0, fig_bredd], [y_rad, y_rad], color='#0F172A', linewidth=1.1, zorder=3)

    x_pos = 0.0
    for j, (kol_namn, bredd) in enumerate(zip(kolumner, kolumnbredder)):
        ha = 'center' if j > 0 and j < len(kolumner) - 1 else 'left'
        x_text = x_pos + bredd / 2 if ha == 'center' else x_pos + 0.12
        ax.text(x_text, y_rad + radhojd / 2, kol_namn, fontsize=font_size,
                fontweight='bold', va='center', ha=ha, color='#0F172A', zorder=4)
        x_pos += bredd

    # Rita datarader
    for i, rad in enumerate(rader):
        y_rad -= radhojd
        bg_color = '#F8FAFC' if i % 2 == 1 else '#FFFFFF'
        ax.add_patch(plt.Rectangle((0, y_rad), fig_bredd, radhojd,
                                   facecolor=bg_color, edgecolor='none', zorder=1))
        # Tunn avdelningslinje mellan rader
        ax.plot([0, fig_bredd], [y_rad, y_rad], color='#CBD5E1', linewidth=0.4, zorder=2)

        x_pos = 0.0
        for j, (cell, bredd) in enumerate(zip(rad, kolumnbredder)):
            # Centrera betecknings- och värdekolumner, vänsterställ beskrivningstext
            if j == 0 or (j == len(kolumner) - 1 and len(kolumner) >= 4 and len(cell) > 12):
                ha = 'left'
                x_text = x_pos + 0.12
            elif j == 2 and len(kolumner) == 4 and len(cell) > 15:
                ha = 'left'
                x_text = x_pos + 0.12
            else:
                ha = 'center'
                x_text = x_pos + bredd / 2

            ax.text(x_text, y_rad + radhojd / 2, cell, fontsize=font_size,
                    va='center', ha=ha, color='#1E293B', zorder=4)
            x_pos += bredd

    # Nedre booktabs-linje
    ax.plot([0, fig_bredd], [y_rad, y_rad], color='#0F172A', linewidth=1.6, zorder=3)

    ut_sokvag = tabell_mapp / filnamn
    plt.savefig(ut_sokvag, dpi=300, bbox_inches='tight', pad_inches=0.08, facecolor='white')
    plt.close(fig)
    print(f"Sparade {ut_sokvag} ({fig_bredd:.1f} x {fig_hojd:.1f} tum)")


# --- TABELL 1 ---
rita_tabell(
    filnamn="Tabell_1_Fordon.png",
    rubrik="Tabell 1. Modellparametrar för fordon och körförhållanden.",
    kolumner=["Parameter", "Beteckning", "Tillåtet intervall", "Valt basvärde", "SI-värde i modell"],
    kolumnbredder=[3.6, 1.3, 1.9, 1.9, 1.9],
    rader=[
        ["Maxfart vid körning rakt fram", "$v$", "70–120 km/h", "120 km/h", "33,33 m/s"],
        ["Kurvradie vid kurvtagning", "$R$", "5–15 m", "5–15 m", "5–15 m"],
        ["Hastighetsfaktor vid kurvtagning", "$\\gamma$", "Ska bestämmas", "Beräknas (< 1)", "–"],
        ["Maximal acceleration", "$a_1$", "6 m/s²", "6,0 m/s²", "6,0 m/s²"],
        ["Maximal retardation (inbromsning)", "$-a_2$", "15 m/s²", "15,0 m/s²", "15,0 m/s²"],
        ["Fordonets massa inkl. förare", "$m$", "100–200 kg", "200 kg", "200 kg"],
        ["Luftmotståndskoefficient", "$c$", "0,2–0,4", "0,4", "0,4"],
        ["Fordonets frontarea", "$A$", "0,4–0,6 m²", "0,6 m²", "0,6 m²"],
        ["Luftens densitet", "$\\rho$", "Fysikalisk konstant", "1,225 kg/m³", "1,225 kg/m³"],
        ["Tyngdacceleration", "$g$", "Fysikalisk konstant", "9,81 m/s²", "9,81 m/s²"],
        ["Avstånd framaxel till tyngdpunkt (TP)", "$d_f$", "600–1000 mm", "1000 mm", "1,00 m"],
        ["Avstånd bakaxel till tyngdpunkt (TP)", "$d_b$", "200–400 mm", "400 mm", "0,40 m"],
        ["Tyngdpunktens höjd över mark", "$h$", "30–60 cm", "45 cm", "0,45 m"],
        ["Höjd mellan TP och luftmotstånd", "$h_1$", "15–25 cm", "25 cm", "0,25 m"],
    ]
)

# --- TABELL 2 ---
rita_tabell(
    filnamn="Tabell_2_Bakaxel.png",
    rubrik="Tabell 2. Geometriska parametrar och säkerhetsfaktorer för bakaxeln.",
    kolumner=["Parameter", "Beteckning", "Tillåtet intervall", "Valt basvärde", "SI-värde i modell"],
    kolumnbredder=[3.6, 1.3, 1.9, 1.9, 1.9],
    rader=[
        ["Bakaxelns totallängd", "$L$", "1000–1200 mm", "1100 mm", "1,10 m"],
        ["Hjullagerposition från axelände", "$b_1$", "100–200 mm", "150 mm", "0,15 m"],
        ["Hjuldiameter", "$d_h$", "240–400 mm", "400 mm", "0,40 m"],
        ["Bromsskivornas position från axelände", "$b_b$", "$< b_1$", "< 150 mm", "m"],
        ["Bromsbackens angreppsradie", "$r_b$", "$< 0,35\\,d_h$", "< 140 mm", "m"],
        ["Drevets position längs axeln", "$b_d$", "Mellan $b_1$ och $L/2$", "150–550 mm", "m"],
        ["Drevets radie", "$r_d$", "$< 0,4\\,d_h$", "< 160 mm", "m"],
        ["Bakaxelns huvuddiameter (mittparti)", "$D$", "Ska bestämmas", "Dimensioneras", "m"],
        ["Axeldiameter vid hjul och lager", "$d$", "$0,6\\,D$", "$0,6\\,D$", "m"],
        ["Kälradie vid dimensionsövergång", "$\\rho_1$", "1–4 mm", "2,0 mm", "0,002 m"],
        ["Säkerhetsfaktor mot plasticering", "$n_s$", "2,5", "2,5", "2,5"],
        ["Säkerhetsfaktor mot utmattning", "$n_u$", "2,0", "2,0", "2,0"],
    ]
)

# --- TABELL 3 ---
rita_tabell(
    filnamn="Tabell_3_Beteckningar.png",
    rubrik="Tabell 3. Beteckningar för yttre krafter, snittstorheter och spänningar.",
    kolumner=["Storhet", "Beteckning", "Beskrivning och verkningsriktning", "Enhet"],
    kolumnbredder=[2.7, 2.1, 5.1, 1.2],
    rader=[
        ["Luftmotståndskraft", "$F_L$", "Horisontell bromsande aerodynamisk kraft på fordonet", "N"],
        ["Drivkraft", "$F_D$", "Total framåtriktad friktionskraft mellan bakhjul och vägbana", "N"],
        ["Bromskraft", "$F_r,\\; F_b$", "Total bromskraft vid bakhjulen ($F_r$) samt per bromsskiva ($F_b$)", "N"],
        ["Centrifugalkraft", "$F_c$", "Radiellt utåtriktad tröghetskraft i TP vid kurvtagning", "N"],
        ["Axelnormalkrafter", "$N_F,\\; N_B$", "Total vertikal normalkraft på framaxel ($N_F$) och bakaxel ($N_B$)", "N"],
        ["Lagerreaktioner", "$R_A,\\; R_B,\\; R_H$", "Reaktionskrafter i hjullagren vid $x = b_1$ och $x = L - b_1$", "N"],
        ["Vertikala hjulkrafter", "$V_{fi}, V_{fy}, V_{bi}, V_{by}$", "Vertikala normalkrafter på inre ($i$) och yttre ($y$) hjul i kurva", "N"],
        ["Horisontella hjulkrafter", "$H_{fi}, H_{fy}, H_{bi}, H_{by}$", "Horisontella sidokrafter på inre ($i$) och yttre ($y$) hjul i kurva", "N"],
        ["Vridmoment", "$M_v,\\; M_{\\mathrm{motor}}$", "Vridmoment i respektive axelhalva ($M_v$) och motormoment", "Nm"],
        ["Tvärkrafter", "$T_y,\\; T_z$", "Inre tvärkrafter längs axeln i horisontal- ($y$) och vertikalplan ($z$)", "N"],
        ["Böjmoment", "$M_y,\\; M_z,\\; M_{\\mathrm{tot}}$", "Böjmoment kring $y$- och $z$-axel samt resulterande böjmoment", "Nm"],
        ["Normal- och skjuvspänning", "$\\sigma_b,\\; \\tau_v$", "Nominell böjnormalspänning och vridskjuvspänning i ytterfiber", "Pa / MPa"],
        ["Effektivspänning", "$\\sigma_{\\mathrm{eff}}$", "Jämförelsespänning enligt von Mises flytkriterium", "Pa / MPa"],
        ["Spänningskoncentration", "$K_t,\\; K_f$", "Geometrisk formfaktor ($K_t$) och utmattningsanvisningsfaktor ($K_f$)", "–"],
    ]
)

# --- TABELL 4 ---
rita_tabell(
    filnamn="Tabell_4_Materialdata.png",
    rubrik="Tabell 4. Materialdata och reduktionsfaktorer för SS 141450-1 (S275).",
    kolumner=["Material- / utmattningsparameter", "Beteckning", "Tabellvärde", "SI-värde i modell", "Källa / kommentar"],
    kolumnbredder=[3.3, 1.6, 1.8, 1.8, 2.7],
    rader=[
        ["Sträckgräns (0,2-gräns)", "$R_{p0.2},\\; \\sigma_s$", "250 MPa", "$250 \\cdot 10^6$ Pa", "Ståltabell, SS 141450-1"],
        ["Brottgräns", "$R_m$", "430 / 510 MPa", "$430 \\cdot 10^6$ Pa", "Konservativt (lägre värde)"],
        ["Utmattningsgräns, rent växlande", "$\\sigma_u$", "$\\pm 140$ MPa", "$140 \\cdot 10^6$ Pa", "Slät provstav ($\\sigma_m = 0$)"],
        ["Utmattningsgräns, pulserande drag", "$\\sigma_{up}$", "$130 \\pm 130$ MPa", "$130 \\cdot 10^6$ Pa", "Brytpunkt i Haigh-diagram"],
        ["Tillåten spänning mot plasticering", "$\\sigma_{\\mathrm{till}}$", "$\\sigma_s / n_s$", "$100 \\cdot 10^6$ Pa", "Med säkerhetsfaktor $n_s = 2,5$"],
        ["Känselindex (anvisningskänslighet)", "$q$", "0,74", "0,74", "$R_m = 430$ MPa, $\\rho_1 = 2$ mm"],
        ["Dimensionsfaktor", "$K_d$", "1,136", "1,136", "Formelsamling (klenare del $d$)"],
        ["Ytjämnhetsfaktor", "$K_r$", "1,25", "1,25", "Antagen svarvad yta i hålkäl"],
        ["Formfaktorkonstanter, böjning", "$A_{\\mathrm{böj}},\\; b_{\\mathrm{böj}}$", "0,9285; −0,2671", "–", "Interpolerat, Figur C-2"],
        ["Formfaktorkonstanter, vridning", "$A_{\\mathrm{vrid}},\\; b_{\\mathrm{vrid}}$", "0,8562; −0,2351", "–", "Interpolerat, Figur C-3"],
    ]
)

print(f"\nAlla tabeller har sparats i: {tabell_mapp}")