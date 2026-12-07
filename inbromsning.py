import matplotlib.pyplot as plt
import numpy as np

#Konstanter
m = 200
g = 9.81
hg = 0.3
hL = 0.25
df = 1
db = 0.4
rå = 1.225
c = 0.4
A = 0.6
aa = 6
ab = 15

v = 120/3.6

# tmaxa = v/aa
tmaxb = v/ab

# FD = lambda t: m*aa + 1/2*rå*c*A*aa**2*t**2
# NBa = lambda t: m*g - (m*g*db - 1/2*rå*c*aa**2*t**2*(hg+hL) - m*aa*hg)/(df+db)
# NFa = lambda t: (m*g*db - 1/2*rå*c*aa**2*t**2*(hg+hL) - m*aa*hg)/(df+db)

FR = lambda t: m*ab - 1/2*rå*c*A*(v-ab*t/tmaxb)**2
NBb = lambda t: m*g - (m*g*db - rå*c*(v-ab*t/tmaxb)**2*(hg+hL)*1/2 + m*ab*hg)/(df+db)
NFb = lambda t: (m*g*db - rå*c*(v-ab*t/tmaxb)**2*(hg+hL)*1/2 + m*ab*hg)/(df+db) 

# ta = np.linspace(0,np.abs(tmaxa),1000)
tb = np.linspace(0,np.abs(tmaxb),1000)

#Böjning i två plan vid retardation

inre_hjulkraft = max(NBb(tb))/2
inre_bromskraft = max(FR(tb))/2
bl = 0.2 #lagrets position
L = 1.2 #axelns längd
bb = 0.5*bl #bromsens position
dh = 0.3 #hjulets diameter
rb = 0.3*dh #bromskivans diameter

x_pos_böj = [0, bb, bl, L/2, L-bl, L-bb, L]
x_pos_vrid = [0,bb,bb+0.00001,L/2, L-bb-0.00001,L-bb,L]
vert_moment = [0, inre_hjulkraft*bb, inre_hjulkraft*bl, inre_hjulkraft*bl, inre_hjulkraft*bl, inre_hjulkraft*bb, 0]
hori_moment = [0,
            -inre_bromskraft*bb, 
            inre_bromskraft*(dh/(4*rb)-(1/2)), 
            inre_bromskraft*(dh/(4*rb)-(1/2)), 
            inre_bromskraft*(dh/(4*rb)-(1/2)),
            -inre_bromskraft*bb, 
            0]
komb_moment = []
for i in range(len(vert_moment)):
    komb_moment.append(np.sqrt(vert_moment[i]**2+hori_moment[i]**2))

vridning = [FR(tmaxb)*dh/4, FR(tmaxb)*dh/4, 0, 0, 0, FR(tmaxb)*dh/4, FR(tmaxb)*dh/4]

#axeldiametrar beroende på lastfall
sigma_s = 250*1e6 #sträckgräns [N/m^2]
tau_s = 160 #skjuvgräns
ns = 2.5 #säkerhetsfaktor mot plasticering
D = [] #minimidiameter i böjning
Dd = 0.6 #skillnad i dimension mellan tunna och tjocka axeln

for i in range(len(x_pos_böj)):
    if i not in [2,3,4]:
        D.append(((1024*(vert_moment[i]**2+hori_moment[i]**2-(vert_moment[i]*hori_moment[i])
                        )+48*FR(tmaxb)**2*dh**2)/(np.pi*(sigma_s/ns)**2))**(1/6)/Dd)
    elif i == 3:
        D.append(((1024*(vert_moment[i]**2+hori_moment[i]**2-(vert_moment[i]*hori_moment[i])
                                ))/(np.pi*(sigma_s/ns)**2))**(1/6))
    else:
        D.append(((1024*(vert_moment[i]**2+hori_moment[i]**2-(vert_moment[i]*hori_moment[i])
                                ))/(np.pi*(sigma_s/ns)**2))**(1/6)/Dd)

# for i in range(len(komb_moment)):
#     if i != 3:
#         Db.append(((32*komb_moment[i]*ns*1000)/(np.pi*sigma_s))**(1/3)/Dd)
#     elif i == 3:
#         Db.append(((32*komb_moment[i]*ns*1000)/(np.pi*sigma_s))**(1/3))

# Dv = []
# for i in range(len(komb_moment)):
#     Dv.append(((16*vridning[i]*ns)/np.pi*tau_s)**(1/3)/Dd)

Akonc_böj = 0.920
Bkonc_böj = -0.270
kälradie = 0.001 #[m]

sigma_max = 1e10 #Gissning
sigma_till = sigma_s/ns

D_konc = np.max(D) #Startgissning
for iterationer in range(20):
    d = 0.6 * D_konc
    Kt = Akonc_böj * (kälradie/d)**(Bkonc_böj)
    d_ny = (Kt * 32 * komb_moment[2] / (np.pi * sigma_till))**(1/3)
    D_konc_ny = d_ny / 0.6
    sigma_nom = 32*komb_moment[2]/(np.pi*d**3)
    sigma_max = Kt*sigma_nom
    if abs(D_konc_ny - D_konc) < 1e-6:
        break
    D_konc = D_konc_ny

# print(NBa(0), NBa(tmaxa), "NB acceleration")
print(NBb(0), NBb(tmaxb), "NB inbromsning")
# print(NFa(0), NFa(tmaxa), "NF acceleration")
print(NFb(0), NFb(tmaxb), "NF inbromsning")

# print(np.max(Db), "mm Min diameter böjning")
# print(np.max(Dv), "mm Min diameter vridning")

print(f"Minimidiameter för bakaxeln säkrad mot plasticering: {np.max(D)*1e3} mm")
print(f"Minimidiameter för bakaxeln vid spänningskoncentration: {D_konc*1e3} mm")
# print(np.max(Db_konc), "mm Min diameter böjning inkl spänningskoncentration")

# plt.figure(0)
# plt.plot(ta, FD(ta), label = "Drevkraft")
# plt.plot(ta, NBa(ta), label = "Normalkraft bak")
# plt.plot(ta, NFa(ta), label = "Normalkraft fram")
# plt.legend()

plt.figure(1)
plt.plot(tb, FR(tb), label = "Bromskraft")
plt.plot(tb, NBb(tb), label = "Normalkraft bak")
plt.plot(tb, NFb(tb), label = "Normalkraft fram")
plt.legend()

plt.figure(2)
plt.plot(x_pos_böj, vert_moment, label = "Vertikalt böjmoment")
plt.plot(x_pos_böj, hori_moment, label = "Horizontellt böjmoment")
plt.plot(x_pos_böj, komb_moment, label = "Kombinerat böjmoment")
plt.plot(x_pos_vrid, vridning, label = "Vridmoment")
plt.xlabel("Position på axeln [m]")
plt.ylabel("Moment [Nm]")
plt.grid(True)
plt.legend()

plt.show()

