
#Testa AI direkt i dina favoritappar … 
#Använd Gemini för att skapa utkast och finjustera innehåll, och få Gemini Pro med åtkomst till senaste generationens AI från Google för 255 kr 65 kr i 3 månader (anpassat pris)

import matplotlib.pyplot as plt
import numpy as np

#Konstanter
m = 200
g = 9.81
hg = 0.3
hL = 0.20
df = 1
db = 0.4
rå = 1.225
c = 0.4
A = 0.6
aa = 6
ab = 15

v = 120/3.6

tmaxa = v/aa
tmaxb = v/ab

FD = lambda t: m*aa + 1/2*rå*c*A*aa**2*t**2
NBa = lambda t: m*g - (m*g*db - 1/2*rå*c*aa**2*t**2*(hg+hL) - m*aa*hg)/(df+db)
NFa = lambda t: (m*g*db - 1/2*rå*c*aa**2*t**2*(hg+hL) - m*aa*hg)/(df+db)

FR = lambda t: m*ab - 1/2*rå*c*A*(v-ab*t/tmaxb)**2
NBb = lambda t: m*g - (m*g*db - rå*c*(v-ab*t/tmaxb)**2*(hg+hL)*1/2 + m*ab*hg)/(df+db)
NFb = lambda t: (m*g*db - rå*c*(v-ab*t/tmaxb)**2*(hg+hL)*1/2 + m*ab*hg)/(df+db) 

ta = np.linspace(0,np.abs(tmaxa),1000)
tb = np.linspace(0,np.abs(tmaxb),1000)

print(NBa(0), NBa(tmaxa), "NB acceleration")
print(NBb(0), NBb(tmaxb), "NB inbromsning")
print(NFa(0), NFa(tmaxa), "NF acceleration")
print(NFb(0), NFb(tmaxb), "NF inbromsning")

plt.figure(0)
plt.plot(ta, FD(ta), label = "Drevkraft")
plt.plot(ta, NBa(ta), label = "Normalkraft bak")
plt.plot(ta, NFa(ta), label = "Normalkraft fram")
plt.legend()

plt.figure(1)
plt.plot(tb, FR(tb), label = "Bromskraft")
plt.plot(tb, NBb(tb), label = "Normalkraft bak")
plt.plot(tb, NFb(tb), label = "Normalkraft fram")
plt.legend()

plt.show()

