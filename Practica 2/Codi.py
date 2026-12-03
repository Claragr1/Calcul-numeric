import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate

#Tasca 1

def TrapeziCompost(f, a, b, m):
    h = (b - a)/m
    sum = 0
    x_nodes = np.linspace(a, b, m + 1)
    for i in range (1, m):
        sum += f(x_nodes[i])
    return (f(a) + 2*sum + f(b))*(h/2)

def SimpsonCompost(f, a, b, m):
    h = (b - a)/(2*m)
    sum = 0
    x_nodes = np.linspace(a, b, 2*m + 1)
    for i in range(1, m + 1):
        sum += f(x_nodes[2*i - 2])
        sum += 4*f(x_nodes[2*i - 1])
        sum += f(x_nodes[2*i])
    return (h/3)*sum

def f(x):
    return np.sin(np.exp(2*x))

I_exacte = scipy.integrate.quad(f,0,2)
m = np.array([4, 8, 16, 32])
a, b = 0, 2

err_trap, err_simp = [], []

for i in m:
    err_trap.append(abs(I_exacte[0] - TrapeziCompost(f, a, b, i)))
    err_simp.append(abs(I_exacte[0] - SimpsonCompost(f, a, b, i)))

log_num_punts = np.log10(m)                                              
log_err_trap = np.log10(err_trap)
log_err_simp = np.log10(err_simp)
plt.figure()
plt.plot(log_num_punts, log_err_trap, 'o-', label='Error Trapezi Compost') 
plt.plot(log_num_punts, log_err_simp, 'o-', label='Error Simpson Compost')               
plt.xlabel("log10(intervals)")                                           
plt.ylabel("log10(Error)")                                                      
plt.title("Evolució de l'error (escala log-log) per $I = \int_{0}^{2} \sin(e^{2x}) dx$")
plt.xticks(np.log10(m), labels=[f"m={N}" for N in m], rotation=45, ha='right')
plt.grid(True, which="both", ls="--")
plt.tight_layout()    
plt.legend()
plt.show()


evals_trapezi = m + 1
log_evals_trapezi = np.log10(evals_trapezi)

evals_simpson = 2*m + 1
log_evals_simpson = np.log10(evals_simpson)

all_evals = np.sort(np.unique(np.concatenate((evals_trapezi, evals_simpson))))
log_all_evals = np.log10(all_evals)

plt.figure()
plt.plot(log_evals_trapezi, log_err_trap, 'o-', label='Error Trapezi Compost', color='tab:blue')
plt.plot(log_evals_simpson, log_err_simp, 's-', label='Error Simpson Compost', color='tab:orange') # 's' per a marcador quadrat
plt.xlabel("log10(Nombre d'avaluacions)")
plt.ylabel("log10(Error absolut)")
plt.title(r"Comparativa de Convergència per $I = \int_{0}^{2} \sin(e^{2x}) dx$")
plt.xticks(log_all_evals, labels=[f"{N}" for N in all_evals], rotation=45, ha='right')
plt.grid(True, which="both", ls="--")
plt.legend()
plt.tight_layout()
plt.show()

print("-------TASCA 1-------")
print('Valor exacte de la integral :', I_exacte[0])
for i in m:
    aproxT = TrapeziCompost(f, a, b, i)
    aproxS = SimpsonCompost(f, a, b, i)
    print(f'Valor aproximat (Trapezoide) amb {i} intervals:', aproxT)
    print(f'Valor aproximat (Simpson) amb {i} intervals:', aproxS)

#Tasca 2

m1 = 33
m2 = 33

while (np.abs(I_exacte[0] - TrapeziCompost(f, a, b, m1)) > 0.5e-6):
    m1 += 1
    
while (np.abs(I_exacte[0] - SimpsonCompost(f, a, b, m2)) > 0.5e-6):
    m2 += 1

print()
print("-------TASCA 2-------")
errTrap = np.abs(I_exacte[0] - TrapeziCompost(f, a, b, m1))
errSimp = np.abs(I_exacte[0] - SimpsonCompost(f, a, b, m2))
print("Error (Trapezi) amb", m1, "intervals:", errTrap)
print(TrapeziCompost(f, a, b, m1))
print("Error (Simpson) amb", m2, "intervals:", errSimp)
print(SimpsonCompost(f, a, b, m2))

#Tasca 3

def SimpsonSimple(f, a, b):
    h = (b - a)/2
    c = (b + a)/2
    return (h/3)*(f(a) + 4*f(c) + f(b))

def SimpsonAdaptativa(f, a, b, epsilon):
    c = (b + a)/2
    S_ab = SimpsonSimple(f, a, b)
    S_ac = SimpsonSimple(f, a, c)
    S_cb = SimpsonSimple(f, c, b)
    E_ab = np.abs(S_ab - (S_ac + S_cb))
    if (E_ab < epsilon*(b - a)):
        return S_ab
    return SimpsonAdaptativa(f, a, c, epsilon) + SimpsonAdaptativa(f, c, b, epsilon)
    
#Tasca 4

aprox_1 = SimpsonAdaptativa(f, a, b, 1e-3)
aprox_2 = SimpsonAdaptativa(f, a, b, 1e-6)

print()
print("-------TASCA 4-------")
print("Aproximació amb Simpson adaptatiu amb error < 10^-3:", aprox_1)
print("Error absolut amb Simpson adaptatiu", np.abs(I_exacte[0] - aprox_1))
print("Aproximació amb Simpson adaptatiu amb error < 10^-6:", aprox_2)
print("Error absolut amb Simpson adaptatiu", np.abs(I_exacte[0] - aprox_2))

#Tasca 5 i 6

abscisses = []
def SimpsonAdaptativaModificat(f, a, b, epsilon):
    c = (b + a)/2
    
    S_ab = SimpsonSimple(f, a, b)
    S_ac = SimpsonSimple(f, a, c)
    S_cb = SimpsonSimple(f, c, b)
    
    E_ab = np.abs(S_ab - (S_ac + S_cb))
    
    if (E_ab < epsilon*(b - a)):
        abscisses.append(a)
        return S_ab
    return SimpsonAdaptativaModificat(f, a, c, epsilon) + SimpsonAdaptativaModificat(f, c, b, epsilon)

#Dibuixem la funció original

x = np.linspace(a, b, 500)
y = f(x)

plt.figure()
plt.plot(x, y, label=r'$f(x) = \sin(e^{2x})$', color='tab:blue')
plt.title(r"Gràfica de $f(x) = \sin(e^{2x})$ en l'interval $[0, 2]$")
plt.xlabel('$x$')
plt.ylabel('$f(x)$')
plt.axvline(x=a, color='gray', linestyle='--', alpha=0.7)
plt.axvline(x=b, color='gray', linestyle='--', alpha=0.7)
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.legend()
plt.tight_layout()
plt.show()

#Dibuixem les gràfiques i calculem els subintervals

print()
print("-------TASCA 6-------")
aprox_1 = SimpsonAdaptativaModificat(f, a, b, 0.5e-3)
abscisses.append(b)
abscisses.sort()
im = []
for i in range(len(abscisses)):
    im.append(f(abscisses[i]))
plt.plot(abscisses,im,'o-')
plt.title('Discretització obtinguda amb precisió de 10^-3')
print('Subintervals necessaris amb Simpson Adaptatiu per obtenir error < 10^-3:',len(abscisses)-1)
plt.show()

abscisses = []
im = []  
aprox_2 = SimpsonAdaptativaModificat(f, a, b, 0.5e-6)
abscisses.append(b)
abscisses.sort()
for i in range(len(abscisses)):
    im.append(f(abscisses[i]))
plt.plot(abscisses,im,'o-')
plt.title('Discretització obtinguda amb precisió de 10^-6')
print('Subintervals necessaris amb Simpson Adaptatiu per obtenir error < 10^-6:',len(abscisses)-1)
plt.show()

