import numpy as np
import matplotlib.pyplot as plt
import scipy.special as special
import scipy.integrate
import math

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
m = [4, 8, 16, 32]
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
plt.title("Evolució de l'error (escala log-log) per I")
plt.xticks(np.log10(m), labels=[f"m={N}" for N in m], rotation=45, ha='right')
plt.grid(True, which="both", ls="--")
plt.tight_layout()    
plt.legend()
plt.show()

#Tasca 2
