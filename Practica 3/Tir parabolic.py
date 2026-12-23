import numpy as np
import matplotlib.pyplot as plt 
import scipy.integrate
from scipy.optimize import newton

R = 0.00132

def f(t, u):
    res = np.zeros(4)
    res[0] = u[2]
    res[1] = u[3]
    res[2] = -R*(u[2]**2 + u[3]**2)**(1/2)*u[2]
    res[3] = -R*(u[2]**2 + u[3]**2)**(1/2)*u[3] - 9.8
    return res

alpha = np.array([0.0, 0.0, 100*np.cos(np.pi/4), 100*np.sin(np.pi/4)])
a = 0
b = 10 

#Tasca 1

def Euler_endavant(f, alpha, a, b, m):
    h = (b - a)/m
    x = np.linspace(a, b, m + 1)
    y = np.zeros((m + 1, len(alpha)))
    y[0] = alpha

    for i in range(m):
        y[i + 1] = y[i] + h * f(x[i], y[i])

    return x, y

def RK4(f, alpha, a, b, m):
    h = (b - a)/m
    x = np.linspace(a, b, m + 1)
    y = np.zeros((m + 1, len(alpha)))
    y[0] = alpha

    for i in range(m):
        k1 = f(x[i], y[i])
        k2 = f(x[i] + h/2, y[i] + (h/2)*k1)
        k3 = f(x[i] + h/2, y[i] + h/2*k2)
        k4 = f(x[i] + h, y[i] + h*k3)
        y[i + 1] = y[i] + (h/6) * (k1 + 2*k2 + 2*k3 + k4)

    return x, y

x_euler, y_euler = Euler_endavant(f, alpha, a, b, 20)
x_rk4, y_rk4 = RK4(f, alpha, a, b, 20)

plt.plot(y_euler[:, 0], y_euler[:, 1], "--", marker="o", markersize=3, label="Euler endavant")
plt.plot(y_rk4[:, 0], y_rk4[:, 1], "--", marker="o", markersize=3, label="RK4")
plt.title("Trajectoria del projectil")
plt.xlabel("$x$")
plt.ylabel("$y(x)$")
plt.grid(True, linestyle=":", alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()

print("\n----------APARTAT 1----------\n")
print("La posició del projectil als 10 segons amb Euler és de:", y_euler[-1, :2])
print("La posició del projectil als 10 segons amb RK4 és de:", y_rk4[-1, :2])

#Tasca 2
x_euler, y_euler = Euler_endavant(f, alpha, a, b, 200)
x_rk4, y_rk4 = RK4(f, alpha, a, b, 200)
x_euler_2m, y_euler_2m = Euler_endavant(f, alpha, a, b, 400)
x_rk4_2m, y_rk4_2m = RK4(f, alpha, a, b, 400)

E_euler = np.linalg.norm(y_euler[-1, :2] - y_euler_2m[-1, :2])
E_rel_euler = E_euler/np.linalg.norm(y_euler_2m[-1, :2])

E_rk4 = np.linalg.norm(y_rk4[-1, :2] - y_rk4_2m[-1, :2])
E_rel_rk4 = E_rk4/np.linalg.norm(y_rk4_2m[-1, :2])

print("\n----------APARTAT 2----------\n")
print("L'error relatiu amb Euler és de:", E_rel_euler)
print("L'error relatiu amb RK4 és de:", E_rel_rk4)

#Tasca 3
m = [10, 20, 40, 80, 160, 320, 640, 1280]

evals_rk4 = []
errors_euler_endavant = []
errors_rk4 = []

for m_val in m:
    x_euler, y_euler = Euler_endavant(f, alpha, a, b, m_val)
    x_rk4, y_rk4 = RK4(f, alpha, a, b, m_val)
    x_euler_2m, y_euler_2m = Euler_endavant(f, alpha, a, b, 2*m_val)
    x_rk4_2m, y_rk4_2m = RK4(f, alpha, a, b, 2*m_val)

    E_euler = np.linalg.norm(y_euler[-1, :2] - y_euler_2m[-1, :2])
    E_rel_euler = E_euler/np.linalg.norm(y_euler_2m[-1, :2])
    errors_euler_endavant.append(E_rel_euler)

    E_rk4 = np.linalg.norm(y_rk4[-1, :2] - y_rk4_2m[-1, :2])
    E_rel_rk4 = E_rk4/np.linalg.norm(y_rk4_2m[-1, :2])
    errors_rk4.append(E_rel_rk4)
    evals_rk4.append(4*m_val)

log_errors_endavant = np.log10(errors_euler_endavant)
log_errors_rk4 = np.log10(errors_rk4)
log_evals = np.log10(m)
log_evals_rk4 = np.log10(evals_rk4)

plt.plot(log_evals, log_errors_endavant, "o-", linewidth=2, label="Euler endavant")
plt.plot(log_evals_rk4, log_errors_rk4, "o-", linewidth=2, label="RK4")
plt.title("Gràfica de convergència")
plt.xlabel(r"$\log_{10}(\text{Número d'avaluacions de la funció})$")
plt.ylabel(r"$\log_{10}(\text{Error relatiu})$")
plt.grid(True, linestyle=":", alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()

plt.plot(log_evals, log_errors_endavant, "o-", linewidth=2, label="Euler endavant")
plt.plot(log_evals, log_errors_rk4, "o-", linewidth=2, label="RK4")
plt.title("Gràfica de convergència")
plt.xlabel(r"$\log_{10}(\text{m})$")
plt.ylabel(r"$\log_{10}(\text{Error relatiu})$")
plt.grid(True, linestyle=":", alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()

#Tasca 4
RK45 = scipy.integrate.solve_ivp(f, [0,10], alpha)
RK45_2 = scipy.integrate.solve_ivp(f, [0,10], alpha, atol = 1e-12, rtol = 1e-9)
E_RK45 = np.linalg.norm(RK45.y[:2, -1] - RK45_2.y[:2, -1])
E_rel_rk45 = E_euler/np.linalg.norm(RK45_2.y[:2, -1])

x_euler, y_euler = Euler_endavant(f, alpha, a, b, 50)
x_euler_2m, y_euler_2m = Euler_endavant(f, alpha, a, b, 100)
E_euler = np.linalg.norm(y_euler[-1, :2] - y_euler_2m[-1, :2])
E_rel_euler = E_euler/np.linalg.norm(y_euler_2m[-1, :2])

x_rk4, y_rk4 = RK4(f, alpha, a, b, 12)
x_rk4_2m, y_rk4_2m = RK4(f, alpha, a, b, 24)
E_rk4 = np.linalg.norm(y_rk4[-1, :2] - y_rk4_2m[-1, :2])
E_rel_rk4 = E_rk4/np.linalg.norm(y_rk4_2m[-1, :2])

print("\n----------APARTAT 4----------\n")
print("Posició del projectil als 10 segons amb solve.ivp (RK45) és de:", RK45.y[:2, -1])
print("La funció solve.ivp (RK45) ha avaluat la funció", RK45.nfev, "vegades")
print("L'error relatiu de RK45 és de", E_rel_rk45)
print("Posició del projectil als 10 segons amb Euler endavant és de:", y_euler[-1,:2])
print("La funció Euler endavant ha avaluat la funció m = 50 vegades")
print("L'error relatiu de Euler és de", E_rel_euler)
print("Posició del projectil als 10 segons amb RK4 és de:", y_rk4[-1,:2])
print("La funció RK4 ha avaluat la funció 4*m = 48 vegades")
print("L'error relatiu de RK4 és de", E_rel_rk4)

#Tasca 5
def impacte_terra(t, u):
    return u[1]

impacte_terra.terminal = True
impacte_terra.direction = -1

sol_impacte = scipy.integrate.solve_ivp(f, [0, 20], alpha, events = impacte_terra)
t_impacte = sol_impacte.t_events[0][0]
x_impacte = sol_impacte.y_events[0][0, 0]
y_impacte = sol_impacte.y_events[0][0, 1]

print("\n----------APARTAT 5----------\n")
print("Instant en el que el projectil toca el terra:", t_impacte, "segons")
print("Posició x en el que el projectil toca el terra:", x_impacte)
print("Posició y en el que el projectil toca el terra:", y_impacte)

#Tasca 6
def distancia(theta):
    alpha = np.array([0.0, 0.0, 100*np.cos(theta), 100*np.sin(theta)])
    impacte_terra.terminal = True
    impacte_terra.direction = -1
    sol_impacte = scipy.integrate.solve_ivp(f, [0, 30], alpha, events = impacte_terra)
    x_impacte = sol_impacte.y_events[0][0, 0]
    return x_impacte - 500

theta = newton(distancia, np.pi/4)
alpha_theta = np.array([0.0, 0.0, 100*np.cos(theta), 100*np.sin(theta)])
sol_impacte = scipy.integrate.solve_ivp(f, [0, 20], alpha_theta, events = impacte_terra)
t_impacte = sol_impacte.t_events[0][0]
x_impacte = sol_impacte.y_events[0][0, 0]
y_impacte = sol_impacte.y_events[0][0, 1]

print("\n----------APARTAT 6----------\n")
print("L'angle amb el que haurem de tirar el projectil per arribar als 500 metres serà de:", theta)
print("El projectil impactarà al segon:", t_impacte)
print("Posició x en el que el projectil toca el terra:", x_impacte)
print("Posició y en el que el projectil toca el terra:", y_impacte)

theta = newton(distancia, np.pi/6)
alpha_theta = np.array([0.0, 0.0, 100*np.cos(theta), 100*np.sin(theta)])
sol_impacte = scipy.integrate.solve_ivp(f, [0, 20], alpha_theta, events = impacte_terra)
t_impacte = sol_impacte.t_events[0][0]
x_impacte = sol_impacte.y_events[0][0, 0]
y_impacte = sol_impacte.y_events[0][0, 1]

print()
print("L'angle amb el que haurem de tirar el projectil per arribar als 500 metres serà de:", theta)
print("El projectil impactarà al segon:", t_impacte)
print("Posició x en el que el projectil toca el terra:", x_impacte)
print("Posició y en el que el projectil toca el terra:", y_impacte)
