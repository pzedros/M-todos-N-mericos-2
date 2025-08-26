import numpy as np
import matplotlib.pyplot as plt
from numpy.f2py.crackfortran import vars2fortran

# Definição das Equações
def dv1dt(t,x1,x2,x3,v1,v2,v3):
    return -(k1/m1) * x1 + (k2/m1) * (x2 - x1)

def dv2dt(t,x1,x2,x3,v1,v2,v3):
    return -(k2/m2) * (x1 - x2) + (k3/m2) * (x3 - x2)

def dv3dt(t,x1,x2,x3,v1,v2,v3):
    return (k3/m3) * (x2 - x3)

def dx1dt(t,x1,x2,x3,v1,v2,v3):
    return v1

def dx2dt(t,x1,x2,x3,v1,v2,v3):
    return v2

def dx3dt(t,x1,x2,x3,v1,v2,v3):
    return v3

# Definição das constantes
k1 = 3000
k2 = 2400
k3 = 1800
m1 = 12000
m2 = 10000
m3 = 8000

# Definição do intervalo de tempo
a = 0 # Inicial
b = 20 # Final
n = 50
h = (b-a)/n
t = np.linspace(a,b,n)

# Definição das condições iniciais
x1 = np.zeros(n)
x1[0] = 0
x2 = np.zeros(n)
x2[0] = 0
x3 = np.zeros(n)
x3[0] = 0
v1 = np.zeros(n)
v1[0] = 1
v2 = np.zeros(n)
v2 [0] = 0
v3 = np.zeros(n)
v3[0] = 0

for i in range (0,n-1):
    x1[i+1] = x1[i] + h * dx1dt(t[i],x1[i],x2[i],x3[i],v1[i],v2[i],v3[i])
    v1[i+1] = v1[i] + h * dv1dt(t[i],x1[i],x2[i],x3[i],v1[i],v2[i],v3[i])
    x2[i + 1] = x2[i] + h * dx2dt(t[i], x1[i], x2[i], x3[i], v1[i], v2[i], v3[i])
    v2[i + 1] = v2[i] + h * dv2dt(t[i], x1[i], x2[i], x3[i], v1[i], v2[i], v3[i])
    x3[i + 1] = x3[i] + h * dx3dt(t[i], x1[i], x2[i], x3[i], v1[i], v2[i], v3[i])
    v3[i + 1] = v3[i] + h * dv3dt(t[i], x1[i], x2[i], x3[i], v1[i], v2[i], v3[i])

plt.plot(t, x1, 'o-', label="Euler")
plt.plot(t, x2, 'o-', label="Euler")
plt.plot(t, x3, 'o-', label="Euler")
plt.title("Posição x(t)")
plt.xlabel("Tempo [s]")
plt.ylabel("x(t) [m]")
plt.legend()

plt.tight_layout()
plt.show()

plt.plot(t, v, '-', label="Analítica")