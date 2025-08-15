import numpy as np
import matplotlib.pyplot as plt

#Definir intervalo
a=0
b=4

#passo
n=15
h=(b-a)/n

# Função do PVI: y' = 4 e^(0.8 t) - 0.5 y
def f(t, y):
    return 4 * np.exp(0.8 * t) - 0.5 * y

# Solução analítica
def analitica(t):
    return (4 / 1.3) * (np.exp(0.8 * t) - np.exp(-0.5 * t)) + 2 * np.exp(-0.5 * t)

# Parâmetros do problema

t = np.linspace(a, b, n)
y = np.zeros(n)
Ept=np.zeros(n)

# Condição inicial
y[0] = 2

for i in range(n - 1):
    k1 = h * f(t[i], y[i])
    k2 = h * f(t[i] + h / 2, y[i] + k1 / 2)
    k3 = h * f(t[i] + h / 2, y[i] + k2 / 2)
    k4 = h * f(t[i] + h, y[i] + k3)
    y[i + 1] = y[i] + (1 / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    Ept[i + 1] = abs((analitica(t[i + 1]) - y[i + 1]) / analitica(t[i + 1]))


# Solução exata
y_exata = analitica(t)

# Erro absoluto
erro = np.abs(y_exata - y)

# Gráfico
plt.plot(t, y_exata, 'o-', label='Solução Exata')
plt.plot(t, y, 's--', label='Range Kutta')
plt.xlabel('t')
plt.ylabel('y(t)')
plt.legend()
plt.grid(True)
plt.show()

plt.plot(t, erro, 's--', label='Erro')
plt.show()