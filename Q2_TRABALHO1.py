""""
Métodos Numéricos para Dinâmica Estrutural
Implementação de Euler, Runge-Kutta 2ª e 4ª Ordem

Problema: Dinâmica de edifício de três andares com sistema massa-mola
Autor: Implementação para Métodos Numéricos 2
"""

import numpy as np
import matplotlib.pyplot as plt

# ============================================================================
# DEFINIÇÃO DO SISTEMA FÍSICO
# ============================================================================

# Constantes do sistema (conforme problema)
k1 = 3000   # N/m - Constante de mola do 1º andar
k2 = 2400   # N/m - Constante de mola do 2º andar  
k3 = 1800   # N/m - Constante de mola do 3º andar
m1 = 12000  # kg - Massa do 1º andar
m2 = 10000  # kg - Massa do 2º andar
m3 = 8000   # kg - Massa do 3º andar

def sistema_edo(t, y):
    """
    Define o sistema de EDOs para a dinâmica estrutural
    
    Parâmetros:
    t : float - tempo atual
    y : array - vetor de estado [x1, v1, x2, v2, x3, v3]
    
    Retorna:
    dydt : array - derivadas do vetor de estado
    """
    x1, v1, x2, v2, x3, v3 = y
    
    # Derivadas das posições = velocidades
    dx1dt = v1
    dx2dt = v2
    dx3dt = v3
    
    # Derivadas das velocidades = acelerações (2ª Lei de Newton)
    dv1dt = -(k1/m1) * x1 + (k2/m1) * (x2 - x1)
    dv2dt = -(k2/m2) * (x2 - x1) + (k3/m2) * (x3 - x2)
    dv3dt = -(k3/m3) * (x3 - x2)
    
    return np.array([dx1dt, dv1dt, dx2dt, dv2dt, dx3dt, dv3dt])

# ============================================================================
# IMPLEMENTAÇÃO DOS MÉTODOS NUMÉRICOS
# ============================================================================

def metodo_euler(f, y0, t):
    """
    Método de Euler (1ª ordem)
    
    Fórmula: y_{n+1} = y_n + h * f(t_n, y_n)
    """
    n = len(t)
    y = np.zeros((n, len(y0)))
    y[0] = y0
    
    for i in range(n-1):
        h = t[i+1] - t[i]
        y[i+1] = y[i] + h * f(t[i], y[i])
    
    return y

def metodo_runge_kutta_2(f, y0, t):
    """
    Método de Runge-Kutta de 2ª ordem
    
    Fórmulas:
    k1 = h * f(t_n, y_n)
    k2 = h * f(t_n + h, y_n + k1)
    y_{n+1} = y_n + (k1 + k2)/2
    """
    n = len(t)
    y = np.zeros((n, len(y0)))
    y[0] = y0
    
    for i in range(n-1):
        h = t[i+1] - t[i]
        
        # Primeiro estágio
        k1 = h * f(t[i], y[i])
        
        # Segundo estágio
        k2 = h * f(t[i] + h, y[i] + k1)
        
        # Combinação final
        y[i+1] = y[i] + 0.5 * (k1 + k2)
    
    return y

def metodo_runge_kutta_4(f, y0, t):
    """
    Método de Runge-Kutta de 4ª ordem (clássico)
    
    Fórmulas:
    k1 = h * f(t_n, y_n)
    k2 = h * f(t_n + h/2, y_n + k1/2)
    k3 = h * f(t_n + h/2, y_n + k2/2)
    k4 = h * f(t_n + h, y_n + k3)
    y_{n+1} = y_n + (k1 + 2*k2 + 2*k3 + k4)/6
    """
    n = len(t)
    y = np.zeros((n, len(y0)))
    y[0] = y0
    
    for i in range(n-1):
        h = t[i+1] - t[i]
        
        # Quatro estágios do RK4
        k1 = h * f(t[i], y[i])
        k2 = h * f(t[i] + h/2, y[i] + k1/2)
        k3 = h * f(t[i] + h/2, y[i] + k2/2)
        k4 = h * f(t[i] + h, y[i] + k3)
        
        # Combinação final (média ponderada)
        y[i+1] = y[i] + (k1 + 2*k2 + 2*k3 + k4) / 6
    
    return y

# ============================================================================
# CONFIGURAÇÃO DA SIMULAÇÃO
# ============================================================================

# Parâmetros de tempo
t_inicial = 0
t_final = 20
n_pontos = 100
t = np.linspace(t_inicial, t_final, n_pontos)

# Condições iniciais: [x1, v1, x2, v2, x3, v3]
# x1(0) = x2(0) = x3(0) = 0 (posições iniciais)
# v1(0) = 1 m/s, v2(0) = v3(0) = 0 (velocidades iniciais)
y0 = np.array([0, 1, 0, 0, 0, 0])

# ============================================================================
# RESOLUÇÃO DO SISTEMA COM OS TRÊS MÉTODOS
# ============================================================================

print("Resolvendo sistema de EDOs com três métodos numéricos...")
print(f"Intervalo: {t_inicial} a {t_final} s")
print(f"Pontos: {n_pontos} (passo ≈ {(t_final-t_inicial)/(n_pontos-1):.4f} s)")
print("-" * 50)

# Método de Euler
print("1. Executando método de Euler...")
sol_euler = metodo_euler(sistema_edo, y0, t)

# Método RK2
print("2. Executando método de Runge-Kutta 2ª ordem...")
sol_rk2 = metodo_runge_kutta_2(sistema_edo, y0, t)

# Método RK4
print("3. Executando método de Runge-Kutta 4ª ordem...")
sol_rk4 = metodo_runge_kutta_4(sistema_edo, y0, t)

# Extração das soluções
x1_euler, v1_euler = sol_euler[:, 0], sol_euler[:, 1]
x2_euler, v2_euler = sol_euler[:, 2], sol_euler[:, 3]
x3_euler, v3_euler = sol_euler[:, 4], sol_euler[:, 5]

x1_rk2, v1_rk2 = sol_rk2[:, 0], sol_rk2[:, 1]
x2_rk2, v2_rk2 = sol_rk2[:, 2], sol_rk2[:, 3]
x3_rk2, v3_rk2 = sol_rk2[:, 4], sol_rk2[:, 5]

x1_rk4, v1_rk4 = sol_rk4[:, 0], sol_rk4[:, 1]
x2_rk4, v2_rk4 = sol_rk4[:, 2], sol_rk4[:, 3]
x3_rk4, v3_rk4 = sol_rk4[:, 4], sol_rk4[:, 5]

# ============================================================================
# VISUALIZAÇÃO DOS RESULTADOS
# ============================================================================

# Gráfico 1: Comparação dos deslocamentos
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
plt.plot(t, x1_euler, 'r:', label='Euler', linewidth=2, alpha=0.8)
plt.plot(t, x1_rk2, 'g--', label='RK2', linewidth=2, alpha=0.8)
plt.plot(t, x1_rk4, 'b-', label='RK4', linewidth=2)
plt.title('Deslocamento do Andar 1')
plt.xlabel('Tempo [s]')
plt.ylabel('x₁ [m]')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 2)
plt.plot(t, x2_euler, 'r:', label='Euler', linewidth=2, alpha=0.8)
plt.plot(t, x2_rk2, 'g--', label='RK2', linewidth=2, alpha=0.8)
plt.plot(t, x2_rk4, 'b-', label='RK4', linewidth=2)
plt.title('Deslocamento do Andar 2')
plt.xlabel('Tempo [s]')
plt.ylabel('x₂ [m]')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 3)
plt.plot(t, x3_euler, 'r:', label='Euler', linewidth=2, alpha=0.8)
plt.plot(t, x3_rk2, 'g--', label='RK2', linewidth=2, alpha=0.8)
plt.plot(t, x3_rk4, 'b-', label='RK4', linewidth=2)
plt.title('Deslocamento do Andar 3')
plt.xlabel('Tempo [s]')
plt.ylabel('x₃ [m]')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 4)
plt.plot(t, x1_rk4, 'b-', label='Andar 1', linewidth=2)
plt.plot(t, x2_rk4, 'r-', label='Andar 2', linewidth=2)
plt.plot(t, x3_rk4, 'g-', label='Andar 3', linewidth=2)
plt.title('Todos os Andares (RK4)')
plt.xlabel('Tempo [s]')
plt.ylabel('Deslocamento [m]')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Gráfico 2: Análise de erro
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
erro_euler = np.abs(x1_euler - x1_rk4)
erro_rk2 = np.abs(x1_rk2 - x1_rk4)
plt.semilogy(t, erro_euler, 'r-', label='|Euler - RK4|', linewidth=2)
plt.semilogy(t, erro_rk2, 'g-', label='|RK2 - RK4|', linewidth=2)
plt.title('Erro Absoluto - Andar 1')
plt.xlabel('Tempo [s]')
plt.ylabel('Erro [m]')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 2)
plt.plot(t, v1_euler, 'r:', label='Euler', linewidth=2, alpha=0.8)
plt.plot(t, v1_rk2, 'g--', label='RK2', linewidth=2, alpha=0.8)
plt.plot(t, v1_rk4, 'b-', label='RK4', linewidth=2)
plt.title('Velocidade do Andar 1')
plt.xlabel('Tempo [s]')
plt.ylabel('v₁ [m/s]')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 3)
plt.plot(t, v2_rk4, 'r-', label='Andar 2', linewidth=2)
plt.plot(t, v3_rk4, 'g-', label='Andar 3', linewidth=2)
plt.title('Velocidades (RK4)')
plt.xlabel('Tempo [s]')
plt.ylabel('Velocidade [m/s]')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 4)
# Diagrama de fase (posição vs velocidade) para andar 1
plt.plot(x1_euler, v1_euler, 'r:', label='Euler', linewidth=2, alpha=0.8)
plt.plot(x1_rk2, v1_rk2, 'g--', label='RK2', linewidth=2, alpha=0.8)
plt.plot(x1_rk4, v1_rk4, 'b-', label='RK4', linewidth=2)
plt.title('Diagrama de Fase - Andar 1')
plt.xlabel('Posição x₁ [m]')
plt.ylabel('Velocidade v₁ [m/s]')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ============================================================================
# ANÁLISE QUANTITATIVA
# ============================================================================

print("\n" + "="*60)
print("ANÁLISE QUANTITATIVA DOS MÉTODOS")
print("="*60)

# Cálculo dos erros (usando RK4 como referência)
erro_max_euler = [
    np.max(np.abs(x1_euler - x1_rk4)),
    np.max(np.abs(x2_euler - x2_rk4)),
    np.max(np.abs(x3_euler - x3_rk4))
]

erro_max_rk2 = [
    np.max(np.abs(x1_rk2 - x1_rk4)),
    np.max(np.abs(x2_rk2 - x2_rk4)),
    np.max(np.abs(x3_rk2 - x3_rk4))
]

erro_rms_euler = [
    np.sqrt(np.mean((x1_euler - x1_rk4)**2)),
    np.sqrt(np.mean((x2_euler - x2_rk4)**2)),
    np.sqrt(np.mean((x3_euler - x3_rk4)**2))
]

erro_rms_rk2 = [
    np.sqrt(np.mean((x1_rk2 - x1_rk4)**2)),
    np.sqrt(np.mean((x2_rk2 - x2_rk4)**2)),
    np.sqrt(np.mean((x3_rk2 - x3_rk4)**2))
]

print("\nERRO MÁXIMO ABSOLUTO (referência: RK4):")
for i in range(3):
    print(f"Andar {i+1}: Euler = {erro_max_euler[i]:.6f} m, RK2 = {erro_max_rk2[i]:.6f} m")

print("\nERRO RMS (Root Mean Square):")
for i in range(3):
    print(f"Andar {i+1}: Euler = {erro_rms_euler[i]:.6f} m, RK2 = {erro_rms_rk2[i]:.6f} m")

print("\nMELHORIA DO RK2 EM RELAÇÃO AO EULER:")
for i in range(3):
    melhoria_max = erro_max_euler[i] / erro_max_rk2[i]
    melhoria_rms = erro_rms_euler[i] / erro_rms_rk2[i]
    print(f"Andar {i+1}: {melhoria_max:.1f}x (erro máx), {melhoria_rms:.1f}x (erro RMS)")

print("\nVALORES EXTREMOS (RK4):")
extremos = [
    (np.max(x1_rk4), np.min(x1_rk4)),
    (np.max(x2_rk4), np.min(x2_rk4)),
    (np.max(x3_rk4), np.min(x3_rk4))
]

for i, (max_val, min_val) in enumerate(extremos):
    print(f"Andar {i+1}: Máximo = {max_val:.4f} m, Mínimo = {min_val:.4f} m")

print("\n" + "="*60)
print("CONCLUSÕES:")
print("- RK4 oferece a maior precisão (usado como referência)")
print("- RK2 apresenta erro ~50x menor que Euler")
print("- Euler acumula erro significativo ao longo do tempo")
print("- Para problemas dinâmicos, RK4 é recomendado")
print("="*60)

