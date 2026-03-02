# PSO (Particle Swarm Optimization) en Python — Minimización de Rastrigin

Este repositorio contiene una implementación **didáctica y funcional** del algoritmo bioinspirado **PSO (Particle Swarm Optimization)** para resolver un problema de **optimización continua**: minimizar la función **Rastrigin** (benchmark multimodal con muchos mínimos locales).

---

## 📌 ¿Qué es PSO?

PSO está inspirado en la **inteligencia colectiva** observada en la naturaleza (bandadas de aves / cardúmenes).  
Un conjunto de agentes llamados **partículas** exploran el espacio de búsqueda. Cada partícula ajusta su movimiento usando:

- **Memoria individual**: su mejor posición encontrada (**pbest**).
- **Información social**: la mejor posición encontrada por el enjambre (**gbest**).

Actualizaciones típicas:

- **Velocidad**: `v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x)`
- **Posición**: `x = x + v`

---

## 🎯 Función objetivo (Rastrigin)

Se minimiza:

\[
f(x)=10n + \sum_{i=1}^{n}\left[x_i^2 - 10\cos(2\pi x_i)\right]
\]

Con dominio (restricción):

- `x_i ∈ [-5.12, 5.12]`

El mínimo global está en `x = 0` con `f(x) = 0`.

---

## ✅ Requisitos

- Python 3.9+ (recomendado)
- Paquetes:
  - `numpy`
  - `matplotlib`

Instalación:

```bash
pip install numpy matplotlib
```

---

## ▶️ Cómo ejecutar

Guarda el script como, por ejemplo:

- `pso_rastrigin.py`

y ejecútalo:

```bash
python pso_rastrigin.py
```

Al ejecutar, el programa:

1. Inicializa partículas (posiciones y velocidades).
2. Ejecuta PSO hasta cumplir el criterio de parada.
3. Imprime la mejor solución encontrada.
4. Grafica:
   - Convergencia del mejor fitness por iteración
   - (si `dim=2`) un mapa de contornos y la distribución final de partículas

---

## 📤 Salida esperada

En consola verás algo como:

```txt
[Parada temprana] Sin mejora significativa en 30 iteraciones.

===== RESULTADOS =====
Iteraciones ejecutadas: 95
Mejor solución (posición): [ ... ]
Valor óptimo alcanzado (fitness): ...
```

Y se abrirán una o dos ventanas con gráficos (según `dim`).

---

## ⚙️ Parámetros principales (y qué significan)

Dentro de `pso_minimize(...)` puedes ajustar:

- `dim` : dimensionalidad del problema (2 para visualizar, 10/30 para pruebas más “metaheurísticas”)
- `bounds` : límites inferiores/superiores de las variables
- `num_particles` : tamaño del enjambre
- `max_iter` : máximo de iteraciones
- `w` : peso de inercia (exploración/explotación)
- `c1` : componente cognitivo (tendencia a regresar a su mejor personal)
- `c2` : componente social (tendencia a seguir al mejor global)
- `vmax_ratio` : límite de velocidad relativo al rango del dominio
- `tol` + `patience` : parada temprana si ya no hay mejoras significativas
- `seed` : semilla para reproducibilidad

Ejemplo de configuración (la incluida en el script):

```python
result = pso_minimize(
    objective_fn=rastrigin,
    dim=2,
    bounds=(-5.12, 5.12),
    num_particles=30,
    max_iter=200,
    w=0.72,
    c1=1.49,
    c2=1.49,
    vmax_ratio=0.2,
    tol=1e-6,
    patience=30,
    seed=42,
)
```

---

## 🧱 Estructura del código (funciones)

- `rastrigin(x)`: calcula el fitness a minimizar.
- `pso_minimize(...)`: ejecuta PSO y retorna un diccionario con:
  - `best_position`
  - `best_fitness`
  - `iterations`
  - `history` (mejor fitness por iteración)
  - `final_positions`
- `plot_results(result, ...)`: grafica convergencia y (si aplica) contornos 2D.

---

## 🔁 Ideas de extensión (opcional)

- Cambiar la función objetivo (p. ej., Sphere, Rosenbrock, Ackley).
- Aumentar `dim` (10, 30) y evaluar el desempeño.
- Agregar **restricciones adicionales** (penalización o reparación).
- Implementar **inercia adaptativa** o **factor de constricción**.
- Comparar PSO con ACO/GA/ABC sobre el mismo benchmark.

---

## 📄 Licencia

Uso académico / educativo (puedes adaptarlo libremente para tus entregas).
