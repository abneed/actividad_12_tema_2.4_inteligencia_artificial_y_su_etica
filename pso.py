import numpy as np
import matplotlib.pyplot as plt

def rastrigin(x: np.ndarray) -> float:
	"""
	Función objetivo (minimización).
	x: vector de dimensión n
	"""
	n = x.size
	return 10 * n + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))


def pso_minimize(
	objective_fn,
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
):
	"""
	PSO para minimización.

	- Representación del problema:
			- Variables: x ∈ R^dim
			- Restricciones: bounds[0] <= x_i <= bounds[1]
			- Función objetivo: objective_fn(x)

	- Inicialización:
			- Posiciones aleatorias uniformes dentro de bounds
			- Velocidades aleatorias pequeñas

	- Operadores:
			- Actualización de velocidad:
					v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x)
			- Actualización de posición:
					x = x + v
			- Manejo de límites:
					recorte (clamp) de posición y velocidad

	- Criterio de parada:
			- max_iter
			- o mejora menor a tol por "patience" iteraciones
	"""
	rng = np.random.default_rng(seed)
	low, high = bounds

	# Inicialización del enjambre
	positions = rng.uniform(low, high, size=(num_particles, dim))
	span = high - low
	vmax = vmax_ratio * span
	velocities = rng.uniform(-vmax, vmax, size=(num_particles, dim))

	# Evaluación inicial
	fitness = np.array([objective_fn(p) for p in positions])
	pbest_positions = positions.copy()
	pbest_fitness = fitness.copy()

	gbest_idx = np.argmin(pbest_fitness)
	gbest_position = pbest_positions[gbest_idx].copy()
	gbest_fitness = pbest_fitness[gbest_idx]

	best_history = [gbest_fitness]
	no_improve_count = 0

	for it in range(1, max_iter + 1):
		# Coeficientes aleatorios
		r1 = rng.random(size=(num_particles, dim))
		r2 = rng.random(size=(num_particles, dim))

		# Actualización de velocidad
		velocities = (
			w * velocities
			+ c1 * r1 * (pbest_positions - positions)
			+ c2 * r2 * (gbest_position - positions)
		)

		# Limitar velocidad
		velocities = np.clip(velocities, -vmax, vmax)

		# Actualización de posición
		positions = positions + velocities

		# Limitar posición a bounds
		positions = np.clip(positions, low, high)

		# Evaluar
		fitness = np.array([objective_fn(p) for p in positions])

		# Actualizar pbest
		improved = fitness < pbest_fitness
		pbest_positions[improved] = positions[improved]
		pbest_fitness[improved] = fitness[improved]

		# Actualizar gbest
		current_best_idx = np.argmin(pbest_fitness)
		current_best_val = pbest_fitness[current_best_idx]

		if current_best_val + tol < gbest_fitness:
			gbest_fitness = current_best_val
			gbest_position = pbest_positions[current_best_idx].copy()
			no_improve_count = 0
		else:
			no_improve_count += 1

		best_history.append(gbest_fitness)

		# Parada temprana
		if no_improve_count >= patience:
			print(f"[Parada temprana] Sin mejora significativa en {patience} iteraciones.")
			break

	result = {
		"best_position": gbest_position,
		"best_fitness": float(gbest_fitness),
		"iterations": it,
		"history": np.array(best_history),
		"final_positions": positions,
	}
	return result


def plot_results(result, objective_name="Rastrigin", bounds=(-5.12, 5.12)):
	history = result["history"]

	# Gráfico de convergencia
	plt.figure()
	plt.plot(history)
	plt.xlabel("Iteración")
	plt.ylabel("Mejor valor (fitness)")
	plt.title(f"Convergencia PSO - {objective_name}")
	plt.grid(True)
	plt.show()

	# Visualización 2D (si aplica)
	best_pos = result["best_position"]
	dim = best_pos.size
	if dim == 2:
		low, high = bounds
		xs = np.linspace(low, high, 200)
		ys = np.linspace(low, high, 200)
		X, Y = np.meshgrid(xs, ys)
		Z = 10 * 2 + (X**2 - 10*np.cos(2*np.pi*X)) + (Y**2 - 10*np.cos(2*np.pi*Y))

		plt.figure()
		plt.contourf(X, Y, Z, levels=40)
		final_pos = result["final_positions"]
		plt.scatter(final_pos[:, 0], final_pos[:, 1], marker="o", label="Partículas (final)")
		plt.scatter([best_pos[0]], [best_pos[1]], marker="*", s=200, label="Mejor global")
		plt.xlabel("x1")
		plt.ylabel("x2")
		plt.title(f"PSO - Distribución final (2D) - {objective_name}")
		plt.legend()
		plt.show()


if __name__ == "__main__":
	# Ejecutar PSO sobre Rastrigin 2D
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

	print("\n===== RESULTADOS =====")
	print(f"Iteraciones ejecutadas: {result['iterations']}")
	print(f"Mejor solución (posición): {result['best_position']}")
	print(f"Valor óptimo alcanzado (fitness): {result['best_fitness']:.10f}")

	plot_results(result, objective_name="Rastrigin", bounds=(-5.12, 5.12))