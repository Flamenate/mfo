import sys
import os

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(base_dir)


from optimizer import run

optimizer = ["MFO"]

# Select benchmark function"
# "F1","F2","F3","F4","F5","F6","F7","F8","F9","F10","F11","F12","F13","F14","F15","F16","F17","F18","F19","F20","F21","F22","F23","F24"
# "ackley", "rosenbrock", "rastrigin", "griewank"
objectivefunc = ["F1", "F2", "F3", "F4", "ackley", "rosenbrock", "rastrigin", "griewank"]

# Select number of repetitions for each experiment.
# To obtain meaningful statistical results, usually 30 independent runs are executed for each algorithm.
NumOfRuns = 30

# Select general parameters for all optimizers (population size, number of iterations) ....
params = {"PopulationSize": 30, "Iterations": 100}

# Choose whether to Export the results in different formats
export_flags = {
    "Export_convergence": True,
}

run(optimizer, objectivefunc, NumOfRuns, params, export_flags)
