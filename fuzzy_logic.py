import numpy as np
import matplotlib.pyplot as plt
import skfuzzy as fuzz
from skfuzzy import control as ctrl

size = ctrl.Antecedent(np.arange(0, 11, 1), 'size')
behavior = ctrl.Antecedent(np.arange(0, 11, 1), 'behavior')
environment = ctrl.Antecedent(np.arange(0, 11, 1), 'environment')
danger = ctrl.Consequent(np.arange(0, 11, 1), 'danger')

size['small'] = fuzz.trimf(size.universe, [0, 0, 5])
size['medium'] = fuzz.trimf(size.universe, [3, 5, 7])
size['large'] = fuzz.trimf(size.universe, [5, 10, 10])

behavior['poor'] = fuzz.trimf(behavior.universe, [0, 0, 5])
behavior['average'] = fuzz.trimf(behavior.universe, [3, 5, 7])
behavior['good'] = fuzz.trimf(behavior.universe, [5, 10, 10])

environment['poor'] = fuzz.trimf(environment.universe, [0, 0, 5])
environment['average'] = fuzz.trimf(environment.universe, [3, 5, 7])
environment['good'] = fuzz.trimf(environment.universe, [5, 10, 10])

danger['low'] = fuzz.trimf(danger.universe, [0, 0, 5])
danger['medium'] = fuzz.trimf(danger.universe, [2, 5, 8])
danger['high'] = fuzz.trimf(danger.universe, [5, 10, 10])

rule1 = ctrl.Rule(size['large'] & behavior['poor'] & environment['good'], danger['high'])
rule2 = ctrl.Rule(size['medium'] & behavior['average'] & environment['average'], danger['medium'])
rule3 = ctrl.Rule(size['small'] & behavior['good'] & environment['poor'], danger['low'])

danger_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
danger_sim = ctrl.ControlSystemSimulation(danger_ctrl)

animal_attributes = {
    "Bear":     {"size": 7, "behavior": 3, "environment": 6},
    "Elephant": {"size": 8, "behavior": 2, "environment": 7},
    "Dog":      {"size": 6, "behavior": 4, "environment": 5},
    "Lions":    {"size": 7, "behavior": 3, "environment": 6},
    "Cow":      {"size": 5, "behavior": 5, "environment": 5},
    "Donkey":   {"size": 6, "behavior": 5, "environment": 4},
    "Horse":    {"size": 5, "behavior": 6, "environment": 5},
    "Cat":      {"size": 2, "behavior": 7, "environment": 3},
    "Chicken":  {"size": 3, "behavior": 8, "environment": 2},
    "Frog":     {"size": 1, "behavior": 6, "environment": 4},
    "Monkey":   {"size": 3, "behavior": 7, "environment": 3},
    "Sheep":    {"size": 2, "behavior": 7, "environment": 4},
}



def analyze_with_fuzzy(predicted_animal):
    attr = animal_attributes.get(predicted_animal)
    if not attr:
        print("No fuzzy data for this animal.")
        return

    danger_sim.input['size'] = attr['size']
    danger_sim.input['behavior'] = attr['behavior']
    danger_sim.input['environment'] = attr['environment']
    danger_sim.compute()
    
    print(f"Animal: {predicted_animal}")
    print(f"Danger Level: {danger_sim.output['danger']:.2f}")

    plt.close('all')
    danger.view(sim=danger_sim)

