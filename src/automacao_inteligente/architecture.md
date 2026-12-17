it uses a simulated system obtained by sytem identification represented as a function system() that receives the control values (pump_strength, valve1, (...), valve4) and state values (flux1, (...), flux 4, level1, (...), level 4) at time step t from the last t-1, (...), t-k states (k is an hyperparameter)

flux and pump_strength are integers and valve and flux are booleans

the structure are 4 receiving tanks and a central reservoir that sends water to the 4 tanks with a pump, each valve opens/blocks a tank, the water is recycled to the main reservoir later

the system returns the state values at time step t+1, the control system should decide what the control values should be at time step t+1 using that knowledge

currently, the neuroevolution follows these steps:
- creates a starting network from the class MLP_control (a pytorch nn.Module) with weights theta that receives parameters (input_features, output_features, hidden_size), use the default hidden_size value of 30
- implements a gaussian mutation with mirrored sampling that adds sigma * normal(0, 1) noise to create a 2n population of mutated networks F_1 through F_2n
- evalutes the mutated networks on the simulated system (it considers a zero state as its starting point)
- the evaluation metric is the summed up maximum amount of time a tank stays at level == 1 for all tanks, so a good solution maximize the uptime of tanks being full
- updates the parameters of the neural networks using the rules theta_i+1 = theta_i + \frac{\alpha}{2n sigma} \times \sum_{j=1}{2n} f(F_j) epsilon_j where f(F_j) = \frac{max(0, log(n+1)-log(rank_j))}{\sum_{l=1}{2n}max(0,log(n+1)-log(rank_l)}, where alpha is a fixed learning rate for the ES algorithm (using 0.05 as a base value)
- uses elitism to always save the best network ever found but doesn't use that network during the evolution process