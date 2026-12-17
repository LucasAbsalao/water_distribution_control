from collections import deque
from typing import Callable, Mapping, Sequence
from model import MLP_control, TimeSeriesGRU

import numpy as np
import torch

# isso daqui ta bem rushado pra falar a real, temo que ajustar o mais rapido que der 
# arquitetura ta em architecture.md por enquanto

STATE_FEATURES = [
    "flux1", "flux2", "flux3", "flux4",
    "level1", "level2", "level3", "level4",
]

CONTROL_NAMES = [
    "pump_strength",
    "valve1", "valve2", "valve3", "valve4",
]

HISTORY_FEATURES = CONTROL_NAMES + STATE_FEATURES
OUTPUT_FEATURES = 5

def system_step():
    NotImplemented
    # deveria usar o modelo de identificação p/ retornar os valores previstos para o proximo time step como um dict do python usando os k time steps anteriores
    # ideia: carregar o modelo como constante global e usar aqui

def get_flat_parameters(model):
    return torch.cat([p.detach().reshape(-1).cpu()for p in model.parameters()]).numpy().astype(np.float64)

@torch.no_grad()
def set_flat_parameters_(model, theta):
    offset = 0

    for parameter in model.parameters():
        numel = parameter.numel()

        values = torch.as_tensor(theta[offset:offset + numel],dtype=parameter.dtype,device=parameter.device).reshape_as(parameter)

        parameter.copy_(values)
        offset += numel

    if offset != len(theta):
        raise ValueError("Parameter vector has an incorrect size.")

def zero_history_step():
    step = {"pump_strength": 0}

    for i in range(1, 5):
        step[f"valve{i}"] = False
        step[f"flux{i}"] = 0
        step[f"level{i}"] = False

    return step

def state_to_input(state, input_scales):

    values = []
    for name in STATE_FEATURES:

        scale = float(input_scales.get(name, 1.0))
        if scale <= 0:
            raise ValueError(f"Invalid input scale for {name}.")

        values.append(float(state[name]) / scale)

    return np.asarray(values, dtype=np.float32)

def decode_action(raw_output, max_pump_strength):

    raw_output = np.asarray(raw_output).reshape(-1)

    if len(raw_output) != OUTPUT_FEATURES:
        raise ValueError("The MLP must have exactly five outputs.")

    pump_probability = 1.0 / (1.0 + np.exp(-np.clip(raw_output[0], -60, 60)))

    pump_strength = int(np.rint(pump_probability * max_pump_strength))

    valves = [bool(value >= 0.0) for value in raw_output[1:]]

    action = {"pump_strength": pump_strength}

    for i, valve in enumerate(valves, start=1):
        action[f"valve{i}"] = valve

    return action

def evaluate_policy(
    model,
    system_step: Callable,
    k: int,
    horizon: int,
    input_scales: Mapping[str, float],
    device: torch.device,
):
    """
    Fitness = soma 1 por balde cheio num timestep, subtrai % da bomba ativada por timestep
    """

    max_pump_strength = int(input_scales["pump_strength"])

    history = deque([zero_history_step() for _ in range(k)],maxlen=k)

    total_fitness = 0
    
    pump_penalty_weight = (1/max_pump_strength)

    for _ in range(horizon):

        current_state = history[-1]

        x = state_to_input(current_state,input_scales)

        x_tensor = torch.as_tensor(x,dtype=torch.float32,device=device).unsqueeze(0)

        with torch.inference_mode():
            raw_output = model(x_tensor).squeeze(0).cpu().numpy()

        action = decode_action(raw_output,max_pump_strength)

        next_state = system_step(action,[dict(step) for step in history])

        normalized_state = {}

        for i in range(1, 5):
            normalized_state[f"flux{i}"] = int(round(float(next_state[f"flux{i}"])))
            normalized_state[f"level{i}"] = bool(next_state[f"level{i}"])

        new_history_step = {**action,**normalized_state}

        history.append(new_history_step)

        total_fitness += sum(int(normalized_state[f"level{i}"]) for i in range(1, 5)) - pump_penalty_weight * action["pump_strength"]

    return float(total_fitness)

def train_neuroevolution(
    system_step: Callable,
    k: int,
    horizon: int = 200,
    generations: int = 100,
    n: int = 20,
    sigma: float = 0.1,
    alpha: float = 0.05,
    hidden_size: int = 30,
    input_scales: Mapping[str, float] | None = None,
    seed: int = 42,
    device: str = "cpu",
):

    if k < 1 or n < 1:
        raise ValueError("k and n must be >= 1.")

    if sigma <= 0:
        raise ValueError("sigma must be > 0.")

    if generations < 1 or horizon < 1:
        raise ValueError("generations and horizon must be >= 1.")

    if input_scales is None:
        raise ValueError("input_scales must be provided.")

    if "pump_strength" not in input_scales:
        raise ValueError(
            "input_scales must contain the maximum pump_strength."
        )

    max_pump_strength = input_scales["pump_strength"]

    if (
        max_pump_strength < 0
        or int(max_pump_strength) != max_pump_strength
    ):
        raise ValueError(
            "input_scales['pump_strength'] must be a non-negative integer."
        )

    max_pump_strength = int(max_pump_strength)

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    device = torch.device(device)
    
    input_features = len(STATE_FEATURES)

    model = MLP_control(
        input_features=input_features,
        output_features=OUTPUT_FEATURES,
        hidden_size=hidden_size,
    ).to(device)

    model.eval()

    theta = get_flat_parameters(model)
    parameter_count = len(theta)

    best_theta = theta.copy()
    best_fitness = -np.inf
    best_generation = None

    training_history = []

    for generation in range(generations):

        noise = rng.standard_normal(
            size=(n, parameter_count)
        )

        epsilon_population = np.concatenate(
            [noise, -noise],
            axis=0,
        )

        fitness = np.zeros(2 * n, dtype=np.float64)

        for j, epsilon in enumerate(epsilon_population):

            theta_candidate = theta + sigma * epsilon

            set_flat_parameters_(
                model,
                theta_candidate,
            )

            fitness[j] = evaluate_policy(
                model=model,
                system_step=system_step,
                k=k,
                horizon=horizon,
                input_scales=input_scales,
                device=device,
            )

            if fitness[j] > best_fitness:

                best_fitness = fitness[j]
                best_theta = theta_candidate.copy()
                best_generation = generation + 1

        sorted_indices = np.argsort(-fitness,kind="stable",)

        ranks = np.empty(2*n, dtype=np.int64)

        ranks[sorted_indices] = np.arange(1,2*n + 1,)

        utilities = np.maximum(0.0,np.log(n + 1.0) - np.log(ranks),)

        utilities /= utilities.sum()

        gradient = np.sum(utilities[:, None] * epsilon_population,axis=0,)

        gradient /= (n * sigma)

        theta += alpha * gradient

        set_flat_parameters_(model,theta)

        statistics = {
            "generation": generation + 1,
            "mean_fitness": float(np.mean(fitness)),
            "generation_best": float(np.max(fitness)),
            "best_fitness": float(best_fitness),
        }

        training_history.append(statistics)

        print(
            f"Generation {generation + 1:03d}/{generations} | "
            f"Mean: {np.mean(fitness):.2f} | "
            f"Best: {np.max(fitness):.2f} | "
            f"Overall: {best_fitness:.2f}"
        )

    set_flat_parameters_(model,best_theta)

    model.eval()

    return {
        "model": model,
        "best_fitness": float(best_fitness),
        "best_generation": best_generation,
        "history": training_history
    }
    
def main():
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    max_flux = 20
    
    input_scales = {
        "pump_strength": 255,
        "flux1": max_flux,
        "flux2": max_flux,
        "flux3": max_flux,
        "flux4": max_flux,
    }

    result = train_neuroevolution(
        system_step=system_step,
        k=1,
        horizon=300,
        generations=100,
        n=20,
        sigma=0.1,
        alpha=0.05,
        max_pump_strength=255,
        hidden_size=30,
        input_scales=input_scales,
        seed=12345,
        device=device
    )

    best_model = result["model"]

    print("Best fitness:", result["best_fitness"])
    print("Best generation:", result["best_generation"])