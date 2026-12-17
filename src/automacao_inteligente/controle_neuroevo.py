from collections import deque
import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import torch

try:
    from automacao_inteligente.model import MLP_control, TimeSeriesGRU
except ImportError:
    from model import MLP_control, TimeSeriesGRU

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

DEFAULT_SEQ_LEN = 70
DEFAULT_MODEL_DIR = Path(
    f"results/TimeSeriesGRU_{DEFAULT_SEQ_LEN}_Decoupled_ADAPTATIVO"
)

_SYSTEM_CONTEXT: dict | None = None


def load_system_models(
    results_dir: Path | str = DEFAULT_MODEL_DIR,
    seq_len: int = DEFAULT_SEQ_LEN,
    hidden_size: int = 32,
    num_layers: int = 1,
    dropout: float = 0.3,
    device: str | torch.device | None = None,
) -> dict:
    """Load the decoupled Flux & Level TimeSeriesGRU models, scalers, and tuned thresholds."""
    global _SYSTEM_CONTEXT

    results_path = Path(results_dir)
    if device is None:
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_device = torch.device(device)

    with open(results_path / "scalers.json", "r") as f:
        scalers = json.load(f)

    thresholds_path = results_path / "level_thresholds.json"
    if thresholds_path.exists():
        with open(thresholds_path, "r") as f:
            thr_dict = json.load(f)
        level_thresholds = np.array(
            [float(thr_dict.get(f"level_{i}", 0.5)) for i in range(1, 5)],
            dtype=np.float32,
        )
    else:
        level_thresholds = np.full(4, 0.5, dtype=np.float32)

    flux_model = TimeSeriesGRU(
        input_size=6,
        hidden_size=hidden_size,
        num_layers=num_layers,
        output_size=5,
        dropout=dropout,
        last_only=True,
    ).to(torch_device)
    flux_model.load_state_dict(
        torch.load(results_path / "best_flux_model.pth", map_location=torch_device)
    )
    flux_model.eval()

    level_model = TimeSeriesGRU(
        input_size=6,
        hidden_size=hidden_size,
        num_layers=num_layers,
        output_size=4,
        dropout=dropout,
        last_only=True,
    ).to(torch_device)
    level_model.load_state_dict(
        torch.load(results_path / "best_level_model.pth", map_location=torch_device)
    )
    level_model.eval()

    input_min = np.asarray(scalers["input_min"], dtype=np.float32)
    input_max = np.asarray(scalers["input_max"], dtype=np.float32)
    input_range = np.where(input_max > input_min, input_max - input_min, 1.0)

    flux_min = np.asarray(scalers["flux_min"], dtype=np.float32)
    flux_max = np.asarray(scalers["flux_max"], dtype=np.float32)
    flux_range = flux_max - flux_min

    default_dt = float(scalers.get("default_dt", 0.5))
    scaled_dt = float((default_dt - input_min[1]) / input_range[1])

    _SYSTEM_CONTEXT = {
        "flux_model": flux_model,
        "level_model": level_model,
        "seq_len": int(seq_len),
        "device": torch_device,
        "pump_min": float(input_min[0]),
        "pump_range": float(input_range[0]),
        "scaled_dt": scaled_dt,
        "flux_min": flux_min,
        "flux_range": flux_range,
        "level_thresholds": level_thresholds,
    }
    return _SYSTEM_CONTEXT


def system_step(
    action: Mapping[str, object],
    history: Sequence[Mapping[str, object]],
) -> dict[str, int | bool]:
    """
    Predict next state (flux1..4, level1..4) at t+1 using the trained decoupled
    TimeSeriesGRU models from the previous history steps and the current action.
    """
    ctx = _SYSTEM_CONTEXT
    if ctx is None:
        ctx = load_system_models()

    seq_len = ctx["seq_len"]
    pump_min = ctx["pump_min"]
    pump_range = ctx["pump_range"]
    scaled_dt = ctx["scaled_dt"]

    # Build a window of length seq_len: last (seq_len - 1) history steps + current action
    if seq_len > 1:
        past = list(history[-(seq_len - 1) :])
        if len(past) < seq_len - 1:
            pad_count = (seq_len - 1) - len(past)
            past = [zero_history_step() for _ in range(pad_count)] + past
        steps = past + [action]
    else:
        steps = [action]

    seq_array = np.empty((seq_len, 6), dtype=np.float32)
    for idx, step in enumerate(steps):
        pump_scaled = (float(step["pump_strength"]) - pump_min) / pump_range
        seq_array[idx, 0] = pump_scaled
        seq_array[idx, 1] = 1.0 if step["valve1"] else 0.0
        seq_array[idx, 2] = 1.0 if step["valve2"] else 0.0
        seq_array[idx, 3] = 1.0 if step["valve3"] else 0.0
        seq_array[idx, 4] = 1.0 if step["valve4"] else 0.0
        seq_array[idx, 5] = scaled_dt

    x_tensor = torch.from_numpy(seq_array).unsqueeze(0).to(ctx["device"])

    with torch.inference_mode():
        flux_scaled = ctx["flux_model"](x_tensor).squeeze(0).cpu().numpy()
        level_probs = torch.sigmoid(ctx["level_model"](x_tensor)).squeeze(0).cpu().numpy()

    flux_values = flux_scaled * ctx["flux_range"] + ctx["flux_min"]
    flux_values = np.clip(flux_values, 0.0, None)
    level_bools = level_probs >= ctx["level_thresholds"]

    next_state: dict[str, int | bool] = {}
    for i in range(1, 5):
        # Index 0 in flux_values is flux_main; indices 1..4 are flux_1..flux_4
        next_state[f"flux{i}"] = int(np.rint(flux_values[i]))
        next_state[f"level{i}"] = bool(level_bools[i - 1])

    return next_state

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
    
    pump_penalty_weight = 0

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

        gradient /= (2 * n * sigma)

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

    load_system_models(
        results_dir=DEFAULT_MODEL_DIR,
        seq_len=DEFAULT_SEQ_LEN,
        device=device,
    )

    max_flux = 13

    input_scales = {
        "pump_strength": 255,
        "flux1": max_flux,
        "flux2": max_flux,
        "flux3": max_flux,
        "flux4": max_flux,
    }

    horizon = 500
    generations = 50
    n = 20
    sigma = 0.5
    alpha = 0.05
    hidden_size = 30
    seed = 12345

    result = train_neuroevolution(
        system_step=system_step,
        k=DEFAULT_SEQ_LEN,
        horizon=horizon,
        generations=generations,
        n=n,
        sigma=sigma,
        alpha=alpha,
        hidden_size=hidden_size,
        input_scales=input_scales,
        seed=seed,
        device=device,
    )

    best_model = result["model"]

    save_dir = Path("results/neuroevolution")
    save_dir.mkdir(parents=True, exist_ok=True)
    model_path = save_dir / "best_control_model.pth"
    torch.save(best_model.state_dict(), model_path)

    summary_path = save_dir / "training_summary.json"
    summary = {
        "best_fitness": result["best_fitness"],
        "best_generation": result["best_generation"],
        "input_features": len(STATE_FEATURES),
        "output_features": OUTPUT_FEATURES,
        "hidden_size": hidden_size,
        "input_scales": input_scales,
        "system_model_dir": str(DEFAULT_MODEL_DIR),
        "seq_len": DEFAULT_SEQ_LEN,
        "horizon": horizon,
        "generations": generations,
        "n": n,
        "sigma": sigma,
        "alpha": alpha,
        "seed": seed,
        "history": result["history"],
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("Best fitness:", result["best_fitness"])
    print("Best generation:", result["best_generation"])
    print(f"Saved best model to {model_path}")
    print(f"Saved training summary to {summary_path}")
    return best_model


if __name__ == "__main__":
    main()