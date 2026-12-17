import csv
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import product
import json
import os
from pathlib import Path
import random
import socket
import struct
import threading
import time

import torch

from automacao_inteligente.controle_neuroevo import (
    OUTPUT_FEATURES,
    STATE_FEATURES,
    decode_action,
    state_to_input,
)
from automacao_inteligente.model import MLP_control

NEUROEVO_MODEL_DIR = Path("results/neuroevolution")
NEUROEVO_MODEL_PATH = NEUROEVO_MODEL_DIR / "best_control_model.pth"
NEUROEVO_SUMMARY_PATH = NEUROEVO_MODEL_DIR / "training_summary.json"

ESP_HOST_AP = "192.168.4.1"
ESP_HOST_STA = "10.37.158.16"

ESP_HOST = ESP_HOST_AP
ESP_PORT = 3333
WEB_HOST = "127.0.0.1"
WEB_PORT = 8000
CSV_DIR = Path("logs")
STANDARD_TEST_DIR = CSV_DIR / "teste_padrao"
STANDARD_TEST_CSV = STANDARD_TEST_DIR / "teste_padrao.csv"
RANDOM_TEST_DIR = CSV_DIR / "teste_randomico"

PUMP_LEVELS = (130, 180, 220, 255)
SAMPLES_PER_TEST = 30          # 30 leituras x 500 ms = 15 segundos
LEVEL_MAX_HIGH_SECONDS = 10.0  # Safeguard (apenas nos testes): desliga válvula após nível alto por 10s

DEVICE_NAMES = [
    "water_pump",
    "valve_1",
    "valve_2",
    "valve_3",
    "valve_4",
    "flux_main",
    "flux_1",
    "flux_2",
    "flux_3",
    "flux_4",
    "level_main",
    "level_1",
    "level_2",
    "level_3",
    "level_4",
]

ACTUATORS = {
    "water_pump": 0,
    "valve_1": 1,
    "valve_2": 2,
    "valve_3": 3,
    "valve_4": 4,
}

VALVE_KEYS = ("valve_1", "valve_2", "valve_3", "valve_4")
VALVE_TO_LEVEL = {
    "valve_1": "level_1",
    "valve_2": "level_2",
    "valve_3": "level_3",
    "valve_4": "level_4",
}

NUM_DEVICES = len(DEVICE_NAMES)
PACKET_FMT = f"<{NUM_DEVICES}I"
PACKET_SIZE = struct.calcsize(PACKET_FMT)


def is_valid_combination(pump: int, v1: int, v2: int, v3: int, v4: int) -> bool:
    if pump > 0 and (v1 == 0 and v2 == 0 and v3 == 0 and v4 == 0):
        return False
    return True


def combo_key(combo: tuple[int, int, int, int, int]) -> str:
    pump, v1, v2, v3, v4 = combo
    return f"p{pump}_v{v1}{v2}{v3}{v4}"


def generate_standard_combinations() -> list[tuple[int, int, int, int, int]]:
    active_pump_combos: list[tuple[int, int, int, int, int]] = []
    zero_pump_combos: list[tuple[int, int, int, int, int]] = []
    for v1, v2, v3, v4 in product((0, 1), repeat=4):
        for pump in PUMP_LEVELS:
            if not is_valid_combination(pump, v1, v2, v3, v4):
                continue
            if pump == 0:
                zero_pump_combos.append((pump, v1, v2, v3, v4))
            else:
                active_pump_combos.append((pump, v1, v2, v3, v4))
    return active_pump_combos + zero_pump_combos


def load_completed_standard_keys() -> set[str]:
    manifest = STANDARD_TEST_DIR / "completed.json"
    if not manifest.exists():
        return set()
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {str(k) for k in data}
    except (OSError, json.JSONDecodeError):
        pass
    return set()


def save_completed_standard_keys(keys: set[str]) -> None:
    STANDARD_TEST_DIR.mkdir(parents=True, exist_ok=True)
    manifest = STANDARD_TEST_DIR / "completed.json"
    tmp = STANDARD_TEST_DIR / "completed.json.tmp"
    tmp.write_text(json.dumps(sorted(keys), indent=2), encoding="utf-8")
    os.replace(tmp, manifest)


def count_csv_data_rows(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    try:
        with csv_path.open("r", encoding="utf-8") as f:
            total_lines = sum(1 for _ in f)
        return max(0, total_lines - 1)
    except OSError:
        return 0


def append_rows_to_csv(csv_path: Path, header: list[str], rows: list[list]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)
        writer.writerows(rows)
        f.flush()


class ESPBridge:
    def __init__(self, host: str, port: int, csv_dir: Path) -> None:
        self.host = host
        self.port = port
        self.csv_dir = csv_dir
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self.connected = False
        self.telemetry = {name: 0 for name in DEVICE_NAMES}
        self.command = [0] * NUM_DEVICES

        # Valve safeguard state (apenas nos testes: baseado no tempo de level_X em HIGH)
        self.level_high_since: dict[str, float | None] = {k: None for k in VALVE_KEYS}
        self.valve_locked: dict[str, bool] = {k: False for k in VALVE_KEYS}

        # Manual CSV recording
        self.recording = False
        self.csv_path: Path | None = None
        self.sample_count = 0
        self._start_mono = 0.0
        self._csv_file = None
        self._csv_writer = None

        # Automated test runner state (single CSV per test mode/run)
        self.test_active = False
        self.test_mode = ""  # "standard" | "random" | ""
        self.test_status = "Nenhum teste em execução"
        self.test_queue: list[tuple[int, int, int, int, int]] = []
        self.test_total = 0
        self.test_completed_count = 0
        self.test_current_combo: tuple[int, int, int, int, int] | None = None
        self.test_current_sample = 0
        self._test_cmd_sent = False
        self._test_waiting_unlock = False
        self._test_csv_path: Path | None = None
        self._test_seq = 0
        self._test_run_start_mono = 0.0
        self._test_combo_rows: list[list] = []
        self._standard_completed_keys = load_completed_standard_keys()

        # Neuroevolution closed-loop control state
        self.control_active = False
        self.control_status = "Controle desativado"
        self.control_steps = 0
        self.control_last_action: tuple[int, int, int, int, int] | None = None
        self._control_model: MLP_control | None = None
        self._control_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._control_input_scales: dict[str, float] = {
            "pump_strength": 255,
            "flux1": 13,
            "flux2": 13,
            "flux3": 13,
            "flux4": 13,
        }
        self._control_max_pump = 255

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()
        threading.Thread(target=self._safeguard_watchdog, daemon=True).start()

    def _safeguard_watchdog(self) -> None:
        while not self._stop.is_set():
            time.sleep(0.25)
            with self._lock:
                self._enforce_safeguard_locked(time.monotonic())

    def _update_level_timers_locked(self, now_mono: float) -> None:
        for valve_k, level_k in VALVE_TO_LEVEL.items():
            if self.telemetry[level_k] != 0:
                if self.level_high_since[valve_k] is None:
                    self.level_high_since[valve_k] = now_mono
            else:
                self.level_high_since[valve_k] = None
                self.valve_locked[valve_k] = False

    def _enforce_safeguard_locked(self, now_mono: float) -> bool:
        if not self.test_active:
            return False

        changed = False
        for k in VALVE_KEYS:
            idx = ACTUATORS[k]
            high_since = self.level_high_since[k]
            if high_since is not None and (now_mono - high_since) >= LEVEL_MAX_HIGH_SECONDS:
                self.valve_locked[k] = True
                if self.command[idx] == 1:
                    self.command[idx] = 0
                    changed = True

        if changed:
            all_valves_closed = all(self.command[ACTUATORS[k]] == 0 for k in VALVE_KEYS)
            if all_valves_closed and self.command[ACTUATORS["water_pump"]] > 0:
                self.command[ACTUATORS["water_pump"]] = 0
            self._send_current_command_locked()

        return changed

    def _send_current_command_locked(self) -> bool:
        sock = self._sock
        if sock is None:
            return False
        payload = struct.pack(PACKET_FMT, *self.command)
        try:
            sock.sendall(payload)
            return True
        except OSError:
            return False

    def _send_actuators_locked(self, combo: tuple[int, int, int, int, int]) -> bool:
        pump, v1, v2, v3, v4 = combo
        self.command[ACTUATORS["water_pump"]] = pump
        self.command[ACTUATORS["valve_1"]] = v1
        self.command[ACTUATORS["valve_2"]] = v2
        self.command[ACTUATORS["valve_3"]] = v3
        self.command[ACTUATORS["valve_4"]] = v4
        return self._send_current_command_locked()

    def _locked_valves_for_combo_locked(self, combo: tuple[int, int, int, int, int]) -> list[str]:
        _, v1, v2, v3, v4 = combo
        requested = (v1, v2, v3, v4)
        return [k for k, req in zip(VALVE_KEYS, requested) if req == 1 and self.valve_locked[k]]

    def start_recording(self) -> str:
        with self._lock:
            if self.recording and self.csv_path is not None:
                return str(self.csv_path)

            self.csv_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.csv_path = self.csv_dir / f"telemetry_{timestamp}.csv"
            self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow(["seq", "timestamp", "elapsed_s", *DEVICE_NAMES])
            self._csv_file.flush()
            self.sample_count = 0
            self._start_mono = time.monotonic()
            self.recording = True
            return str(self.csv_path)

    def stop_recording(self) -> None:
        with self._lock:
            self.recording = False
            if self._csv_file is not None:
                try:
                    self._csv_file.flush()
                    self._csv_file.close()
                except OSError:
                    pass
                self._csv_file = None
                self._csv_writer = None

    def _reset_current_combo_buffer_locked(self) -> None:
        self._test_combo_rows.clear()
        self.test_current_sample = 0
        self._test_cmd_sent = False
        self._test_waiting_unlock = False

    def _try_start_current_combo_locked(self, now_mono: float) -> None:
        if not self.connected or self.test_current_combo is None:
            return

        blocked = self._locked_valves_for_combo_locked(self.test_current_combo)
        if blocked:
            if not self._test_waiting_unlock:
                self._send_actuators_locked((0, 0, 0, 0, 0))
                self._test_waiting_unlock = True
            levels_str = ", ".join(f"{VALVE_TO_LEVEL[k]}=0" for k in blocked)
            self.test_status = f"Safeguard ativo — aguardando {levels_str} para destravar {', '.join(blocked)}..."
            return

        self._test_waiting_unlock = False
        self._test_combo_rows.clear()
        self.test_current_sample = 0
        self._test_cmd_sent = self._send_actuators_locked(self.test_current_combo)
        label = "Teste Padrão" if self.test_mode == "standard" else "Teste Randômico"
        self.test_status = (
            f"{label} em andamento ({self.test_completed_count}/{self.test_total})."
        )

    def _load_control_model_locked(self) -> tuple[bool, str]:
        if not NEUROEVO_MODEL_PATH.exists():
            return (
                False,
                f"Modelo não encontrado em {NEUROEVO_MODEL_PATH}. "
                "Execute controle_neuroevo.py primeiro.",
            )

        hidden_size = 30
        input_scales = {
            "pump_strength": 255,
            "flux1": 13,
            "flux2": 13,
            "flux3": 13,
            "flux4": 13,
        }
        if NEUROEVO_SUMMARY_PATH.exists():
            try:
                summary = json.loads(NEUROEVO_SUMMARY_PATH.read_text(encoding="utf-8"))
                hidden_size = int(summary.get("hidden_size", hidden_size))
                if isinstance(summary.get("input_scales"), dict):
                    input_scales = {k: float(v) for k, v in summary["input_scales"].items()}
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass

        try:
            model = MLP_control(
                input_features=len(STATE_FEATURES),
                output_features=OUTPUT_FEATURES,
                hidden_size=hidden_size,
            ).to(self._control_device)
            model.load_state_dict(
                torch.load(NEUROEVO_MODEL_PATH, map_location=self._control_device)
            )
            model.eval()
        except Exception as exc:
            return False, f"Erro ao carregar modelo de controle: {exc}"

        self._control_model = model
        self._control_input_scales = input_scales
        self._control_max_pump = int(input_scales.get("pump_strength", 255))
        return True, "Modelo carregado."

    def start_control(self) -> tuple[bool, str]:
        with self._lock:
            if self.test_active:
                return False, "Pare o teste automático antes de ativar o controle."
            if self.control_active:
                return True, self.control_status

            ok, msg = self._load_control_model_locked()
            if not ok:
                self.control_status = msg
                return False, msg

            self.control_active = True
            self.control_steps = 0
            self.control_last_action = None
            self.control_status = (
                f"Controle neuroevolutivo ativo ({NEUROEVO_MODEL_PATH.name})"
                if self.connected
                else "Controle ativo — aguardando conexão com a ESP32..."
            )
            return True, self.control_status

    def stop_control(self) -> tuple[bool, str]:
        with self._lock:
            if not self.control_active:
                return True, "Controle já está desativado."

            self.control_active = False
            self.control_last_action = None
            self._send_actuators_locked((0, 0, 0, 0, 0))
            self.control_status = f"Controle desativado ({self.control_steps} passos executados)."
            return True, self.control_status

    def _handle_control_sample_locked(self) -> None:
        if not self.control_active or self._control_model is None or not self.connected:
            return

        state = {
            "flux1": self.telemetry["flux_1"],
            "flux2": self.telemetry["flux_2"],
            "flux3": self.telemetry["flux_3"],
            "flux4": self.telemetry["flux_4"],
            "level1": bool(self.telemetry["level_1"] != 0),
            "level2": bool(self.telemetry["level_2"] != 0),
            "level3": bool(self.telemetry["level_3"] != 0),
            "level4": bool(self.telemetry["level_4"] != 0),
        }

        x = state_to_input(state, self._control_input_scales)
        x_tensor = torch.as_tensor(
            x, dtype=torch.float32, device=self._control_device
        ).unsqueeze(0)

        with torch.inference_mode():
            raw_output = self._control_model(x_tensor).squeeze(0).cpu().numpy()

        action = decode_action(raw_output, self._control_max_pump)
        pump = int(action["pump_strength"])
        v1 = int(bool(action["valve1"]))
        v2 = int(bool(action["valve2"]))
        v3 = int(bool(action["valve3"]))
        v4 = int(bool(action["valve4"]))

        # Hardware safety: never run pump with all valves closed
        if not is_valid_combination(pump, v1, v2, v3, v4):
            pump = 0

        combo = (pump, v1, v2, v3, v4)
        self._send_actuators_locked(combo)
        self.control_steps += 1
        self.control_last_action = combo
        self.control_status = (
            f"Controle ativo — Passo {self.control_steps} | "
            f"Bomba={pump}, Válvulas=[{v1}, {v2}, {v3}, {v4}]"
        )

    def start_standard_test(self) -> tuple[bool, str]:
        with self._lock:
            if self.control_active:
                return False, "Desative o controle neuroevolutivo antes de iniciar um teste."
            if self.test_active:
                return False, "Já existe um teste em execução."

            all_combos = generate_standard_combinations()
            self._standard_completed_keys = load_completed_standard_keys()
            pending = [c for c in all_combos if combo_key(c) not in self._standard_completed_keys]

            self.test_total = len(all_combos)
            self.test_completed_count = len(all_combos) - len(pending)

            if not pending:
                self.test_status = f"Teste Padrão já concluído ({self.test_total}/{self.test_total})."
                return True, self.test_status

            self.test_mode = "standard"
            self._test_csv_path = STANDARD_TEST_CSV
            self._test_seq = count_csv_data_rows(self._test_csv_path)
            self._test_run_start_mono = time.monotonic()
            self.test_queue = pending
            self.test_current_combo = self.test_queue.pop(0)
            self._reset_current_combo_buffer_locked()
            self.test_active = True
            self.test_status = (
                f"Teste Padrão iniciado ({self.test_completed_count}/{self.test_total} já concluídos)."
            )

            self._try_start_current_combo_locked(time.monotonic())
            return True, self.test_status

    def start_random_test(self, count: int) -> tuple[bool, str]:
        if count < 1:
            return False, "Informe pelo menos 1 teste randômico."

        with self._lock:
            if self.control_active:
                return False, "Desative o controle neuroevolutivo antes de iniciar um teste."
            if self.test_active:
                return False, "Já existe um teste em execução."

            valid_combos = generate_standard_combinations()
            if count <= len(valid_combos):
                selected = random.sample(valid_combos, count)
            else:
                selected = [random.choice(valid_combos) for _ in range(count)]

            run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.test_mode = "random"
            self._test_csv_path = RANDOM_TEST_DIR / f"teste_randomico_{run_ts}.csv"
            self._test_seq = 0
            self._test_run_start_mono = time.monotonic()
            self.test_queue = selected
            self.test_total = count
            self.test_completed_count = 0
            self.test_current_combo = self.test_queue.pop(0)
            self._reset_current_combo_buffer_locked()
            self.test_active = True
            self.test_status = f"Teste Randômico iniciado (0/{count})."

            self._try_start_current_combo_locked(time.monotonic())
            return True, self.test_status

    def stop_test(self) -> tuple[bool, str]:
        with self._lock:
            if not self.test_active:
                return True, "Nenhum teste em execução."

            self._reset_current_combo_buffer_locked()
            self.test_active = False
            self.test_queue.clear()
            self.test_current_combo = None
            self._send_actuators_locked((0, 0, 0, 0, 0))
            self.test_status = (
                f"Teste interrompido ({self.test_completed_count}/{self.test_total} salvos)."
            )
            return True, self.test_status

    def _handle_test_sample_locked(
        self, values: tuple[int, ...], ts: str, now_mono: float
    ) -> None:
        if not self.test_active or self.test_current_combo is None:
            return

        if not self._test_cmd_sent:
            self._try_start_current_combo_locked(now_mono)
            return

        self.test_current_sample += 1
        seq = self._test_seq + self.test_current_sample
        elapsed = round(now_mono - self._test_run_start_mono, 3)
        cfg = combo_key(self.test_current_combo)
        self._test_combo_rows.append([seq, ts, elapsed, cfg, *values])

        if self.test_current_sample >= SAMPLES_PER_TEST:
            # Flush all 30 samples of this completed combination into the single CSV
            if self._test_csv_path is not None:
                header = ["seq", "timestamp", "elapsed_s", "config", *DEVICE_NAMES]
                append_rows_to_csv(self._test_csv_path, header, self._test_combo_rows)
                self._test_seq += len(self._test_combo_rows)

            if self.test_mode == "standard":
                self._standard_completed_keys.add(cfg)
                save_completed_standard_keys(self._standard_completed_keys)

            self.test_completed_count += 1
            self._reset_current_combo_buffer_locked()

            if self.test_queue:
                self.test_current_combo = self.test_queue.pop(0)
                self._try_start_current_combo_locked(now_mono)
            else:
                label = "Teste Padrão" if self.test_mode == "standard" else "Teste Randômico"
                self.test_active = False
                self.test_current_combo = None
                self._send_actuators_locked((0, 0, 0, 0, 0))
                self.test_status = (
                    f"{label} concluído ({self.test_completed_count}/{self.test_total})!"
                )

    def stop(self) -> None:
        self._stop.set()
        self.stop_control()
        self.stop_test()
        self.stop_recording()
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None

    def _recv_exact(self, sock: socket.socket, size: int) -> bytes | None:
        buf = bytearray()
        while len(buf) < size and not self._stop.is_set():
            chunk = sock.recv(size - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf) if len(buf) == size else None

    def _run(self) -> None:
        while not self._stop.is_set():
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(3.0)
            try:
                sock.connect((self.host, self.port))
                sock.settimeout(None)
                with self._lock:
                    self._sock = sock
                    self.connected = True

                while not self._stop.is_set():
                    raw = self._recv_exact(sock, PACKET_SIZE)
                    if raw is None:
                        break
                    values = struct.unpack(PACKET_FMT, raw)
                    ts = datetime.now().isoformat(timespec="milliseconds")
                    now_mono = time.monotonic()
                    with self._lock:
                        for name, val in zip(DEVICE_NAMES, values):
                            self.telemetry[name] = val

                        self._update_level_timers_locked(now_mono)
                        self._enforce_safeguard_locked(now_mono)

                        if self.recording and self._csv_writer is not None and self._csv_file is not None:
                            self.sample_count += 1
                            elapsed = round(now_mono - self._start_mono, 3)
                            self._csv_writer.writerow([self.sample_count, ts, elapsed, *values])
                            self._csv_file.flush()

                        self._handle_test_sample_locked(values, ts, now_mono)
                        self._handle_control_sample_locked()
            except OSError:
                pass
            finally:
                with self._lock:
                    self.connected = False
                    if self._sock is sock:
                        self._sock = None
                    for k in VALVE_KEYS:
                        self.level_high_since[k] = None
                    if self.test_active:
                        self._reset_current_combo_buffer_locked()
                        self.test_status = "ESP32 desconectada — aguardando reconexão para retomar combinação atual..."
                    if self.control_active:
                        self.control_status = "ESP32 desconectada — aguardando reconexão para retomar controle..."
                try:
                    sock.close()
                except OSError:
                    pass

            if not self._stop.is_set():
                time.sleep(1.0)

    def send_command(self, device: str, value: int) -> tuple[bool, str]:
        if device not in ACTUATORS:
            return False, "Dispositivo inválido."
        if device == "water_pump":
            if not (0 <= value <= 255):
                return False, "water_pump deve estar entre 0 e 255."
        else:
            if value not in (0, 1):
                return False, f"{device} deve ser 0 ou 1."

        idx = ACTUATORS[device]
        with self._lock:
            if self.control_active:
                return False, "Desative o controle neuroevolutivo antes de enviar comandos manuais."
            if self.test_active:
                return False, "Pare o teste automático antes de enviar comandos manuais."

            self.command[idx] = value
            sock = self._sock
            payload = struct.pack(PACKET_FMT, *self.command)

        if sock is None:
            return False, "ESP32 desconectada."

        try:
            sock.sendall(payload)
            return True, "OK"
        except OSError:
            return False, "Erro ao enviar para a ESP32."

    def get_snapshot(self) -> dict:
        now_mono = time.monotonic()
        with self._lock:
            combo = self.test_current_combo
            level_high_timers = {}
            for k in VALVE_KEYS:
                high_since = self.level_high_since[k]
                level_high_timers[k] = round(now_mono - high_since, 1) if high_since is not None else 0.0

            return {
                "connected": self.connected,
                "telemetry": dict(self.telemetry),
                "command": {name: self.command[idx] for name, idx in ACTUATORS.items()},
                "safeguard": {
                    "max_high_seconds": LEVEL_MAX_HIGH_SECONDS,
                    "locked": dict(self.valve_locked),
                    "level_high_seconds": level_high_timers,
                },
                "recording": self.recording,
                "csv_file": str(self.csv_path) if self.csv_path is not None else "",
                "sample_count": self.sample_count,
                "control": {
                    "active": self.control_active,
                    "status": self.control_status,
                    "steps": self.control_steps,
                    "model_exists": NEUROEVO_MODEL_PATH.exists(),
                    "model_path": str(NEUROEVO_MODEL_PATH),
                    "last_action": (
                        {
                            "water_pump": self.control_last_action[0],
                            "valve_1": self.control_last_action[1],
                            "valve_2": self.control_last_action[2],
                            "valve_3": self.control_last_action[3],
                            "valve_4": self.control_last_action[4],
                        }
                        if self.control_last_action is not None
                        else None
                    ),
                },
                "test": {
                    "active": self.test_active,
                    "mode": self.test_mode,
                    "status": self.test_status,
                    "csv_file": str(self._test_csv_path) if self._test_csv_path is not None else "",
                    "completed": self.test_completed_count,
                    "total": self.test_total,
                    "standard_saved": len(self._standard_completed_keys),
                    "standard_total": len(generate_standard_combinations()),
                    "current_sample": self.test_current_sample,
                    "samples_per_test": SAMPLES_PER_TEST,
                    "current_combo": (
                        {
                            "water_pump": combo[0],
                            "valve_1": combo[1],
                            "valve_2": combo[2],
                            "valve_3": combo[3],
                            "valve_4": combo[4],
                        }
                        if combo is not None
                        else None
                    ),
                },
            }


HTML_PAGE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Controle Bomba de Água - ESP32</title>
<style>
  * { box-sizing: border-box; font-family: system-ui, sans-serif; }
  body { max-width: 900px; margin: 24px auto; padding: 0 16px; background: #0f172a; color: #e2e8f0; }
  header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }
  h1 { margin: 0; font-size: 1.4rem; }
  h2 { margin: 0 0 12px; font-size: 1.05rem; color: #94a3b8; text-transform: uppercase; letter-spacing: .05em; }
  .badge { padding: 6px 12px; border-radius: 999px; font-weight: 600; font-size: .85rem; }
  .online { background: #14532d; color: #86efac; }
  .offline { background: #7f1d1d; color: #fca5a5; }
  .card { background: #1e293b; border-radius: 12px; padding: 16px; margin-bottom: 16px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }
  .item { background: #0f172a; border-radius: 8px; padding: 12px; text-align: center; }
  .label { font-size: .85rem; color: #94a3b8; margin-bottom: 6px; }
  .value { font-size: 1.4rem; font-weight: 700; }
  .sub { font-size: .78rem; margin-top: 6px; color: #94a3b8; }
  .locked-txt { color: #f87171; font-weight: 600; }
  .row { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  input[type="range"] { flex: 1; min-width: 180px; }
  input[type="number"] { width: 90px; padding: 9px 10px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #e2e8f0; font-size: .95rem; }
  button { border: none; border-radius: 8px; padding: 10px 14px; font-weight: 600; cursor: pointer; font-size: .95rem; }
  button:disabled { opacity: .45; cursor: not-allowed; }
  .btn-on { background: #16a34a; color: #fff; }
  .btn-off { background: #334155; color: #e2e8f0; }
  .btn-primary { background: #2563eb; color: #fff; }
  .btn-stop { background: #dc2626; color: #fff; }
  .lvl-ok { color: #38bdf8; }
  .lvl-empty { color: #64748b; }
  .progress-wrap { width: 100%; height: 10px; background: #0f172a; border-radius: 999px; overflow: hidden; margin-top: 10px; }
  .progress-bar { height: 100%; background: #2563eb; width: 0%; transition: width .2s; }
  .muted { font-size: .9rem; color: #94a3b8; }
</style>
</head>
<body>
  <header>
    <h1>Controle Bomba de Água</h1>
    <span id="status" class="badge offline">Desconectado</span>
  </header>

  <section class="card">
    <h2>Controle Neuroevolutivo (Tempo Real)</h2>
    <div class="row" style="margin-bottom: 8px;">
      <button id="btnControl" class="btn-on" onclick="toggleControl()">Activate Control</button>
      <span id="controlStatus" class="muted">Controle desativado</span>
    </div>
  </section>

  <section class="card">
    <h2>Bateria de Testes (30 amostras / 15s por combinação • Safeguard 10s nível alto)</h2>
    <div class="row" style="margin-bottom: 12px;">
      <button id="btnStd" class="btn-primary" onclick="startStandardTest()">Teste Padrao</button>
      <input id="randomCount" type="number" min="1" value="10" title="Número de testes randômicos">
      <button id="btnRnd" class="btn-primary" onclick="startRandomTest()">Teste Randomico</button>
      <button id="btnStopTest" class="btn-stop" onclick="stopTest()" disabled>Parar teste</button>
    </div>
    <div id="testStatus" class="muted">Nenhum teste em execução</div>
    <div id="testDetail" class="muted" style="margin-top: 4px;"></div>
    <div class="progress-wrap"><div id="testBar" class="progress-bar"></div></div>
  </section>

  <section class="card">
    <h2>Gravação CSV Manual</h2>
    <div class="row">
      <button id="recBtn" class="btn-on" onclick="toggleRecording()">Iniciar gravação</button>
      <span id="recInfo" class="muted">Gravação parada</span>
    </div>
  </section>

  <section class="card">
    <h2>Bomba (PWM 0–255)</h2>
    <div class="row">
      <input id="pumpSlider" type="range" min="0" max="255" value="0">
      <strong id="pumpVal" style="min-width: 48px; text-align: right;">0</strong>
      <button id="pumpStopBtn" class="btn-stop" onclick="setPump(0)">Desligar</button>
    </div>
  </section>

  <section class="card">
    <h2>Válvulas</h2>
    <div class="grid" id="valves"></div>
  </section>

  <section class="card">
    <h2>Sensores de Fluxo (pulsos)</h2>
    <div class="grid" id="flux"></div>
  </section>

  <section class="card">
    <h2>Sensores de Nível</h2>
    <div class="grid" id="level"></div>
  </section>

<script>
  const VALVE_KEYS = ["valve_1", "valve_2", "valve_3", "valve_4"];
  const FLUX_KEYS = ["flux_main", "flux_1", "flux_2", "flux_3", "flux_4"];
  const LEVEL_KEYS = ["level_main", "level_1", "level_2", "level_3", "level_4"];

  const commandState = { water_pump: 0, valve_1: 0, valve_2: 0, valve_3: 0, valve_4: 0 };
  const safeguardState = {
    max_high_seconds: 10,
    locked: { valve_1: false, valve_2: false, valve_3: false, valve_4: false },
    level_high_seconds: { valve_1: 0, valve_2: 0, valve_3: 0, valve_4: 0 }
  };

  const pumpSlider = document.getElementById("pumpSlider");
  const pumpVal = document.getElementById("pumpVal");
  const pumpStopBtn = document.getElementById("pumpStopBtn");
  const recBtn = document.getElementById("recBtn");
  const recInfo = document.getElementById("recInfo");
  const btnStd = document.getElementById("btnStd");
  const btnRnd = document.getElementById("btnRnd");
  const btnStopTest = document.getElementById("btnStopTest");
  const btnControl = document.getElementById("btnControl");
  const controlStatusEl = document.getElementById("controlStatus");
  const randomCountInput = document.getElementById("randomCount");
  const testStatusEl = document.getElementById("testStatus");
  const testDetailEl = document.getElementById("testDetail");
  const testBarEl = document.getElementById("testBar");

  let draggingPump = false;
  let isRecording = false;
  let isTestActive = false;
  let isControlActive = false;

  async function toggleControl() {
    const res = await fetch("/api/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ active: !isControlActive })
    });
    try {
      const payload = await res.json();
      if (!payload.ok && payload.message) {
        controlStatusEl.textContent = payload.message;
      }
    } catch (_) {}
    refresh();
  }

  async function toggleRecording() {
    await fetch("/api/recording", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ recording: !isRecording })
    });
    refresh();
  }

  async function startStandardTest() {
    await fetch("/api/test/standard", { method: "POST" });
    refresh();
  }

  async function startRandomTest() {
    const count = parseInt(randomCountInput.value, 10) || 1;
    await fetch("/api/test/random", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ count })
    });
    refresh();
  }

  async function stopTest() {
    await fetch("/api/test/stop", { method: "POST" });
    refresh();
  }

  async function sendCmd(device, value) {
    if (isTestActive || isControlActive) return;
    commandState[device] = value;
    await fetch("/api/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ device, value })
    });
    refresh();
  }

  function setPump(val) {
    if (isTestActive || isControlActive) return;
    val = Number(val);
    pumpSlider.value = val;
    pumpVal.textContent = val;
    sendCmd("water_pump", val);
  }

  pumpSlider.addEventListener("input", () => {
    draggingPump = true;
    pumpVal.textContent = pumpSlider.value;
  });
  pumpSlider.addEventListener("change", () => {
    draggingPump = false;
    setPump(pumpSlider.value);
  });

  function renderControls() {
    const manualLocked = isTestActive || isControlActive;
    pumpSlider.disabled = manualLocked;
    pumpStopBtn.disabled = manualLocked;
    document.getElementById("valves").innerHTML = VALVE_KEYS.map((k, idx) => {
      const on = commandState[k] === 1;
      const locked = Boolean(safeguardState.locked[k]);
      const secs = Number(safeguardState.level_high_seconds[k] || 0).toFixed(1);
      const subText = isTestActive
        ? (locked
            ? `<div class="sub locked-txt">TRAVADA (aguardando level_${idx + 1} = 0)</div>`
            : (secs > 0 ? `<div class="sub">level_${idx + 1} alto: ${secs}s / ${safeguardState.max_high_seconds}s</div>` : `<div class="sub">Livre</div>`))
        : "";
      return `<div class="item">
        <div class="label">${k}</div>
        <button class="${on ? "btn-on" : "btn-off"}" ${manualLocked ? "disabled" : ""} onclick="sendCmd('${k}', ${on ? 0 : 1})">
          ${on ? "ABERTA (1)" : "FECHADA (0)"}
        </button>
        ${subText}
      </div>`;
    }).join("");
  }

  async function refresh() {
    try {
      const res = await fetch("/api/data");
      const data = await res.json();

      const statusEl = document.getElementById("status");
      statusEl.textContent = data.connected ? "ESP32 Conectada" : "ESP32 Desconectada";
      statusEl.className = "badge " + (data.connected ? "online" : "offline");

      if (data.safeguard) {
        safeguardState.max_high_seconds = data.safeguard.max_high_seconds;
        safeguardState.locked = data.safeguard.locked;
        safeguardState.level_high_seconds = data.safeguard.level_high_seconds;
      }

      // Neuroevolution control state
      const ctrl = data.control || {};
      isControlActive = Boolean(ctrl.active);
      btnControl.textContent = isControlActive ? "Deactivate Control" : "Activate Control";
      btnControl.className = isControlActive ? "btn-stop" : "btn-on";
      btnControl.disabled = Boolean(data.test && data.test.active);
      controlStatusEl.textContent = ctrl.status || "Controle desativado";

      // Test state
      const t = data.test;
      isTestActive = Boolean(t.active);
      btnStd.disabled = isTestActive || isControlActive;
      btnRnd.disabled = isTestActive || isControlActive;
      randomCountInput.disabled = isTestActive || isControlActive;
      btnStopTest.disabled = !isTestActive;
      const csvTxt = t.csv_file ? ` | CSV: ${t.csv_file}` : "";
      testStatusEl.textContent = `${t.status} | Teste Padrão salvo: ${t.standard_saved}/${t.standard_total}${csvTxt}`;

      if (t.active && t.current_combo) {
        const c = t.current_combo;
        testDetailEl.textContent =
          `Combinação atual: Bomba=${c.water_pump}, Válvulas=[${c.valve_1}, ${c.valve_2}, ${c.valve_3}, ${c.valve_4}] | Amostra ${t.current_sample}/${t.samples_per_test}`;
        const pct = t.total > 0
          ? ((t.completed + t.current_sample / t.samples_per_test) / t.total) * 100
          : 0;
        testBarEl.style.width = `${Math.min(100, pct).toFixed(1)}%`;
      } else {
        testDetailEl.textContent = "";
        testBarEl.style.width = t.total > 0 && t.completed === t.total ? "100%" : "0%";
      }

      // Manual recording
      isRecording = Boolean(data.recording);
      recBtn.textContent = isRecording ? "Parar gravação" : "Iniciar gravação";
      recBtn.className = isRecording ? "btn-stop" : "btn-on";
      if (isRecording) {
        recInfo.textContent = `Gravando em ${data.csv_file} (${data.sample_count} amostras)`;
      } else if (data.csv_file) {
        recInfo.textContent = `Parado — último arquivo: ${data.csv_file} (${data.sample_count} amostras)`;
      } else {
        recInfo.textContent = "Gravação parada";
      }

      for (const k of Object.keys(data.command)) {
        commandState[k] = data.command[k];
      }
      if (!draggingPump) {
        pumpSlider.value = commandState.water_pump;
        pumpVal.textContent = commandState.water_pump;
      }
      renderControls();

      document.getElementById("flux").innerHTML = FLUX_KEYS.map(k =>
        `<div class="item"><div class="label">${k}</div><div class="value">${data.telemetry[k]}</div></div>`
      ).join("");

      document.getElementById("level").innerHTML = LEVEL_KEYS.map(k => {
        const hasLiquid = data.telemetry[k] !== 0;
        return `<div class="item">
          <div class="label">${k}</div>
          <div class="value ${hasLiquid ? "lvl-ok" : "lvl-empty"}">${hasLiquid ? "LÍQUIDO" : "VAZIO"}</div>
        </div>`;
      }).join("");
    } catch (_) {}
  }

  renderControls();
  refresh();
  setInterval(refresh, 500);
</script>
</body>
</html>
"""


def make_handler(bridge: ESPBridge):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/data":
                self._send_json(200, bridge.get_snapshot())
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"

            if self.path == "/api/control":
                try:
                    body = json.loads(raw_body)
                    should_activate = bool(body["active"])
                except (ValueError, KeyError, TypeError):
                    self._send_json(400, {"ok": False, "message": "Payload inválido."})
                    return

                if should_activate:
                    ok, msg = bridge.start_control()
                else:
                    ok, msg = bridge.stop_control()
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
                return

            if self.path == "/api/test/standard":
                ok, msg = bridge.start_standard_test()
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
                return

            if self.path == "/api/test/random":
                try:
                    body = json.loads(raw_body)
                    count = int(body["count"])
                except (ValueError, KeyError, TypeError):
                    self._send_json(400, {"ok": False, "error": "Quantidade inválida."})
                    return
                ok, msg = bridge.start_random_test(count)
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
                return

            if self.path == "/api/test/stop":
                ok, msg = bridge.stop_test()
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
                return

            if self.path == "/api/recording":
                try:
                    body = json.loads(raw_body)
                    should_record = bool(body["recording"])
                except (ValueError, KeyError, TypeError):
                    self._send_json(400, {"ok": False, "error": "Payload inválido."})
                    return

                if should_record:
                    path = bridge.start_recording()
                    self._send_json(200, {"ok": True, "recording": True, "csv_file": path})
                else:
                    bridge.stop_recording()
                    self._send_json(200, {"ok": True, "recording": False})
                return

            if self.path != "/api/command":
                self.send_error(404)
                return

            try:
                body = json.loads(raw_body)
                device = str(body["device"])
                value = int(body["value"])
            except (ValueError, KeyError, TypeError):
                self._send_json(400, {"ok": False, "error": "Payload inválido."})
                return

            ok, msg = bridge.send_command(device, value)
            self._send_json(200 if ok else 400, {"ok": ok, "message": msg})

    return Handler


def main() -> None:
    bridge = ESPBridge(ESP_HOST, ESP_PORT, CSV_DIR)
    bridge.start()

    server = ThreadingHTTPServer((WEB_HOST, WEB_PORT), make_handler(bridge))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        bridge.stop()


if __name__ == "__main__":
    main()
