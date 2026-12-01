"""Read the first-run English/Spanish metric schema and parameter names in memory."""

import torch

from .agents.models import Agents


LEGACY_KEYS = {
    "fluidez": "fluency", "coherencia": "coherence", "factualidad": "factuality",
    "cobertura": "coverage", "sin_respaldo": "unsupported_rate",
    "informe_exacto": "exact_report", "calidad": "quality", "escritor": "writer",
    "evaluador": "judge", "multiagente": "edited", "borrador": "draft",
    "evaluador_borrador": "draft_judge", "evaluador_final": "final_judge",
    "entrada": "input", "texto_w1": "w1_text", "casos": "cases", "medias": "means",
}


def english_keys(value):
    if isinstance(value, dict):
        return {LEGACY_KEYS.get(k, k): english_keys(v) for k, v in value.items()}
    if isinstance(value, list):
        return [english_keys(v) for v in value]
    return value


def load_agents(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    state = {}
    for name, tensor in saved["policies"].items():
        parts = name.split(".")
        if parts[0] == "editors":
            parts[1] = LEGACY_KEYS.get(parts[1], parts[1])
        state[".".join(parts)] = tensor
    model = Agents()
    model.load_state_dict(state, strict=True)
    return model.eval(), saved["config"], saved["epoch"]
