"""Train role-specific REINFORCE policies and a reference-versus-draft discriminator."""

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from .agents.models import Agents, encode, fit_representation
from .environment.domain import baseline, cases
from .environment.episode import episode
from .evaluate import compare
from .settings import DEFAULT_CONFIG, DEFAULT_OUTPUT, output_directory, read_config, setup, write_json


def save_policy(path, agents, config, epoch):
    temporary = path.with_suffix(".tmp")
    torch.save({"config": config, "epoch": epoch, "policies": agents.state_dict()}, temporary)
    temporary.replace(path)


def train(config, out, save_initial=False):
    if min(config[k] for k in ("epochs", "episodes_per_epoch", "max_rounds", "ae_steps", "ae_batch")) < 1:
        raise ValueError("Training lengths must be positive.")
    setup(config)
    out = output_directory(out)
    out.mkdir(parents=True, exist_ok=True)
    data = cases(config)
    write_json(out / "splits.json", {k: [asdict(c) for c in v] for k, v in data.items()})
    write_json(out / "config.json", config)
    agents = Agents()
    ae_history = fit_representation(agents, data["train"], config)
    if save_initial:
        save_policy(out / "initial.pt", agents, config, 0)
    write_json(out / "ae_loss.json", ae_history)
    policies = [p for name, p in agents.named_parameters()
                if not name.startswith(("ae.", "discriminator."))]
    opt = torch.optim.Adam(policies, lr=config["learning_rate"])
    disc_opt = torch.optim.Adam(agents.discriminator.parameters(), lr=config["discriminator_lr"])
    rng = random.Random(config["seed"])
    advantages = defaultdict(float)
    best = -1.0
    with (out / "episodes.jsonl").open("w", encoding="utf-8") as log:
        history = []
        for epoch in range(1, config["epochs"] + 1):
            agents.train()
            losses, disc_losses, quality = [], [], []
            role_totals = defaultdict(list)
            for i in range(config["episodes_per_epoch"]):
                case = rng.choice(data["train"])
                trace, decisions = episode(agents, case, config, sample=True)
                terms = []
                for role, records in decisions.items():
                    # Use the moving reward average from earlier episodes to reduce variance.
                    center = advantages[role]
                    role_loss = [-lp * (reward - center) - config["entropy_weight"] * ent
                                 for lp, ent, reward in records]
                    terms.append(torch.stack(role_loss).mean())
                    advantages[role] = 0.95 * center + 0.05 * mean(r for _, _, r in records)
                loss = torch.stack(terms).sum()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policies, 2.0)
                opt.step()

                pair = torch.stack([encode(baseline(case)), encode(trace["draft"])])
                with torch.no_grad():
                    embeddings = agents.ae.encode(pair)[0]
                logits = agents.discriminator(embeddings).flatten()
                disc_loss = F.binary_cross_entropy_with_logits(logits, torch.tensor([1., 0.]))
                disc_opt.zero_grad()
                disc_loss.backward()
                disc_opt.step()
                losses.append(loss.item())
                disc_losses.append(disc_loss.item())
                quality.append(trace["final_scores"]["external"]["quality"])
                for role, reward in trace["rewards"].items():
                    role_totals[role].append(reward)
                counts = Counter((p["editor"], p["action"]) for rd in trace["rounds"]
                                 for p in rd["proposals"])
                row = {"epoch": epoch, "episode": i + 1, "case": case.id,
                       "actions": trace["generation_actions"], "rounds": len(trace["rounds"]),
                       "editor_actions": {f"{r}/{a}": n for (r, a), n in counts.items()},
                       "accepted": sum(p["accepted"] for rd in trace["rounds"] for p in rd["proposals"]),
                       "role_rewards": trace["rewards"], "draft": trace["draft_scores"],
                       "final": trace["final_scores"], "p_reference": trace["draft_reference_probability"],
                       "discriminator_bce": disc_loss.item()}
                log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            val, _ = compare(agents.eval(), data["validation"], config)
            score = val["means"]["edited"]["quality"]
            history.append({"epoch": epoch, "train_quality": mean(quality), "validation": val["means"],
                            "policy_loss": mean(losses), "disc_bce": mean(disc_losses),
                            "role_rewards": {r: mean(v) for r, v in role_totals.items()}})
            if score > best:
                best = score
                save_policy(out / "best.pt", agents, config, epoch)
            write_json(out / "history.json", history)
            log.flush()
            print(f"epoch={epoch} train={mean(quality):.4f} validation={score:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--adversarial-weight", type=float)
    args = parser.parse_args()
    config = read_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.adversarial_weight is not None:
        config["adversarial_weight"] = args.adversarial_weight
    train(config, args.output)


if __name__ == "__main__":
    main()
