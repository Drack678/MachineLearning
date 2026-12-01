"""Run one generation and editing episode and record each decision."""

from collections import defaultdict
from dataclasses import asdict
from statistics import mean

import torch

from ..agents.models import LATENT, choose
from .domain import CRITERIA, audit, candidate, criterion_value


def episode(agents, case, config, sample=False, *, editor_team=None, transform=None):
    decisions = defaultdict(list)
    rewards = {"writer": 0.0, **dict.fromkeys(CRITERIA, 0.0), "judge": 0.0}
    cache = {}

    def observe(text):
        if text not in cache:
            cache[text] = agents.observe(case, text)
        return cache[text]

    def credit(role, logp, entropy, reward):
        decisions[role].append((logp, entropy, reward))
        rewards[role] += reward

    def assess(text):
        scores = audit(case, text)
        learned, logp, entropy = agents.judgement(observe(text), sample)
        for i, k in enumerate(CRITERIA):
            credit("judge", logp[i], entropy[i], 1 - 2 * abs(learned[k] - scores[k]))
        return {"external": scores, "judge": learned}

    generated, tokens, generation = agents.draft(case, sample)
    draft = transform(generated) if transform else generated
    editors = agents if editor_team is None else editor_team
    initial = assess(draft)
    current = draft
    rounds = []
    stop = "round limit"
    cost = config["edit_cost"]
    for idx in range(config["max_rounds"]):
        before = current
        scores = audit(case, before)
        obs = observe(before) if editors is agents else editors.observe(case, before)
        proposals = []
        for role in CRITERIA:
            action, logp, entropy = choose(editors.editors[role](obs), sample)
            edit = candidate(role, case, before) if int(action) else None
            preview = edit.apply(before) if edit else before
            proposals.append((role, int(action), logp, entropy, edit, preview))

        edits = []
        for role, action, logp, entropy, edit, preview in proposals:
            applied = False
            source = None
            change = 0.0
            proposal_gain = criterion_value(role, audit(case, preview)) - criterion_value(role, scores)
            if edit and edit.key:
                source = {"case": case.id, "field": edit.key, "value": case.facts[edit.key]}
            if preview != before:
                previous = audit(case, current)
                revised = edit.apply(current)
                tag = torch.tensor([float(r == role) for r in CRITERIA])
                context = torch.cat((observe(current), observe(revised) - observe(current), tag))
                take, lp, ent = choose(agents.reviser(context), sample)
                applied = bool(take)
                if applied:
                    current = revised
                now = audit(case, current)
                change = criterion_value(role, now) - criterion_value(role, previous)
                # Score accepting or rejecting the current proposal by its net utility.
                potential = audit(case, revised)["quality"] - previous["quality"] - cost
                credit("writer", lp, ent, potential if applied else -potential)
            credit(role, logp, entropy, proposal_gain + change - cost * action)
            edits.append({"editor": role, "action": "propose" if action else "keep",
                          "proposal": preview, "source": source, "accepted": applied,
                          "text_after_decision": current})
        rounds.append({"round": idx + 1, "before": before, "proposals": edits, "after": current})
        if current == before:
            stop = "no accepted changes"
            break

    final = assess(current)
    disc = float(agents.discriminator(observe(draft)[:LATENT]).detach().sigmoid().item())
    draft_quality = initial["external"]["quality"]
    final_quality = final["external"]["quality"]
    gen_reward = (draft_quality + final_quality - 1 + config["adversarial_weight"] * (2 * disc - 1)
                  + config["judge_weight"] * (mean(final["judge"].values()) - 0.5))
    # Credit the entire sequence with one terminal reward.
    decisions["writer"].append((torch.stack([p for p, _ in generation]).sum(),
                                  torch.stack([h for _, h in generation]).sum(), gen_reward))
    rewards["writer"] += gen_reward
    trace = {
        "input": asdict(case), "generation_actions": tokens, "generated_text": generated, "draft": draft,
        "draft_scores": initial, "rounds": rounds, "final_text": current,
        "final_scores": final, "stop_reason": stop, "rewards": rewards,
        "draft_reference_probability": disc, "generation_reward": gen_reward,
    }
    return trace, decisions
