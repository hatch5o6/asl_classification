"""Opt-in optimizer recipes; historical configurations retain their old path.

New configs select optimizer_name: sgd/adam/adamw and lr_schedule:
cosine/linear/plateau. Cosine uses linear warmup, then one half-cosine to a
per-group minimum-LR ratio, clamped after max_steps (no implicit restarts).
PyTorch's native SGD implements momentum/Nesterov. Rates are never auto-scaled.
"""

import math

import torch


EXPLICIT_KEYS = ("optimizer_name", "lr_schedule", "sgd_momentum", "sgd_nesterov",
                 "cosine_min_lr_ratio")


def has_explicit_optimization(config):
    return any(key in config for key in EXPLICIT_KEYS)


def finite_number(value, name, low=0., high=None):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(value) or value < low or (high is not None and value > high):
        raise ValueError(f"Invalid {name}: {value}")
    return value


def resolve_optimization(config):
    """Normalize explicit choices and reject contradictory or unused settings."""
    optimizer = config.get("optimizer_name", "adam" if config.get("use_adam_optimizer", False) else "adamw")
    schedule = config.get("lr_schedule", "plateau" if config.get("use_reduce_lr_on_plateau", False) else "linear")
    if not isinstance(optimizer, str) or optimizer.lower() not in ("sgd", "adam", "adamw"):
        raise ValueError("optimizer_name must be sgd, adam or adamw")
    if not isinstance(schedule, str) or schedule.lower() not in ("cosine", "linear", "plateau"):
        raise ValueError("lr_schedule must be cosine, linear or plateau")
    optimizer, schedule = optimizer.lower(), schedule.lower()
    if config.get("use_adam_optimizer", False) and optimizer != "adam":
        raise ValueError("optimizer_name conflicts with use_adam_optimizer")
    if config.get("use_reduce_lr_on_plateau", False) and schedule != "plateau":
        raise ValueError("lr_schedule conflicts with use_reduce_lr_on_plateau")
    if optimizer != "sgd" and any(key in config for key in ("sgd_momentum", "sgd_nesterov")):
        raise ValueError("SGD settings require optimizer_name: sgd")
    if schedule != "cosine" and "cosine_min_lr_ratio" in config:
        raise ValueError("cosine_min_lr_ratio requires lr_schedule: cosine")
    resolved = {"optimizer_name": optimizer, "lr_schedule": schedule}
    if optimizer == "sgd":
        momentum = finite_number(config.get("sgd_momentum", .9), "sgd_momentum")
        nesterov = config.get("sgd_nesterov", True)
        if momentum >= 1 or type(nesterov) is not bool or (nesterov and momentum <= 0):
            raise ValueError("SGD needs momentum in [0,1), and Nesterov needs positive momentum")
        resolved.update(sgd_momentum=momentum, sgd_nesterov=nesterov)
    if schedule != "plateau":
        total, warmup = config["max_steps"], config["warmup_steps"]
        if type(total) is not int or type(warmup) is not int or not 0 <= warmup < total:
            raise ValueError("Step schedules need integer 0 <= warmup_steps < max_steps")
        resolved.update(max_steps=total, warmup_steps=warmup)
    if schedule == "cosine":
        resolved["cosine_min_lr_ratio"] = finite_number(
            config.get("cosine_min_lr_ratio", 0.), "cosine_min_lr_ratio", high=1.)
    return resolved


def step_multiplier(step, settings):
    total, warmup = settings["max_steps"], settings["warmup_steps"]
    if step < warmup:
        return float(max(0, step)) / max(1, warmup)
    if settings["lr_schedule"] == "linear":
        return max(0., float(total - step) / max(1, total - warmup))
    progress = min(1., max(0., float(step - warmup) / (total - warmup)))
    floor = settings["cosine_min_lr_ratio"]
    return floor + (1. - floor) * .5 * (1. + math.cos(math.pi * progress))


def configure_explicit_optimization(parameter_groups, config):
    """Return Lightning's optimizer/scheduler mapping, retaining group rates/WD."""
    settings = resolve_optimization(config)
    name = settings["optimizer_name"]
    if name == "sgd":
        for group in parameter_groups:
            if "lr" not in group:
                raise ValueError("Each SGD parameter group needs an explicit learning rate")
            finite_number(group["lr"], "parameter-group learning rate")
        optimizer = torch.optim.SGD(parameter_groups, momentum=settings["sgd_momentum"],
                                    nesterov=settings["sgd_nesterov"])
    else:
        optimizer = (torch.optim.Adam if name == "adam" else torch.optim.AdamW)(parameter_groups)
    if settings["lr_schedule"] == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=.5, patience=5)
        schedule = {"scheduler": scheduler, "monitor": "val_acc", "interval": "epoch", "frequency": 1}
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: step_multiplier(step, settings))
        schedule = {"scheduler": scheduler, "interval": "step", "frequency": 1}
    return {"optimizer": optimizer, "lr_scheduler": schedule}


def optimization_protocol(config):
    """Bind new recipes to checkpoints without changing historical metadata."""
    if not has_explicit_optimization(config):
        return None
    settings = resolve_optimization(config)
    rates = {key: finite_number(config[key], key) for key in
             ("pretrained_learning_rate", "new_learning_rate", "skel_learning_rate", "class_learning_rate")
             if key in config}
    return {"version": 1, **settings, "learning_rates": rates,
            "weight_decay": finite_number(config["weight_decay"], "weight_decay")}
