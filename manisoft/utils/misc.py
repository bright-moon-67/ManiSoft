import inspect
from typing import Iterable

import numpy as np


def set_seed(seed: int) -> None:
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def dict_average(
    data: Iterable[dict[str, float]],
    exclude: Iterable[str] | None = None,
) -> dict[str, float]:
    exclude = exclude or []
    keys = list(next(iter(data)).keys())
    for key in exclude:
        keys.remove(key)
    value_sum = [0] * len(keys)
    for d in data:
        for i, key in enumerate(keys):
            value_sum[i] += d[key]
    result = {k: x / len(data) for k, x in zip(keys, value_sum)}
    return result


def get_all_init_params(cls) -> dict:
    """Recursively get the __init__ method parameters 
    of a class and all its parent classes"""
    params = {}

    if hasattr(cls, '__init__'):
        params.update(inspect.signature(cls.__init__).parameters)

    for base in cls.__bases__:
        if base is object:
            continue
        params.update(get_all_init_params(base))

    return params


def info_trainable(model) -> None:
    import torch.distributed as dist

    # # ========= print trainable parameters =========
    if (dist.is_initialized() and dist.get_rank() == 0) \
            or not dist.is_initialized():
        trainable_params = [(n, p.shape)
                            for n, p in model.named_parameters()
                            if p.requires_grad]

        output_string = "Trainable Parameters:\n"
        for name, shape in trainable_params:
            output_string += f"{name}: {shape}\n"
        print(output_string)
    # print model parameters
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        num_params = param.numel()
        all_param += num_params
        if param.requires_grad:
            trainable_params += num_params
    print(
        f"trainable params: {trainable_params:,} || all params: {all_param:,} "
        f"|| trainable%: {100 * trainable_params / all_param}"
    )
