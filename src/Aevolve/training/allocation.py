import os

from Aevolve.inference.r6_services import gpu_list


def allocation():
    allowed = gpu_list(os.environ["AVAILABLE_GPUS"], "AVAILABLE_GPUS")
    selected = gpu_list(os.environ.get("TRAIN_GPUS", os.environ["AVAILABLE_GPUS"]), "TRAIN_GPUS")
    if len(selected) not in [1, 2, 4] or not set(selected) <= set(allowed):
        raise ValueError("TRAIN_GPUS must explicitly select1,2,or4 allowed physical cards for global batch4")
    first = int(os.environ.get("TRAIN_GPU", str(allowed[0])))
    if first != selected[0] or first not in allowed:
        raise ValueError("TRAIN_GPU must be first assigned allowed training member")
    for key in ["EDITOR_GPUS", "TARGET_GPUS"]:
        subset = gpu_list(os.environ.get(key, os.environ["AVAILABLE_GPUS"]), key)
        if not set(subset) <= set(allowed):
            raise ValueError(key + " outside AVAILABLE_GPUS")
    if int(os.environ.get("TARGET_TP", "1")) != 1:
        raise ValueError("Student TARGET_TP must be1")
    return allowed, selected
