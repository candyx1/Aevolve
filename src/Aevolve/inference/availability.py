import subprocess


def gpu_free(allowed):
    lines = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"], text=True
        )
        .strip()
        .splitlines()
    )
    cards = {}
    uuid = {}
    for line in lines:
        i, u, m = [x.strip() for x in line.split(",")]
        cards[int(i)] = int(m)
        uuid[u] = int(i)
    apps = (
        subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader,nounits"], text=True
        )
        .strip()
        .splitlines()
    )
    busy = {uuid[x.strip()] for x in apps if x.strip() in uuid}
    return set(allowed) <= cards.keys() and all(i not in busy and cards[i] < 512 for i in allowed)
