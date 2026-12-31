"""Train a lightweight verifier on candidates from the frozen joint detector."""
import numpy as np
import torch
from torch.nn import functional as F

from .diagnose_full import read_json, write_json
from .joint_verifier import Verifier
from .train import atomic_torch_save, should_stop


VARIANTS = ("verified", "energy")
SEED = 43
BATCH = 512


def examples(work, keys, device):
    if not keys or any(not k.startswith("train_") for k in keys):
        raise ValueError("Verifier fitting requires train songs")
    def stack(suffix):
        rows = [np.load(work/(k+suffix+".npy"), allow_pickle=False, mmap_mode="r") for k in keys]
        return torch.from_numpy(np.concatenate(rows)).to(device)
    x, y = stack("_features"), stack("_targets")
    if not len(x) or len(x) != len(y):
        raise ValueError("Missing candidate labels")
    return x, y


def train(work, output, plan, name, device, epochs=20):
    fit, dev = plan["fit"], plan["development"]
    if name not in VARIANTS or len(set(fit+dev)) != len(fit)+len(dev):
        raise ValueError("Invalid verifier training split")
    x, y = examples(work, fit, device)
    vx, vy = examples(work, dev, device)
    sizes = torch.bincount(y, minlength=4).tolist()
    print(name, "training candidates by class", sizes, "development", len(vy), flush=True)
    if not all(sizes):
        raise ValueError("All four target classes are required")
    torch.manual_seed(SEED)
    model = Verifier(name == "energy").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    best, history = float("inf"), []
    for epoch in range(1, epochs+1):
        model.train()
        total = 0.
        for ids in torch.randperm(len(y), device=device).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[ids].float()), y[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()*len(ids)
        model.eval()
        with torch.no_grad():
            dev_loss = sum(F.cross_entropy(model(chunk.float()), truth, reduction="sum").item()
                           for chunk, truth in zip(vx.split(BATCH), vy.split(BATCH), strict=True))/len(vy)
        history.append(dict(epoch=epoch, train_loss=total/len(y), dev_loss=dev_loss, score=-dev_loss))
        print(name, history[-1], flush=True)
        if dev_loss < best:
            best, best_epoch = dev_loss, epoch
            atomic_torch_save(dict(state=model.state_dict(), epoch=epoch, name=name,
                                   detector=plan["detector_sha256"]), output/(name+".pt"))
        if should_stop(history, 4, "score", min_epochs=6):
            break
    write_json(output/(name+".json"), dict(history=history, best_epoch=best_epoch,
               counts=sizes, seed=SEED, development=len(vy)))
    return restore(output, name, device, plan)


def restore(output, name, device, plan):
    state = torch.load(output/(name+".pt"), map_location="cpu", weights_only=True)
    info = read_json(output/(name+".json"))
    if (name not in VARIANTS or state["name"] != name or state["epoch"] != info["best_epoch"]
            or state["detector"] != plan["detector_sha256"]):
        raise ValueError("Incompatible verifier")
    model = Verifier(name == "energy")
    model.load_state_dict(state["state"])
    return model.to(device).eval()
