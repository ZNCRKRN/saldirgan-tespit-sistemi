"""First supervised training stage for violence detection with a fixed split."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import time
from urllib.request import urlopen

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models.video import R3D_18_Weights, r3d_18


def matches(path, expected):
    with path.open("rb") as src:
        digest = hashlib.sha256()
        for block in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def locate(rows, roots, work, cache):
    index = defaultdict(list)
    for source, root in roots.items():
        for p in Path(root).rglob("*"):
            if p.suffix.lower() in {".mp4", ".avi", ".mkv", ".mov", ".webm", ".mpg"}:
                index[source, p.name.lower()].append(p)
    cache.mkdir(parents=True, exist_ok=True)
    for r in rows:
        if r["source"] in roots:
            paths = sorted(index[r["source"], Path(r["path"]).name.lower()])
        elif work:
            paths = [Path(work) / r["path"]]
        else:
            dest = cache / (r["sha"] + ".mp4")
            if not dest.exists() or not matches(dest, r["sha"]):
                raw_url = r["url"].replace("github.com/", "raw.githubusercontent.com/").replace("/blob/", "/")
                for attempt in range(3):
                    try:
                        with urlopen(raw_url, timeout=90) as src:
                            dest.write_bytes(src.read())
                        if not matches(dest, r["sha"]):
                            raise ValueError("İndirilen içerik kayıtla eşleşmedi: " + r["id"])
                        break
                    except OSError:
                        if attempt == 2:
                            raise
                        time.sleep(2 ** attempt)
            paths = [dest]
        r["local"] = next((str(p) for p in paths if p.is_file() and matches(p, r["sha"])), None)
        if not r["local"]:
            raise FileNotFoundError("Beklenen dosya veya içerik bulunamadı: " + r["id"])


def read_clip(cap, start, end, flip, sequential=False):
    times = np.linspace(start, end - 1, 16).round().astype(int)
    if sequential:
        for _ in range(start):
            if not cap.grab():
                raise IOError("Video başlangıçtan çözülemedi")
    else:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(times[0]))
    frames = []
    current = int(times[0]) - 1
    for t in times:
        while current < t:
            if not cap.grab():
                raise IOError("Video penceresi okunamadı")
            current += 1
        ok, frame = cap.retrieve()
        if not ok:
            raise IOError("Kare çözülemedi")
        # Resize without stretching the scene; keep the whole surveillance view.
        h, w = frame.shape[:2]
        scale = 112 / max(h, w)
        width, height = max(1, round(w * scale)), max(1, round(h * scale))
        small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        canvas = np.empty((112, 112, 3), dtype=np.uint8)
        canvas[:] = (110, 101, 97)
        x, y = (112 - width) // 2, (112 - height) // 2
        canvas[y:y + height, x:x + width] = small[:, :, ::-1]
        frames.append(canvas[:, ::-1] if flip else canvas)
    tensor = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2).float().div_(255)
    return (tensor - MEAN) / STD


MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)


class Videos(Dataset):
    def __init__(self, rows, training, seed=0):
        self.rows = rows
        self.training = training
        self.seed = seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        cap = cv2.VideoCapture(row["local"])
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if n < 1 or not np.isfinite(fps) or fps <= 0:
                raise IOError("Geçersiz video: " + row["id"])
            span = min(n, max(1, round(fps * 1.6)))
            if self.training:
                rng = random.Random(self.seed + i)
                lo, hi = rng.choice(row["intervals"]) if row.get("intervals") else (0, n)
                if not 0 <= lo < hi <= n:
                    raise ValueError(row["id"])
                span = min(span, hi - lo)
                starts = [rng.randint(lo, hi - span)]
                flip = rng.random() < 0.5
            else:
                # Score up to 12 evenly spaced windows, without consulting annotations.
                k = min(12, int(np.ceil(n / span)))
                starts = np.linspace(0, n - span, k).round().astype(int)
                flip = False
            clips = []
            for s in starts:
                try:
                    clip = read_clip(cap, int(s), int(s + span), flip)
                except (IOError, cv2.error):
                    # Some RLVS files decode fully but their seek index is unreliable.
                    cap.release()
                    cap = cv2.VideoCapture(row["local"])
                    clip = read_clip(cap, int(s), int(s + span), flip, sequential=True)
                clips.append(clip)
            return torch.stack(clips), row["label"]
        except (IOError, cv2.error) as exc:
            raise IOError(row["id"]) from exc
        finally:
            cap.release()


def metrics(predictions, threshold):
    truth = np.array([r["label"] for r in predictions], dtype=bool)
    positive = np.array([r["score"] for r in predictions]) >= threshold
    tp, fp = int((positive & truth).sum()), int((positive & ~truth).sum())
    fn, tn = int((~positive & truth).sum()), int((~positive & ~truth).sum())
    return dict(n=len(truth), tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp+tn)/len(truth),
                precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1), f1=2*tp/max(2*tp+fp+fn, 1))


def atomic_save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(records, roots, output, work=None, epochs=4, batch=6, workers=2, smoke=False, cache=None):
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle ayarlarından bir GPU seçin.")
    cv2.setNumThreads(1)
    torch.manual_seed(2209)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    rows = [dict(r) for r in records if r["split"] in {"egitim", "dogrulama"}]
    if smoke:
        # One real example of each class per source and split.
        selected = {}
        for r in rows:
            selected.setdefault((r["source"], r["split"], r["label"]), r)
        rows = list(selected.values())
    by_split = {s: [r for r in rows if r["split"] == s] for s in ("egitim", "dogrulama")}
    fit, val = by_split.values()
    for key in ("sha", "group"):
        assert not ({r[key] for r in fit} & {r[key] for r in val})
    split_id = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    print("Eğitim", len(fit), "doğrulama", len(val), "GPU", torch.cuda.get_device_name(), flush=True)
    locate(rows, roots, work, Path(cache) if cache else out.parent / "video_cache")
    last = out / "last.pt"
    model = r3d_18(weights=None if last.exists() else R3D_18_Weights.KINETICS400_V1)
    for param in model.parameters():
        param.requires_grad_(False)
    model.layer4.requires_grad_(True)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.cuda()
    optimizer = torch.optim.AdamW([{"params": model.layer4.parameters(), "lr": 3e-5},
                                   {"params": model.fc.parameters(), "lr": 3e-4}], weight_decay=1e-3)
    first, best = 0, -1.0
    if last.exists():
        saved = torch.load(last, map_location="cuda", weights_only=True)
        if saved["split_id"] != split_id:
            raise ValueError("Kayıt farklı bir veri ayrımına ait.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        first, best = saved["epoch"], saved["best_f1"]
        print("Yüklenen eğitim turu", first, flush=True)
        del saved
    counts = Counter((r["source"], r["label"]) for r in fit)
    weights = [counts[r["source"], r["label"]] ** -0.5 for r in fit]
    for epoch in range(first + 1, epochs + 1):
        rng = random.Random(2209 + epoch)
        # Every fit video is seen once, with additional draws for underrepresented strata.
        order = list(fit)
        if not smoke:
            order.extend(rng.choices(fit, weights=weights, k=len(fit)//4))
        rng.shuffle(order)
        train_data = Videos(order, True, seed=epoch * 100000)
        model.eval()
        model.layer4.train()
        model.fc.train()
        total_loss = 0.0
        for clips, labels in DataLoader(train_data, batch_size=batch, num_workers=workers):
            logits = model(clips[:, 0].cuda()).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels.float().cuda())
            if not torch.isfinite(loss):
                raise FloatingPointError("Eğitim kaybı sonlu değil")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)

        predictions = []
        model.eval()
        with torch.inference_mode():
            loader = DataLoader(Videos(val, False), batch_size=1, num_workers=0)
            for r, (clips, _) in zip(val, loader):
                scores = [model(x.cuda()).sigmoid().max().item() for x in clips[0].split(batch)]
                predictions.append(dict(id=r["id"], source=r["source"], label=r["label"],
                                        indoor_fixed=r["indoor_fixed"], score=max(scores)))
        threshold = max([x/100 for x in range(10, 91, 2)],
                        key=lambda t: (metrics(predictions, t)["f1"], -abs(t-0.5)))
        summary = metrics(predictions, threshold)
        domains = {s: metrics([p for p in predictions if p["source"] == s], threshold)
                   for s in sorted({p["source"] for p in predictions})}
        indoor = [p for p in predictions if p["source"] == "UBI" and p["indoor_fixed"]]
        report = dict(epoch=epoch, split_id=split_id, training_loss=total_loss/len(order),
                      threshold=threshold, validation=summary, by_source=domains,
                      ubi_indoor_fixed=metrics(indoor, threshold) if indoor else None, predictions=predictions)
        (out / f"validation_{epoch}.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        improved = summary["f1"] > best
        best = max(best, summary["f1"])
        state = dict(epoch=epoch, best_f1=best, threshold=threshold, split_id=split_id,
                     model=model.state_dict())
        if improved:
            atomic_save(state, out / "best.pt")
        atomic_save(dict(state, optimizer=optimizer.state_dict()), last)
        print(f"Tur {epoch}/{epochs} | kayıp {report['training_loss']:.4f} | doğrulama {summary}", flush=True)
