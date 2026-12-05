"""Live Android USB/ADB bridge for ClashRoyaleAgent."""

import argparse
import io
import os
import subprocess
import time
import numpy as np
import torch
from torch.distributions import Categorical
from PIL import Image

from model.agent import ClashRoyaleAgent
from model.card_cnn import CardClassifierCNN
from model.unit_detector import UnitDetectorCNN
from sim.arena import ARENA_W, ARENA_H
from sim.cards import CARDS

# Screen calibration (1260x2800)
SCREEN_W = 1260
SCREEN_H = 2800
ARENA_BOX = (70, 373, 1190, 2077)  # (left, top, right, bottom)
CARD_SLOTS = [(360, 2500), (565, 2500), (770, 2500), (975, 2500)]
EMOTE_BTN = (163, 2392)


class ADBController:
    """Persistent adb shell pipe for low-latency taps."""

    def __init__(self):
        self.proc = subprocess.Popen(
            ["adb", "shell"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )

    def tap(self, x: int, y: int) -> None:
        if self.proc.stdin:
            self.proc.stdin.write(f"input tap {x} {y}\n")
            self.proc.stdin.flush()

    def grab_frame(self) -> np.ndarray:
        raw = subprocess.check_output(["adb", "exec-out", "screencap", "-p"])
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.array(img, dtype=np.uint8)


def load_card_cnn(ckpt: str = "checkpoints/card_cnn.pt"):
    if not os.path.exists(ckpt):
        return None
    m = CardClassifierCNN(num_classes=128)
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    m.eval()
    return m


SPELL_KEYWORDS = ("arrows", "fireball", "zap", "log", "rocket", "poison", "freeze", "tornado", "lightning", "earthquake", "snowball")
CARD_LIST = sorted([f[:-4] for f in os.listdir("assets/cards") if f.endswith(".png")]) if os.path.isdir("assets/cards") else []


def match_hand_ids(frame: np.ndarray, card_cnn):
    if card_cnn is None:
        return np.array([0, 1, 2, 3, 4], dtype=np.int64), [False, False, False, False]
    crops = []
    for cx, cy in CARD_SLOTS:
        crop = Image.fromarray(frame[cy - 60 : cy + 60, cx - 50 : cx + 50]).resize((32, 40))
        arr = np.array(crop, dtype=np.float32) / 255.0
        crops.append(torch.from_numpy(arr).permute(2, 0, 1))
    with torch.no_grad():
        preds = card_cnn(torch.stack(crops)).argmax(dim=1).tolist()
    ids = []
    is_spell = []
    for p in preds:
        name = CARD_LIST[p].lower() if p < len(CARD_LIST) else ""
        matched_id = next((c.id for k, c in CARDS.items() if k.lower() in name), p % 8)
        ids.append(matched_id)
        is_spell.append(any(k in name for k in SPELL_KEYWORDS))
    ids.append(0)
    return np.array(ids, dtype=np.int64), is_spell


def load_unit_detector(ckpt: str = "checkpoints/unit_detector.pt"):
    if not os.path.exists(ckpt):
        return None
    m = UnitDetectorCNN()
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    m.eval()
    return m


def frame_to_obs(frame: np.ndarray, prev_grid: np.ndarray, card_cnn, unit_detector=None):
    """Convert raw phone frame into (grid [12, 32, 18], hand_ids [5], scalars [12])."""
    l, t, r, b = ARENA_BOX
    crop = Image.fromarray(frame[t:b, l:r]).resize((ARENA_W, ARENA_H))
    arr = np.array(crop, dtype=np.float32) / 255.0  # [32, 18, 3]

    grid = np.zeros((12, ARENA_H, ARENA_W), dtype=np.float32)
    # Red-ish = enemy, Blue-ish = ally
    grid[0] = np.clip(arr[:, :, 2] - arr[:, :, 0], 0.0, 1.0)
    grid[1] = np.clip(arr[:, :, 0] - arr[:, :, 2], 0.0, 1.0)
    # Unit roles via UnitDetectorCNN if available, else footprint density
    if unit_detector is not None:
        det_crop = Image.fromarray(frame[t:b, l:r]).resize((36, 64))
        det_t = torch.from_numpy(np.array(det_crop, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        with torch.inference_mode():
            grid[4] = unit_detector(det_t).argmax(dim=1).squeeze(0).numpy().astype(np.float32) / 6.0
    else:
        grid[4] = np.clip(grid[1] * 2.0, 0.0, 1.0)
    grid[5] = grid[0] - prev_grid[0]
    grid[6] = grid[1] - prev_grid[1]
    grid[7, 15:17, :] = 1.0
    grid[8, 1:15, :] = 1.0

    hand_ids, is_spell = match_hand_ids(frame, card_cnn)
    scalars = np.zeros(12, dtype=np.float32)

    # Read actual pink/magenta elixir bar on 1260x2800 (y=2650..2750, x=250..1050)
    bar = frame[2650:2750, 250:1050].astype(np.float32)
    pink = (bar[:, :, 0] > 130) & (bar[:, :, 2] > 130) & (bar[:, :, 1] < 150)
    col_pink = np.any(pink, axis=0)
    scalars[0] = float(np.mean(col_pink)) if len(col_pink) else 0.5
    return grid, hand_ids, scalars, is_spell


def tile_to_screen(tx: int, ty: int) -> tuple[int, int]:
    l, t, r, b = ARENA_BOX
    px = int(l + (tx + 0.5) / ARENA_W * (r - l))
    py = int(b - (ty + 0.5) / ARENA_H * (b - t))
    return px, py


def run_live(checkpoint: str, interval: float = 0.5, emote: bool = False):
    agent = ClashRoyaleAgent()
    agent.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    agent.eval()
    print(f"Loaded {checkpoint} | Running live every {interval}s (Ctrl+C to stop)")

    adb = ADBController()
    card_cnn = load_card_cnn()
    unit_detector = load_unit_detector()
    hx = torch.zeros(1, 1, agent.hidden_size)
    prev_grid = np.zeros((12, ARENA_H, ARENA_W), dtype=np.float32)
    last_emote = 0.0

    while True:
        t0 = time.time()
        frame = adb.grab_frame()
        grid, hand_ids, scalars, is_spell = frame_to_obs(frame, prev_grid, card_cnn, unit_detector)
        prev_grid = grid.copy()

        with torch.inference_mode():
            g_t = torch.from_numpy(grid).unsqueeze(0)
            h_t = torch.from_numpy(hand_ids).unsqueeze(0)
            s_t = torch.from_numpy(scalars).unsqueeze(0)
            c_log, t_log, val, hx = agent(g_t, h_t, s_t, hx)
            # Mask out grayed-out (unplayable) card slots using color saturation
            for i, (cx, cy) in enumerate(CARD_SLOTS):
                patch = frame[cy - 40 : cy + 40, cx - 40 : cx + 40].astype(np.float32)
                sat = float(np.mean(patch.max(axis=2) - patch.min(axis=2)))
                if sat < 25.0:
                    c_log[0, i] = -1e9

            c_idx = int(Categorical(logits=c_log).sample().item())
            if c_idx < 4:
                t_logits = t_log[0, c_idx].clone()
                if not is_spell[c_idx]:
                    t_logits[15:, :] = -1e9  # Keep troop placements on friendly half
                t_idx = int(t_logits.flatten().argmax().item())
                ty, tx = divmod(t_idx, ARENA_W)
                cx, cy = CARD_SLOTS[c_idx]
                px, py = tile_to_screen(tx, ty)
                adb.tap(cx, cy)
                time.sleep(0.12)
                adb.tap(px, py)
                print(f"Play Card {c_idx} at ({tx}, {ty}) | elixir={scalars[0]*10:.1f} | val={val.item():.2f}")
            else:
                print(f"WAIT | elixir={scalars[0]*10:.1f} | val={val.item():.2f}")

        if emote and (time.time() - last_emote) > 20.0:
            adb.tap(*EMOTE_BTN)
            last_emote = time.time()

        elapsed = time.time() - t0
        if elapsed < interval:
            time.sleep(interval - elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/agent_epoch_42.pt")
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--emote", action="store_true")
    args = parser.parse_args()
    run_live(checkpoint=args.checkpoint, interval=args.interval, emote=args.emote)
