"""Valorant spectator HUD reader (the "valorant" sport): reads what OCR can't
from the picture and publishes it as extra fields next to the boxes.

Fields: L1..L5 / R1..R5 are the top bar's portraits (_Agent, _Health), A1..A5 /
B1..B5 the Tab scoreboard's rows (_Agent, _Weapon, _Shield), A_Side / B_Side
are ATK or DEF, Spike_State is PLANTED or NOT PLANTED and Spike_Carrier is a
top bar slot. All readings are visual estimates of a native 16:9 HUD.

Agents and weapons are matched with the game's own icons (valorant/agents,
valorant/weapons): a new agent or weapon only needs its icon there.
"""

from collections import deque
import glob
import os

import cv2
import numpy as np

from defaults import CLEAR_BLANK
from resource_path import resource_path
from text_detection_target import (
    TextDetectionResult,
    TextDetectionTarget,
    TextDetectionTargetWithResult,
)

SPORT_KEY = "valorant"
WIDTH, HEIGHT = 1920, 1080
# the HUD is read at most this often (seconds), however often the boxes are
READ_INTERVAL = 0.25
# the icon files' names that can't be the agent's name
LABELS = {"KAYO": "KAY/O"}
PLANTED, NOT_PLANTED = "PLANTED", "NOT PLANTED"

SLOTS = [f"{side}{i}" for side in "LR" for i in range(1, 6)]
ROWS = [f"{side}{i}" for side in "AB" for i in range(1, 6)]
# (x, y, width, height) at 1920x1080
_SLOT_X = dict(
    zip(SLOTS, (443, 509, 574, 640, 707, 1169, 1235, 1301, 1367, 1433), strict=True)
)
_ROW_Y = dict(
    zip(ROWS, (356, 390, 425, 459, 493, 588, 621, 655, 690, 724), strict=True)
)
REGIONS = {"Spike_State": (900, 15, 120, 70)}
for _slot, _x in _SLOT_X.items():
    REGIONS[f"{_slot}_Agent"] = (_x, 26, 48, 47)
    REGIONS[f"{_slot}_Health"] = (_x + 2, 74, 44, 10)
    REGIONS[f"{_slot}_Spike"] = (_x - 1, 88, 50, 43)
for _row, _y in _ROW_Y.items():
    REGIONS[f"{_row}_Agent"] = (574, _y - 14, 31, 28)
    REGIONS[f"{_row}_Weapon"] = (1057, _y - 14, 115, 28)
    REGIONS[f"{_row}_Shield"] = (1175, _y - 14, 33, 28)
REGIONS["Board_Header"] = (572, 310, 777, 29)
REGIONS["A_Side"] = (576, 517, 35, 17)
REGIONS["B_Side"] = (576, 546, 35, 17)


def _crop(frame, name, pad=0):
    x, y, w, h = REGIONS[name]
    return frame[max(0, y - pad) : y + h + pad, x - pad : x + w + pad]


def _high_pass(image):
    image = image.astype(np.float32)
    return image - cv2.GaussianBlur(image, (5, 5), 0)


def _white(image, low=205, spread=45):
    lo, hi = image.min(axis=2).astype(np.int16), image.max(axis=2).astype(np.int16)
    return ((lo >= low) & (hi - lo <= spread)).astype(np.float32)


def _similarity(a, b):
    """Normalized correlation of two gray images' fine structure."""
    a, b = _high_pass(a), _high_pass(b)
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float((a * b).sum()) / norm if norm > 1e-6 else 0.0


def _dice(mask, template):
    """Best overlap (0..1) of two 0/1 masks over small shifts."""
    total = float(mask.sum() + template.sum())
    if mask.sum() < 10:
        return 0.0
    mask = cv2.copyMakeBorder(mask, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0)
    if any(t > m for t, m in zip(template.shape, mask.shape)):
        return 0.0
    hit = cv2.matchTemplate(mask, template, cv2.TM_CCORR).max()
    return min(1.0, 2 * float(hit) / total)


def _best(scores: dict[str, float], minimum: float, margin: float) -> str | None:
    """The best label, if it is good enough and clearly better than the next."""
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if not ranked or ranked[0][1] < minimum:
        return None
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < margin:
        return None
    return ranked[0][0]


def _load(folder: str, flags: int) -> list[tuple[str, np.ndarray]]:
    """[(label, image)] of a template folder; "Heavy armor__2" is "Heavy armor"."""
    images = []
    for path in sorted(glob.glob(os.path.join(folder, "*.png"))):
        name = os.path.splitext(os.path.basename(path))[0].split("__")[0]
        image = cv2.imread(path, flags)
        if image is not None:
            images.append((LABELS.get(name, name), image))
    if not images:
        raise FileNotFoundError(f"No Valorant templates in {folder}")
    return images


def _agent_templates(icons, size: int, mirrored: bool):
    """The middle of each agent's icon as the HUD draws it, high-passed."""
    templates = []
    for label, icon in icons:
        icon = icon.astype(np.float32)
        alpha = icon[..., 3:] / 255
        premultiplied = np.dstack([icon[..., :3] * alpha, alpha])
        small = cv2.resize(premultiplied, (size, size), interpolation=cv2.INTER_AREA)
        picture = small[..., :3] + 90 * (1 - small[..., 3:])
        if mirrored:
            picture = picture[:, ::-1].copy()
        middle, half = size // 2, round(size * 0.33)
        part = slice(middle - half, middle + half)
        templates.append((label, _high_pass(picture)[part, part]))
    return templates


def _match_agent(region, templates, last: str | None = None) -> str | None:
    """The agent in the region; last, the slot's agent before, is tried first
    (all the agents' icons take 10 to 20 times as long)."""
    region = _high_pass(region)

    def score(template):
        return float(cv2.matchTemplate(region, template, cv2.TM_CCORR_NORMED).max())

    if last and max(score(t) for label, t in templates if label == last) >= 0.6:
        return last
    scores: dict[str, float] = {}
    for label, template in templates:
        scores[label] = max(scores.get(label, 0.0), score(template))
    return _best(scores, 0.5, 0.1)


def estimate_health(region) -> int | None:
    """Percent of the health bar in a region with 4 px to spare on its left and
    2 on its right: the bar's place differs by a few pixels between clients."""
    width = region.shape[1] - 6
    fits = [_fit_health(region[:, dx : dx + width]) for dx in range(0, 7, 2)]
    fits = [fit for fit in fits if fit]
    if not fits:
        return None
    health = min(fits)[1]
    # a crop a little off the bar reads a full one as 94 to 98
    full = health >= 94 and any(percent == 100 for _, percent in fits)
    return 100 if full else health


def _fit_health(region, start=2, end=42) -> tuple[float, int] | None:
    """(misfit, percent) of a health bar's crop, the percent being the part
    that is filled, or None if it can't be told: fits a filled part and the
    translucent track after it, compared with the picture around the bar
    (ported from the Nexus Prime detector's health_model.py)."""
    c = cv2.resize(region, (44, 10), interpolation=cv2.INTER_LINEAR).astype(float)
    core = np.median(c[3:7], axis=0)[start:end]
    around = np.mean(c[[0, 9]], axis=0)[start:end]
    n = len(core)
    difference = np.linalg.norm(core - around, axis=1) / np.sqrt(3)
    if difference.mean() < 24:
        return None
    track = 0.59 * 245 + 0.41 * around

    def loss(value):
        return np.mean(np.minimum((core - value) ** 2, 70**2), axis=1)

    empty = loss(track)
    fits = []
    for color, bgr in (("white", (249.0,) * 3), ("red", (94.0, 94.0, 235.0))):
        full = loss(np.tile(bgr, (n, 1)))
        fits += [
            (float((full[:k].sum() + empty[k:].sum()) / n), k, color)
            for k in range(n + 1)
        ]
    cost, filled, color = min(fits)
    near = [k for fit, k, _ in fits if fit <= cost + 30]
    if color == "white" and np.mean(around.mean(axis=1) > 210) > 0.25:
        return None  # the empty track looks like the fill on a bright picture
    if cost > 625 or 100 * (max(near) - min(near)) / n > 12.5 or filled < 2:
        return None
    if np.mean(difference > 18) < 0.65:
        return None  # an edge of the picture, not a bar
    if color == "white" and filled >= n - 4:
        # the bar's rounded cap isn't missing health
        delta, light = (core - track).mean(axis=1), core.mean(axis=1)
        if delta[-2:].min() >= 15 and light[-2:].min() >= 195:
            return cost, 100
        for j in range(n - 3, n - 1):
            if (
                delta[j - 2 : j + 1].min() >= 25
                and light[j - 2 : j + 1].min() >= 200
                and delta[j + 1 :].max() <= -30
            ):
                return cost, 100
    return cost, max(1, min(100, round(100 * filled / n)))


class _HealthFilter:
    """A health value once three readings within 3 s agree."""

    def __init__(self):
        self.agent = None
        self.samples: deque = deque(maxlen=3)
        self.value: int | None = None

    def update(self, agent, health: int | None, now: float) -> int | None:
        if agent != self.agent:
            self.agent, self.value = agent, None
            self.samples.clear()
        if health is None:
            self.samples.clear()
            return None
        self.samples.append((now, health))
        values = [value for _, value in self.samples]
        if (
            len(values) < 3
            or now - self.samples[0][0] > 3.0
            or max(values) - min(values) > 6
        ):
            return None
        middle = sorted(values)[1]
        if self.value is None or abs(middle - self.value) > 4 or middle == 100:
            self.value = middle
        return self.value


class ValorantReader:
    """Reads the fields of a frame. Not thread-safe: used by the OCR thread."""

    def __init__(self):
        root = resource_path("valorant")
        icons = _load(os.path.join(root, "agents"), cv2.IMREAD_UNCHANGED)
        # the art's size on the HUD (older clients drew it a little smaller)
        self.top_agents = {
            "L": [t for size in (38, 40) for t in _agent_templates(icons, size, False)],
            "R": [t for size in (38, 40) for t in _agent_templates(icons, size, True)],
        }
        self.row_agents = [
            t for size in (31, 33) for t in _agent_templates(icons, size, False)
        ]
        self.weapons = []
        for label, icon in _load(os.path.join(root, "weapons"), cv2.IMREAD_GRAYSCALE):
            # the scoreboard draws the icon's canvas 24 px high, or 105 px wide
            scale = min(24 / icon.shape[0], 105 / icon.shape[1])
            x, y, w, h = cv2.boundingRect((icon > 128).astype(np.uint8))
            icon = icon[y : y + h, x : x + w]
            for height in range(round(h * scale) - 1, round(h * scale) + 2):
                size = (round(w * height / h), height)
                small = cv2.resize(icon, size, interpolation=cv2.INTER_AREA)
                self.weapons.append((label, (small > 110).astype(np.float32)))
        gray = cv2.IMREAD_GRAYSCALE
        self.shields = [
            (label, (image > 0).astype(np.float32))
            for label, image in _load(os.path.join(root, "shields"), gray)
        ]
        self.headers = [image for _, image in _load(os.path.join(root, "header"), gray)]
        self.sides = [
            (label.split("_")[0], _high_pass(image))
            for label, image in _load(os.path.join(root, "sides"), gray)
        ]
        planted = cv2.imread(os.path.join(root, "spike_planted.png"), gray)
        carrier = cv2.imread(os.path.join(root, "spike_carrier.png"), gray)
        if planted is None or carrier is None:
            raise FileNotFoundError(f"No Valorant spike templates in {root}")
        self.planted = planted.astype(np.float32)
        self.carrier = (carrier > 0).astype(np.float32)
        self.health = {slot: _HealthFilter() for slot in SLOTS}
        # {field: value seen last, not yet seen twice}, and what is published
        self.candidates: dict[str, str | None] = {}
        self.values: dict[str, str | None] = {}

    def read(self, frame, now: float) -> dict[str, str | None]:
        """{field: text, or None when it can't be read}. A value other than
        health counts once it is read twice in a row."""
        if frame.shape[:2] != (HEIGHT, WIDTH):
            frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        raw = self.read_frame(frame)
        for slot, health_filter in self.health.items():
            agent = raw[f"{slot}_Agent"]
            x, y, w, h = REGIONS[f"{slot}_Health"]
            bar = frame[y : y + h, x - 4 : x + w + 2]
            seen = estimate_health(bar) if agent else None
            health = health_filter.update(agent, seen, now)
            raw[f"{slot}_Health"] = None if health is None else str(health)
        for name, value in raw.items():
            if name.endswith("_Health") or value == self.candidates.get(name):
                self.values[name] = value
            self.candidates[name] = value
        return {name: self.values.get(name) for name in raw}

    def read_frame(self, frame) -> dict[str, str | None]:
        """The fields of one 1920x1080 BGR frame on its own, without health."""
        fields: dict[str, str | None] = {}
        for slot in SLOTS:
            fields[f"{slot}_Agent"] = _match_agent(
                _crop(frame, f"{slot}_Agent"),
                self.top_agents[slot[0]],
                self.values.get(f"{slot}_Agent"),
            )
        hud = any(fields.values())
        planted = self.planted_score(frame) >= 0.6
        fields["Spike_State"] = PLANTED if planted else NOT_PLANTED if hud else None
        carriers = [
            slot
            for slot in SLOTS
            if fields[f"{slot}_Agent"]
            and _dice(_white(_crop(frame, f"{slot}_Spike")), self.carrier) >= 0.7
        ]
        fields["Spike_Carrier"] = (
            carriers[0] if len(carriers) == 1 and not planted else None
        )
        fields.update(self._read_scoreboard(frame))
        return fields

    def planted_score(self, frame) -> float:
        """How much the round timer's place looks like the red spike icon. The
        icon pulses, so its shape in the redness counts, not its brightness."""
        x, y, w, h = REGIONS["Spike_State"]
        region = frame[y - 3 : y + h + 3, x - 3 : x + w + 3].astype(np.int16)
        red = region[..., 2] - np.maximum(region[..., 0], region[..., 1])
        red = np.clip(red, 0, 255).astype(np.float32)
        if red.max() < 40:
            return 0.0  # nothing red: a correlation would only compare noise
        return float(cv2.matchTemplate(red, self.planted, cv2.TM_CCOEFF_NORMED).max())

    def _read_scoreboard(self, frame) -> dict[str, str | None]:
        fields: dict[str, str | None] = dict.fromkeys(
            [f"{row}_{kind}" for row in ROWS for kind in ("Agent", "Weapon", "Shield")]
            + ["A_Side", "B_Side"]
        )
        header = cv2.cvtColor(_crop(frame, "Board_Header"), cv2.COLOR_BGR2GRAY)
        header = cv2.resize(header, (400, 24))
        if max(_similarity(header, known) for known in self.headers) < 0.55:
            return fields  # the Tab scoreboard isn't open
        for row in ROWS:
            agent = _match_agent(
                _crop(frame, f"{row}_Agent", 4),
                self.row_agents,
                self.values.get(f"{row}_Agent"),
            )
            if agent is None:
                continue
            fields[f"{row}_Agent"] = agent
            weapon = _white(_crop(frame, f"{row}_Weapon"), 170, 85)
            last = self.values.get(f"{row}_Weapon")
            known = [t for label, t in self.weapons if label == last]
            # 0.9: no other weapon's icon comes that close
            if known and max(_dice(weapon, t) for t in known) >= 0.9:
                fields[f"{row}_Weapon"] = last
            else:
                fields[f"{row}_Weapon"] = self._best_mask(
                    weapon, self.weapons, 0.8, 0.05
                )
            shield = cv2.resize(_crop(frame, f"{row}_Shield"), (40, 32))
            fields[f"{row}_Shield"] = self._best_mask(
                _white(shield, 170, 85), self.shields, 0.66, 0.1
            )
        sides = {}
        for name in ("A_Side", "B_Side"):
            label = cv2.cvtColor(_crop(frame, name, 2), cv2.COLOR_BGR2GRAY)
            label = _high_pass(cv2.resize(label, (80, 40)))
            scores: dict[str, float] = {}
            for side, known in self.sides:
                found = cv2.matchTemplate(label, known, cv2.TM_CCORR_NORMED).max()
                scores[side] = max(scores.get(side, 0.0), float(found))
            sides[name] = _best(scores, 0.5, 0.12)
        if set(sides.values()) == {"ATK", "DEF"}:
            fields.update(sides)
        return fields

    @staticmethod
    def _best_mask(mask, templates, minimum, margin) -> str | None:
        scores: dict[str, float] = {}
        for label, template in templates:
            scores[label] = max(scores.get(label, 0.0), _dice(mask, template))
        return _best(scores, minimum, margin)


class ValorantFields:
    """The reader's fields as boxes with a reading, for the outputs."""

    def __init__(self):
        self.reader = ValorantReader()
        self.targets: dict[str, TextDetectionTarget] = {}
        self.last_read: float | None = None
        self.pairs: list = []

    def read(self, frame, now: float):
        """[(box, its reading)]. A field that can't be read goes blank after
        a moment, so no output keeps a dead player's health."""
        if self.last_read is not None and 0 <= now - self.last_read < READ_INTERVAL:
            return self.pairs
        self.last_read = now
        scale_x, scale_y = frame.shape[1] / WIDTH, frame.shape[0] / HEIGHT
        state = TextDetectionTargetWithResult.ResultState
        pairs = []
        for name, text in self.reader.read(frame, now).items():
            if name not in self.targets:
                x, y, w, h = REGIONS.get(name, REGIONS["Spike_State"])
                self.targets[name] = TextDetectionTarget(
                    x * scale_x,
                    y * scale_y,
                    w * scale_x,
                    h * scale_y,
                    name,
                    {"is_custom": True, "clear_value": CLEAR_BLANK},
                )
            reading = TextDetectionResult(
                text or "", state.Success if text else state.Empty
            )
            pairs.append((self.targets[name], reading))
        self.pairs = pairs
        return pairs
