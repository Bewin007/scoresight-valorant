"""The Valorant HUD reader (src/valorant.py), on a HUD drawn from its icons."""

import cv2
import numpy as np
import pytest

pytest.importorskip("tesserocr")  # camera_thread imports the OCR pipeline

import valorant  # noqa: E402
from camera_info import CameraInfo  # noqa: E402
from camera_thread import TimerThread  # noqa: E402
from resource_path import resource_path  # noqa: E402
from storage import store_data  # noqa: E402
from text_detection_target import TextDetectionTargetWithResult  # noqa: E402
from valorant import REGIONS, ROWS, SLOTS, ValorantFields, ValorantReader  # noqa: E402

SUCCESS = TextDetectionTargetWithResult.ResultState.Success
TEAM = ["Astra", "Sage", "Reyna", "Killjoy", "Jett"]
OTHERS = ["Jett", "Cypher", "Sova", "KAYO", "Omen"]


def icon(*path, flags=cv2.IMREAD_GRAYSCALE):
    image = cv2.imread(resource_path("valorant", *path), flags)
    assert image is not None, path
    return image


def paste(frame, x, y, color, alpha):
    h, w = alpha.shape[:2]
    area = frame[y : y + h, x : x + w]
    alpha = alpha.astype(np.float32).reshape(h, w, 1) / 255
    area[:] = (area * (1 - alpha) + np.asarray(color) * alpha).astype(np.uint8)


def paste_agent(frame, name, x, y, size, mirrored=False):
    art = icon("agents", f"{name}.png", flags=cv2.IMREAD_UNCHANGED)
    art = cv2.resize(art, (size, size), interpolation=cv2.INTER_AREA)
    if mirrored:
        art = art[:, ::-1]
    paste(frame, x, y, art[..., :3], art[..., 3])


def draw_hud(planted=False, brightness=1.0, dead=(), carrier=None, health=None):
    frame = np.full((1080, 1920, 3), 70, np.uint8)
    for slot, name in zip(SLOTS, TEAM + OTHERS):
        if slot in dead:
            continue
        x, y, _, _ = REGIONS[f"{slot}_Agent"]
        paste_agent(frame, name, x + 3, y + 5, 40, mirrored=slot[0] == "R")
        x, y, w, h = REGIONS[f"{slot}_Health"]
        filled = round(w * (health or {}).get(slot, 100) / 100)
        frame[y + 2 : y + h - 2, x : x + w] = 175
        frame[y + 2 : y + h - 2, x : x + filled] = 249
    if carrier:
        x, y, w, h = REGIONS[f"{carrier}_Spike"]
        mask = cv2.resize(icon("spike_carrier.png"), (w, h))
        frame[y : y + h, x : x + w][mask > 128] = 250
    if planted:
        x, y, _, _ = REGIONS["Spike_State"]
        shape = icon("spike_planted.png") * brightness
        paste(frame, x, y, (0, 0, 255), shape)
    else:
        cv2.putText(
            frame, "1:08", (925, 65), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,) * 3, 3
        )
    return frame


def draw_scoreboard(frame, weapons, left="ATK", right="DEF"):
    def gray(image, name):
        x, y, w, h = REGIONS[name]
        frame[y : y + h, x : x + w] = cv2.resize(image, (w, h))[..., None]

    gray(icon("header", "scoreboard__1.png"), "Board_Header")
    gray(icon("sides", f"{left}_0_{'B' if left == 'ATK' else 'A'}.png"), "A_Side")
    gray(icon("sides", f"{right}_0_{'B' if right == 'ATK' else 'A'}.png"), "B_Side")
    for row, agent, weapon in zip(ROWS, TEAM + OTHERS, weapons):
        x, y, _, _ = REGIONS[f"{row}_Agent"]
        paste_agent(frame, agent, x, y - 1, 33)
        art = icon("weapons", f"{weapon}.png")
        scale = min(24 / art.shape[0], 105 / art.shape[1])
        art = cv2.resize(art, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        x, y, _, _ = REGIONS[f"{row}_Weapon"]
        paste(frame, x + 4, y + 2, (255, 255, 255), art)
    return frame


@pytest.fixture(scope="module")
def shared_reader():
    return ValorantReader()


@pytest.fixture
def reader(shared_reader):
    shared_reader.values, shared_reader.candidates = {}, {}
    shared_reader.health = {slot: valorant._HealthFilter() for slot in SLOTS}
    return shared_reader


def test_agents_are_read_on_both_sides(reader):
    fields = reader.read_frame(draw_hud())
    assert [fields[f"{slot}_Agent"] for slot in SLOTS] == [
        valorant.LABELS.get(name, name) for name in TEAM + OTHERS
    ]


@pytest.mark.parametrize("brightness", [0.4, 0.7, 1.0])  # the icon pulses
def test_spike_planted(reader, brightness):
    fields = reader.read_frame(draw_hud(planted=True, brightness=brightness))
    assert fields["Spike_State"] == "PLANTED"


def test_spike_not_planted_and_its_carrier(reader):
    fields = reader.read_frame(draw_hud(carrier="L3"))
    assert fields["Spike_State"] == "NOT PLANTED"
    assert fields["Spike_Carrier"] == "L3"


def test_red_scenery_is_not_a_planted_spike(reader):
    frame = draw_hud()
    x, y, w, h = REGIONS["Spike_State"]
    frame[y : y + h, x + 50 : x + w] = (20, 40, 220)
    assert reader.read_frame(frame)["Spike_State"] == "NOT PLANTED"


def test_nothing_is_read_without_the_hud(reader):
    noise = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), np.uint8)
    for frame in (np.zeros((1080, 1920, 3), np.uint8), noise):
        assert not any(reader.read_frame(frame).values())


def test_scoreboard(reader):
    weapons = "Phantom Vandal Operator Sheriff Classic".split()
    weapons += "Warden Guardian Odin Judge Spectre".split()
    fields = reader.read_frame(draw_scoreboard(draw_hud(), weapons))
    assert [fields[f"{row}_Weapon"] for row in ROWS] == weapons
    assert (fields["A_Side"], fields["B_Side"]) == ("ATK", "DEF")
    closed = reader.read_frame(draw_hud())
    assert closed["A1_Weapon"] is None and closed["A_Side"] is None


def test_health_needs_three_agreeing_readings(reader):
    frame = draw_hud(health={"L2": 50})
    readings = [reader.read(frame, i * 0.5) for i in range(4)]
    assert readings[1]["L2_Health"] is None
    assert int(readings[3]["L2_Health"]) == pytest.approx(50, abs=6)
    assert readings[3]["L1_Health"] == "100"


def test_a_value_counts_once_it_is_read_twice(reader):
    for i in range(2):
        reader.read(draw_hud(), i)
    planted = draw_hud(planted=True)
    assert reader.read(planted, 2)["Spike_State"] == "NOT PLANTED"
    assert reader.read(planted, 3)["Spike_State"] == "PLANTED"


def test_a_720p_picture_is_read_and_its_boxes_scaled():
    fields = ValorantFields()
    frame = cv2.resize(draw_hud(), (1280, 720), interpolation=cv2.INTER_AREA)
    for i in range(2):
        pairs = fields.read(frame, i)
    readings = {target.name: (target, reading.text) for target, reading in pairs}
    target, text = readings["L2_Agent"]
    assert text == "Sage"
    assert target.x() == pytest.approx(REGIONS["L2_Agent"][0] * 1280 / 1920)


# --- in the capture thread ---------------------------------------------------


@pytest.fixture
def play(memory_storage):
    """play(frame, now) -> {field: result} published for it."""
    thread = TimerThread(
        CameraInfo("test", "test", "x", CameraInfo.CameraType.FILE), memory_storage
    )
    published = []
    thread.ocr_result_signal.connect(published.append)

    def _play(frame, now):
        published.clear()
        thread._clock = lambda: now
        thread.run_ocr_cycle(frame, now)
        return {result.name: result for result in published[-1]} if published else {}

    yield _play
    thread.cleanup()


def test_the_sport_turns_the_reader_on_and_off(play):
    assert play(draw_hud(), 1) == {}
    store_data("scoresight.json", "sport", "valorant")
    play(draw_hud(), 2)
    results = play(draw_hud(), 3)  # without any box
    assert results["L1_Agent"].result == "Astra"
    assert results["L1_Agent"].result_state == SUCCESS
    store_data("scoresight.json", "sport", "none")
    assert play(draw_hud(), 4) == {}


def test_a_dead_players_fields_go_blank(play):
    store_data("scoresight.json", "sport", "valorant")
    for now in range(1, 5):
        alive = play(draw_hud(), now)
    assert alive["R1_Health"].result == "100"
    for now in range(5, 12):
        dead = play(draw_hud(dead=("R1",)), now)
    assert dead["R1_Health"].result == dead["R1_Agent"].result == ""
    # a good (empty) reading: the outputs clear the old value
    assert dead["R1_Health"].result_state in (
        SUCCESS,
        TextDetectionTargetWithResult.ResultState.SameNoChange,
    )
    assert dead["R2_Health"].result == "100"
