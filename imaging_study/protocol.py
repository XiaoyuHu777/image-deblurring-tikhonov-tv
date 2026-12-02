"""Study design and fixed seeds, chosen before inspecting the expanded scores."""

SHAPE = (256, 256)
NOISE = (0.01, 0.05)
BLUR_SIZE = 9
BLUR_STD = 1.5
VALIDATION = {"camera": (20261106, 20261107), "coins": (20261206, 20261207)}
BASELINE = {"moon": (1101, 1102), "page": (1201, 1202), "astronaut": (1301, 1302)}
# Select for varied scene content, distinct from the tuning images.
ADDITIONAL = (
    "brick", "grass", "gravel", "coffee", "chelsea", "clock", "text",
    "horse", "rocket", "hubble_deep_field", "retina", "colorwheel",
)
ADDITIONAL_SEEDS = {name: (3101 + 10*i, 3102 + 10*i) for i, name in enumerate(ADDITIONAL)}
GRIDS = {"Tikhonov": (1e-4, 1.0), "TV": (1e-4, 0.1)}
REPEATS = 10
REPEAT_SIGMA = 0.05
REPEAT_BASE = 20270101
