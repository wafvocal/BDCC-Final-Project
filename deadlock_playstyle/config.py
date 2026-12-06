"""Settings shared by the pipeline stages."""
import os


def clock(seconds):
    """Format seconds as a match clock, e.g. 360 -> '6:00'."""
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


# Time windows. Stats arrays have ticks at 180 s, 360 s, 540 s, ... so the
# 6:00 tick is the last full snapshot inside the first eight minutes.
# Both can be overridden with environment variables for sensitivity runs.
EARLY_TICK_S = int(os.environ.get("EARLY_TICK_S", 360))  # stats snapshot
EARLY_EVENT_S = int(os.environ.get("EARLY_EVENT_S", 480))  # items, deaths
TICK_LABEL = clock(EARLY_TICK_S)
EVENT_LABEL = clock(EARLY_EVENT_S)
MIN_DURATION_S = 600  # shortest match kept (10:00)
PLAYERS_PER_TEAM = 6

# Archetype search
K_RANGE = range(2, 7)  # numbers of archetypes tried for each hero
SELECTION_ROWS = 30000  # rows per hero used to choose k
STABILITY_MIN = 0.6  # adjusted Rand index needed between half-sample fits
MIN_HERO_ROWS = 2000  # heroes with fewer filtered rows are not clustered
HERO_THREADS = 8  # heroes clustered at the same time
HERO_PARTITIONS = 16  # partitions per hero (fewer tasks per K-means pass)

# Prediction
TEST_FRACTION = 0.2
SEED = 42

# Early-game features used for clustering, in the order used everywhere.
# The four soul-source shares add up to 1, so the kill-and-assist share is
# left out (it is 1 minus the other three) to keep the features from being
# perfectly collinear, which would make the Gaussian mixture's covariance
# matrices singular.
FEATURES = [
    "souls_per_min",
    "lane_share",
    "jungle_share",
    "breakable_share",
    "player_damage_share",
    "heal_others_per_min",
    "self_heal_per_min",
    "kill_participation",
    "early_deaths",
    "weapon_spend_share",
    "spirit_spend_share",
    "first_buy_s",
]

FEATURE_LABELS = {
    "souls_per_min": "Souls per minute by 6:00",
    "lane_share": "Share of souls from lane creeps",
    "jungle_share": "Share of souls from jungle camps",
    "breakable_share": "Share of souls from breakables",
    "kill_gold_share": "Share of souls from kills and assists",
    "player_damage_share": "Share of damage dealt to heroes",
    "heal_others_per_min": "Healing and barriers on teammates per minute",
    "self_heal_per_min": "Self-healing per minute",
    "kill_participation": "Kills plus assists by 6:00",
    "early_deaths": "Deaths by 8:00",
    "weapon_spend_share": "Share of item spend on weapon items by 8:00",
    "spirit_spend_share": "Share of item spend on spirit items by 8:00",
    "first_buy_s": "Time of first shop purchase (s)",
}
