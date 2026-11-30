"""Hero and item metadata from the Deadlock API assets endpoints."""
import json
import urllib.request

ASSET_URL = "https://api.deadlock-api.com/v1/assets/{}"
# The API rejects Python's default user agent (HTTP 403), so name ours
HEADERS = {"User-Agent": "bdcc-final-project/0.1 (AIM student project)"}
ASSET_NAMES = ["heroes", "items", "ranks"]


def fetch_asset(name):
    """Download one asset list (heroes, items or ranks) as Python objects."""
    request = urllib.request.Request(ASSET_URL.format(name), headers=HEADERS)
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def read_asset(spark, assets_path, name):
    """Read a saved asset JSON file from a local folder or S3 with Spark."""
    rows = spark.read.text(f"{assets_path}/{name}.json",
                           wholetext=True).collect()
    return json.loads(rows[0].value)


def hero_names(heroes):
    """Map hero ID to hero name."""
    return {hero["id"]: hero["name"] for hero in heroes}


def shop_items(items):
    """Map shop item ID to (slot, cost); abilities are left out.

    The match data records ability unlocks and shop purchases in the same
    arrays. Only items of type ``upgrade`` with a slot and a cost are things
    bought in the shop.
    """
    slots = ("weapon", "spirit", "vitality")
    return {item["id"]: (item["item_slot_type"], int(item["cost"]))
            for item in items
            if item.get("type") == "upgrade" and item.get("cost")
            and item.get("item_slot_type") in slots}
