"""Download the ETH/UCY split that holds out the ETH scene (about 2.8 MB).

Files come from the Trajectron++ repository. The datasets are for research use.
"""

from pathlib import Path
from urllib.request import urlopen

BASE = (
    "https://raw.githubusercontent.com/StanfordASL/Trajectron-plus-plus/master/"
    "experiments/pedestrians/raw/eth"
)
SCENES = [
    "biwi_hotel",
    "crowds_zara01",
    "crowds_zara02",
    "crowds_zara03",
    "students001",
    "students003",
    "uni_examples",
]
FILES = ["test/biwi_eth.txt"] + [
    f"{split}/{scene}_{split}.txt" for split in ("train", "val") for scene in SCENES
]


def main(root: Path = Path("data/eth")) -> None:
    for name in FILES:
        target = root / name
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(f"{BASE}/{name}", timeout=60) as response:
            content = response.read()
        target.write_bytes(content)
        print(f"{name}: {len(content)} bytes")


if __name__ == "__main__":
    main()
