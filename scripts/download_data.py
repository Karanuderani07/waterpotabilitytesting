"""Download the Kaggle water potability dataset into data/raw/.

Needs Kaggle credentials (~/.kaggle/kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY).
Alternatively download water_potability.csv by hand and drop it in data/raw/.
"""

import subprocess
import sys
from pathlib import Path

dest = Path("data/raw")
dest.mkdir(parents=True, exist_ok=True)
subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "kaggle"],
)
subprocess.check_call(
    ["kaggle", "datasets", "download", "-d", "adityakadiwal/water-potability",
     "-p", str(dest), "--unzip"]
)
print("saved to", dest / "water_potability.csv")
