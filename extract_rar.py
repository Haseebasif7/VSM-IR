import os
import shutil
import subprocess
import sys


def extract_rar(rar_path: str, extract_to: str) -> None:

    if shutil.which("bsdtar") is not None:
        os.makedirs(extract_to, exist_ok=True)
        subprocess.run(["bsdtar", "-xf", rar_path, "-C", extract_to], check=True)
        return

if __name__ == "__main__":
    extract_rar("Trump_Speech.rar", "data")

