"""Копирование исходных учебных CSV и загрузка публичного корпуса AG News."""

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ml-root", type=Path, default=ROOT.parent / "ML_labs")
    args = parser.parse_args()
    target = ROOT / "data" / "lab1"
    target.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "lab1" / "data_manifest.json").read_text())["files"]
    for name, record in manifest.items():
        destination = target / name
        if not destination.exists():
            temporary = destination.with_suffix(".download")
            try:
                if name == "ag_news_train.csv":
                    urllib.request.urlretrieve(record["source"], temporary)
                else:
                    source = args.ml_root / name
                    if not source.is_file():
                        raise FileNotFoundError(f"Нет {source}. Укажите каталог с исходными CSV через --ml-root")
                    shutil.copyfile(source, temporary)
                if digest(temporary) != record["sha256"]:
                    raise ValueError(f"Контрольная сумма {name} отличается от исходного эксперимента")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        if digest(destination) != record["sha256"]:
            raise ValueError(f"Изменились данные {destination}; существующий файл не перезаписан")
        print(f"OK: {name}")


if __name__ == "__main__":
    main()
