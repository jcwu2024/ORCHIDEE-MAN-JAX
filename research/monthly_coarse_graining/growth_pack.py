"""Build a local, read-back checked D4 review bundle without any fit, forcing or daily arrays."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
INDEX = "GROWTH_MANIFEST.json"
TABLES = ("METRICS", "MATCHED", "DEVELOPMENT", "RESPONSE", "FAILURES", "PAIRED_TIME", "CLUSTER")
FIGURES = ("comparison", "development", "mechanism")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def checked(path, expected):
    body = path.read_bytes()
    if digest(body) != expected:
        raise ValueError("unexpected contents of " + str(path))
    return body


def contents(root):
    data = (HERE / INDEX).read_bytes()
    manifest = json.loads(data)
    store = root / "outputs/research/monthly_coarse_graining/growth_a9103e80"
    checked(store / INDEX, digest(data))
    for name, expected in manifest["portable"].items():
        checked(HERE / name, expected)
    for name, expected in manifest["receipts"].items():
        checked(store / name, expected)
    brief, separator, _ = (HERE / "GROWTH_RESULTS.md").read_text(encoding="utf8").partition("\n## 研究资料")
    if not separator or "](" in brief:
        raise ValueError("expected a self-contained research summary")
    files = {INDEX: data}
    for key in TABLES:
        name = "GROWTH_" + key + ".tsv"
        files[name] = checked(HERE / name, manifest["portable"][name])
    view, = (key for key in manifest["receipts"] if key.startswith("viewer-") and key.endswith("/run.json"))
    index = json.loads(checked(store / view, manifest["receipts"][view]))
    if index["accepted"] != manifest["counts"]["status"]["ok"]:
        raise ValueError("viewer registration")
    files["biomass.html"] = checked((store / view).with_name("biomass.html"), index["file"])
    links = ["[逐站交互图](biomass.html)"]
    for key, label in zip(FIGURES, ("全组对比", "开发站逐站轨迹", "过程替换诊断"), strict=True):
        folder = "figure-" + key + "-01"
        record = f"{folder}/{key}.json"
        sources = json.loads(checked(store / record, manifest["receipts"][record]))["files"]
        for ext in ("pdf", "png"):
            name = key + "." + ext
            files[name] = checked(store / folder / name, sources[name])
        links.append(f"[{label}]({key}.pdf)")
    intro = "解压后用浏览器打开 biomass.html。图中可按站点、年份、入口和模型切换。"
    note = ("七份 TSV 是制表符分隔的结果表，使用 UTF-8 编码。MAE 为平均绝对误差。"
            "共同样本用 common 表示，逐对比较用 paired 表示，各自成功站用 own 表示。"
            "strict 为严格入口，signed 为允许微负日总光合并在碳账扣减的补充入口。"
            "详细过程与复算文件留在研究分支和本地结果目录。本包不含权重、训练样本或原始驱动。")
    files["README.md"] = (brief.rstrip() + "\n\n## 随包资料\n\n" + intro + "\n\n"
                          + " · ".join(links) + "\n\n" + note + "\n").encode()
    return files


def write(path, items):
    parts = dict(items)
    lines = [digest(blob) + "  " + name + "\n" for name, blob in sorted(parts.items())]
    parts["SHA256SUMS.txt"] = "".join(lines).encode()
    with ZipFile(path, "x") as output:
        for name, blob in sorted(parts.items()):
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            output.writestr(entry, blob, compress_type=ZIP_DEFLATED)
    with ZipFile(path) as back:
        if back.namelist() != sorted(parts) or any(back.read(k) != v for k, v in parts.items()):
            raise ValueError("bundle readback")
    return len(parts), path.stat().st_size, digest(path.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(*write(args.output, contents(args.root)))
