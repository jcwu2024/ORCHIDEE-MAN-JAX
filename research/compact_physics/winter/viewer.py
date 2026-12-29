"""Small offline record browser. Each displayed point comes from a pinned numeric file."""

from pathlib import Path

import numpy as np

from ..global_validation.domain_readback import require
from .records import join

# Inclusive landmarks in the same absolute, no-leap clock used for comparison.
PANELS = {
    "repeat": (
        "连续冷段",
        17520,
        [17520, 17521, 17525, 17527, 17528, 17567, 17575],
        "本站六小时气象整体移入年末六天与年初三天。比较同一时钟的两次独立积分。",
    ),
    "cross": (
        "年末冷段",
        17520,
        [17520, 17521, 17522, 17523, 17528],
        "只移入年末六天。年初恢复原驱动，气温在第一步跃升约 6.09 K。",
    ),
    "natural": (
        "原天气",
        18528,
        [18482, 18483, 18528, 18534, 18535],
        "实况中浅冰跨日，随后融化。这里的午夜在一月内。",
    ),
    "neighbor": (
        "实况过零",
        18483,
        [18483, 18485, 18534, 18535, 18536],
        "第 17734 步起，有根权的各层液水都低于萎蔫阈值。第 18536 步已全液，至窗口末仍未取水。根权为正不保证有水可取。",
    ),
    "plus": (
        "增参 10%",
        525600,
        [525600, 525601, 525605, 525606, 525607],
        "VCMAX25 增加 10%，ARJV 保持不变。年末在相变温区内，未检出水文冰。完整 JAX 的半小时参照仅有 48 步。",
    ),
    "snow319": (
        "积雪与升华",
        9538,
        [9529, 9530, 9538, 9551, 9552, 9553],
        "实际雪层。顶层微量液水跨过粒径演化的干湿开关。原逐项检验不通过。",
    ),
    "snow329": (
        "暖雪与融水",
        6091,
        [6073, 6074, 6090, 6091, 6092],
        "实际雪层，气温高于零度，未见水文冰。地表热增量严格检验不通过。",
    ),
    "warm": (
        "暖站对照",
        18791,
        [18789, 18791, 18792],
        "原驱动下两处土壤热通量超限，仍保留失败。下表展示独立连续轨迹，同前态复放另列。",
    ),
}
MM = "mm / 步"
W = "W m⁻²"


def values(x, area, snow, warm):
    """AREA is the thickness of each control volume in millimetres."""
    mc = x["moisture"] if "moisture" in x else x["mc"]

    def column(key, i=None):
        if key not in x:
            return None
        return x[key] if i is None else x[key][:, i]

    common = [
        ("首层土温", "K", x["temperature"][:, 0]),
        ("土壤热通量", W, x["soilflx"]),
        ("柱冰水当量", "mm", (mc - x["liquid"]) @ area),
        ("水文冻结比例最大值", "无量纲", x["frozen"].max(1)),
        ("入口供水 HUMREL", "无量纲", x["humrel"]),
        ("出口供水 HUMREL", "无量纲", x["exit_humrel"]),
        ("入口有根权的层数", "权重 > 0", (x["roots_in"] > 0).sum(1) if "roots_in" in x else None),
        ("出口有根权的层数", "权重 > 0", (x["roots"] > 0).sum(1)),
        ("实际 11 层取水合计", MM, x["rootsink"].sum(1) if "rootsink" in x else None),
        ("GPP", "g C m⁻² / 步", x["gpp"]),
    ]
    if not snow:
        return common if not warm else [common[1], common[0], *common[2:]]
    return [
        ("降雪", MM, x["precip_snow"]),
        ("雪水当量", "mm", x["snow_mass"]),
        ("雪盖比例", "无量纲", x["cover"]),
        ("融出", MM, x["melt"]),
        ("限后升华", MM, x["vevapsno"]),
        ("土壤补扣", MM, x["subsinksoil"]),
        ("顶层雪液水", "m", column("snowliq", 0)),
        ("顶层雪粒径", "m", column("snowgrain", 0)),
        ("地表求解温度", "K", x["skin_energy"]),
        ("限后地表温度", "K", x["surface"]),
        ("地表热增量", "J m⁻²", x["surfheat_incr"]),
        *common[:4],
    ]


def series(k, clock, val):
    if val is None:
        return [None] * len(k)
    require(len(val) == len(clock) and val.ndim == 1 and np.isfinite(val).all(), "display schema")
    j = np.searchsorted(clock, k)
    return [
        float(val[index]) if index < len(clock) and clock[index] == step else None
        for step, index in zip(k, j, strict=True)
    ]


def profile(tag, run, full, report):
    title, center, ticks, note = PANELS[tag]
    if full is None:
        _, ref, _ = run.windows()
    elif tag.startswith("snow"):
        ref = full.read("window")
    else:
        ref = join([full.read("steps-1961"), full.read("steps-1962")])
    case = run.read("window")
    k = case["clock"]
    k = k[(k >= min(ticks) - 20) & (k <= max(ticks) + 20)]
    require(all(t in k for t in ticks) and center in k and np.all(np.diff(k) == 1), "missing display interval")
    rows = []
    a, b = (values(x, run.grid.dlh * 1000, tag.startswith("snow"), tag == "warm") for x in (case, ref))
    for (name, unit, left), (key, right_unit, right) in zip(a, b, strict=True):
        require((name, unit) == (key, right_unit), "different observations")
        rows.append([name, unit, series(k, case["clock"], left), series(k, ref["clock"], right)])
    t = report["pair"]
    return dict(
        key=tag,
        title=title,
        site=run.site,
        center=center,
        marks=ticks,
        note=note,
        x=k.tolist(),
        rows=rows,
        left="Compact",
        right="完整 JAX",
        platform=t["platform"],
        over=t["steps"]["over"],
        n=t["steps"]["values"],
        limits=[t["steps"]["first"], t["steps"]["last"]],
    )


def growth(yearly):
    arms = {k: {row["year"]: row for row in yearly if row["arm"] == k} for k in ("cross", "repeat", "natural")}
    if not all(arms.values()):
        return None
    years = list(range(1961, 2011))
    rows = []
    for field, name, unit in (
        ("AGB", "年末 AGB", "Mg 干物质 ha⁻¹"),
        ("BGB", "年末 BGB", "Mg 干物质 ha⁻¹"),
        ("GPP", "年 GPP", "g C m⁻²"),
        ("NPP", "年 NPP", "g C m⁻²"),
        ("zero_GPP", "年零 GPP 日", "天"),
    ):
        gaps = [[arms[tag][y][field] - arms["natural"][y][field] for y in years] for tag in ("repeat", "cross")]
        rows.append([name, unit, *gaps])
    return dict(
        key="annual",
        title="多年后效",
        site="249.0-113.0",
        center=2010,
        marks=[1961, 1962, 1964, 1966, 1994, 1996, 2008, 2009, 2010],
        note="两种天气试验各自减去原天气，均为同一 Compact。显示整组天气改变的后效。两种情景只有前 421 日有完整 JAX 独立配对。",
        x=years,
        rows=rows,
        left="连续冷段",
        right="年末冷段",
        platform="Compact / Compact",
    )


def build(sims, meta, evidence, encode):
    content = []
    for tag in PANELS:
        entry = meta["arms"][tag]
        content.append(profile(tag, sims[entry["case"]], sims.get(entry.get("full")), evidence["runs"][tag]))
    if annual := growth(evidence["contrasts"]["yearly"]):
        content.append(annual)
    spec = encode(content).decode().replace("<", r"\u003c")
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    require(template.count("@@DATA@@") == 1, "template key")
    return template.replace("@@DATA@@", spec).encode()
