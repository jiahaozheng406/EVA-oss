"""Compute auditable aggregate metrics from full episodes, never frames."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from . import OUT
from .atlas import ROOT as SCALE
from .axis_trials import ROOT as ABLATION
from .bench import ORDINARY, ROOT, SPLIT, STRESS
from .challenge import DUAL
from .challenge import ROOT as EXTRA
from .dataset import DATA, load, read, save, table
from .deploy import TITLES
from .features import ACTORS
from .grip_bench import ROOT as GRASP
from .incline_bench import CONDITIONS
from .incline_bench import DEST as INCLINE
from .incline_check import DEST as RECHECK
from .mono_bench import ROOT as MONO
from .near import GAPS, LIMIT
from .near import ROOT as NEAR
from .optics_bench import DEST as LIGHT
from .pair_data import EXTRA as HOLDOUT
from .pair_data import ROOT as PAIRS
from .policy import SEEDS
from .precision import ENGAGE_MM
from .sketch_bench import BANDS
from .sketch_bench import ROOT as SKETCH
from .stencil_bench import GROUPS
from .stencil_bench import ROOT as PATTERN
from .tight import GAPS_NEW
from .tight import ROOT as TIGHT
from .tracking_bench import ROOT as TRACKING

LABELS = {
  "tracking": "动态配对 · 全部图案",
  "tracking_late": "动态配对 · 接近途中滑动",
  "tracking_early": "动态配对 · 起步前滑动",
  "tracking_static": "动态配对 · 静止对照",
  "mono": "同色拼片 · 无颜色提示",
  "mono_light": "同色拼片 · 强光干扰",
  "mono_one": "同色拼片 · 主视角缺失一半",
  "sketch": "自绘拼片 · 全部取放",
  "sketch_small": "自绘拼片 · 转动 6° 至 29°",
  "sketch_medium": "自绘拼片 · 转动 35° 至 55°",
  "sketch_wide": "自绘拼片 · 转动 60° 至 80°",
  "sketch_quarter": "自绘拼片 · 转动 85° 至 108°",
  "sketch_light": "自绘拼片 · 强光干扰",
  "axis": "六轴消融 · 独立场景",
  "recheck_light": "斜面复测 · 强光干扰",
  "recheck_normal": "斜面复测 · 正常光照",
  "scale": "固定姿态 · 形状与尺寸",
  "negative_scale": "固定姿态 · 不适合吸附",
  "incline": "斜面转平放 · 非零坡度",
  **{
    name: ("斜面 · 光照变化 6°" if noise == "light" else f"斜面 · 托盘 {angle:g}°")
    for name, angle, noise in CONDITIONS
  },
  "pattern_all": "看图归位 · 全部条件",
  "pattern": "看图归位 · 常规",
  "pattern_light": "看图归位 · 光照变化",
  "pattern_move": "看图归位 · 偏移与滑动",
  "tight": "紧邻复测 · 全部间距",
  **{f"tight{g:g}": f"紧邻复测 · 间距 {g:g} mm" for g in GAPS_NEW},
  "near": "紧邻取放 · 全部间距",
  **{f"near{g:g}": f"紧邻取放 · 间距 {g:g} mm" for g in GAPS},
  "shelf": "食品参数 · 标准台面",
  "shelf_motion": "食品参数 · 偏移与滑动",
  "motion": "独立复测 · 偏移与滑动",
  "shelf_all": "食品参数 · 全部场景",
  "exposure": "独立光照复测 · 颜色与视觉网络",
  "reference": "独立标准复测 · 颜色与视觉网络",
  "regular": "单件 · 常规合计",
  "known": "单件 · 已见形状",
  "new_shape": "单件 · 未见形状",
  "new_size": "单件 · 未见尺寸",
  "light": "光照扰动",
  "payload": "低真空重载",
  "drift": "相机偏移",
  "slide": "拍照后滑动",
  "combined": "相机偏移与滑动",
  "reject": "不可吸物体 · 拒抓",
  "stress": "五类扰动合计",
  "plain": "双件 · 常规",
  "mix": "双件 · 偏移与滑动",
  "glare": "双件 · 光照扰动",
  "offset": "双件 · 相机偏移",
  "dual": "双件 · 全部场景",
  "unseen_pair": "双件 · 未训练组合",
  "seen_pair": "双件 · 已训练组合",
  "desk": "桌面收纳 · 常规",
  "puzzle": "异形拼放 · 常规",
  "sort": "底色分拣 · 常规",
}


def number(r, k):
  return None if r.get(k) in ("", None) else float(r[k])


def quant(x, p=50):
  arr = [v for v in x if v is not None]
  return round(float(np.percentile(arr, p)), 6) if arr else None


def wilson(k, n):
  z = 1.95996398454
  p = k / n
  y = 1 + z * z / n
  r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
  return [round(float((p + z * z / (2 * n) + j * r) / y), 6) for j in (-1, 1)]


def win(r):
  if r["split"] == "reject":
    return int(r["state"] == "no_seal" and int(r["planned"]) == 0 and int(r["n"]) == 0)
  return int(r["success"])


def summ(rows):
  n = len(rows)
  ok = sum(map(win, rows))
  goal = 2 if rows[0]["task"] == "pair" else 1
  complete = [r for r in rows if int(r["success"])]

  def hits(k):
    return sum(int(r[k]) == goal for r in rows)

  def vals(key, data=None):
    return [number(r, key) for r in (rows if data is None else data)]

  def metric(key):
    return quant(vals(key, complete))

  return dict(
    n=n,
    ok=ok,
    ci=wilson(ok, n),
    seen=hits("seen"),
    planned=hits("planned"),
    picked=hits("picked"),
    lifted=hits("lifted"),
    read=hits("read"),
    landed=hits("landed"),
    vision=hits("vision_verify"),
    states=dict(Counter(r["state"] for r in rows)),
    mm=metric("placement_mm"),
    p95=quant(vals("placement_mm", complete), 95),
    yaw=metric("angle_deg"),
    move=metric("travel_deg"),
    seconds=metric("seconds"),
    energy=metric("energy_j"),
    calls=metric("physical_calls"),
    policy_ms=metric("policy_ms"),
    corrected=metric("q_correction"),
    first_shift=metric("first_shift_mm"),
    max_second_displacement=quant(vals("first_shift_mm", complete), 100),
    slope_normal=quant(vals("normal_error")),
    slope_normal95=quant(vals("normal_error"), 95),
    j5_pick_min=quant(vals("j5_pick"), 0),
    j5_pick_max=quant(vals("j5_pick"), 100),
    pixel_net=sum(r.get("vision_source") in ("net", "region") for r in rows),
    align_deg=quant(vals("normal_alignment")),
    alignment_95=quant(vals("normal_alignment"), 95),
    goal_count=sum(int(r.get("goal_ok", 0)) for r in rows),
    goal_mm=quant(vals("goal_error")),
    overlap=metric("final_overlap"),
    registered_turn=quant(vals("delta_error")),
    bottom_iou=metric("check0"),
    second_view=sum(int(r.get("extra_views", 0) or 0) for r in rows),
    verified=sum(
      int(r.get("checked", 0) or 0) == 2 and int(r["success"]) for r in rows
    ),
    refined=metric("max_refine"),
    first_drift=quant(vals("proof_shift")),
    first_drift95=quant(vals("proof_shift"), 95),
    bias_max=quant(vals("bias_nm"), 100),
    clears=sum(int(r.get("cleared", 0)) for r in rows),
    straight=quant(vals("straight_s", [r for r in rows if int(r.get("cleared", 0))])),
    max_lateral=quant(
      vals("lateral_mm", [r for r in rows if int(r.get("cleared", 0))]), 100
    ),
    vetoes=sum(int(r.get("vetoes", 0)) for r in rows),
    independent_axes=sum(
      all(float(r[f"j{i}_range"]) > 1.0 for i in range(1, 7)) for r in complete
    ),
    axes=[metric(f"j{i}_range") for i in range(1, 7)],
    warning=sum(int(r["warnings"]) > 0 for r in rows),
    collisions=sum(int(r["collisions"]) > 0 for r in rows),
    changes=sum(int(r["delayed"]) for r in rows),
    registered=sum(int(r["calibrated"]) > 0 for r in rows),
    inhand=sum(int(r.get("refit", 0)) for r in rows),
    worst_depth=quant(vals("penetration_mm", complete), 100),
  )


def matched(a, b):
  """Within-scene discordances, paired percentile bootstrap and paired errors."""
  rm = {int(x["seed"]): x for x in b}
  if len(rm) != len(b) or len(rm) != len(a):
    raise ValueError("Unmatched scenes")
  keys = [rm[int(r["seed"])] for r in a]
  if any(x["feed"] != y["feed"] for x, y in zip(a, keys)):
    raise ValueError("Different camera frames")
  diff = np.array([win(x) - win(y) for x, y in zip(a, keys)])
  n = len(a)
  c1 = int(sum(diff == 1))
  c2 = int(sum(diff == -1))
  rng = np.random.default_rng(16901)
  samples = rng.multinomial(n, [c1 / n, c2 / n, 1 - (c1 + c2) / n], size=10000)
  s = (samples[:, 0] - samples[:, 1]) / n
  joint = [(x, y) for x, y in zip(a, keys) if int(x["success"]) and int(y["success"])]

  def med(k):
    return quant([float(x[k]) - float(y[k]) for x, y in joint])

  return dict(
    n=n,
    win=c1,
    loss=c2,
    both=len(joint),
    diff=round(float(diff.mean()), 6),
    interval=[quant(s, 2.5), quant(s, 97.5)] if c1 + c2 else None,
    placed_delta=med("placement_mm"),
    time_delta=med("seconds"),
    compute_delta=med("policy_ms"),
    energy_delta=med("energy_j"),
  )


def group(name, rows):
  methods = defaultdict(list)
  for r in rows:
    methods[r["method"]].append(r)
  out = {k: summ(v) for k, v in methods.items()}
  pairs = {
    a + "/" + b: matched(methods[a], methods[b]) for a, b in combinations(out, 2)
  }
  if name in ("scale", "negative_scale"):
    for item in out.values():
      item["ci"] = [None, None]
    for item in pairs.values():
      item["interval"] = None
  return dict(label=LABELS[name], items=out, paired=pairs)


def check_colors(rows):
  sets = defaultdict(list)
  for r in rows:
    sets[int(r["seed"])].append(r)
  results = []
  for seed, g in sorted(sets.items()):
    if sorted(int(q["route_expected"]) for q in g) != [0, 1, 2]:
      raise ValueError("Color triplet")
    results.append(
      dict(
        seed=seed,
        kind=g[0]["kind"],
        scale=float(g[0]["scale"]),
        same_feed=int(len({r["feed"] for r in g}) == 1),
        same_prefix=int(len({r["first4"] for r in g}) == 1),
        different=int(len({r["actions_hash"] for r in g}) == 3),
        correct=int(all(int(x["success"]) for x in g)),
      )
    )
  assert len(results) == 60
  table(OUT / "color_triplets.csv", results)
  return dict(
    total=len(results),
    attempted=len(rows),
    ok=sum(int(r["success"]) for r in rows),
    **{
      k: sum(r[k] for r in results)
      for k in ("same_feed", "same_prefix", "different", "correct")
    },
  )


def repeats(first, others):
  sets = defaultdict(list)
  for n in SEEDS[1:]:
    for row in others:
      if int(row["init"]) == n:
        sets[row["method"], n].append(row)
  out = {}
  for m in sorted({v[0] for v in sets}):
    ids = {int(r["seed"]) for r in sets[m, 47]}
    common = [r for r in first if r["method"] == m and int(r["seed"]) in ids]
    out[m] = {31: summ(common)}
    for n in SEEDS[1:]:
      matched(common, sets[m, n])
      out[m][n] = summ(sets[m, n])
  return out


def main(*, destination=OUT):
  single = read(ROOT / "main" / "results.csv") + read(
    EXTRA / "transfer" / "results.csv"
  )
  dual = read(EXTRA / "dual" / "results.csv")
  regular = [x for x in single if x["split"] in ORDINARY]
  stress = [x for x in single if x["split"] in STRESS]
  axes = read(ABLATION / "results.csv")
  core = {"regular": regular, "axis": axes}
  core.update({d: [x for x in single if x["split"] == d] for d in SPLIT})
  core["stress"] = [
    x for x in stress if x["method"] in {r["method"] for r in core["light"]}
  ]
  core["dual"] = dual
  core.update({d: [x for x in dual if x["split"] == d] for d in DUAL})
  for label, novel in (("unseen_pair", True), ("seen_pair", False)):
    core[label] = [
      r for r in dual if (int(r["shard"].split("_")[0]) in HOLDOUT) == novel
    ]
  for label in ("desk", "puzzle", "sort"):
    core[label] = [x for x in regular if x["task"] == label]
  optics = read(LIGHT / "results.csv")
  pantry = read(EXTRA / "shelf" / "results.csv")
  core["shelf_all"] = pantry
  for d in ("shelf", "shelf_motion"):
    core[d] = [r for r in pantry if r["split"] == d]
  for d in ("exposure", "reference", "motion"):
    core[d] = [r for r in optics if r["split"] == d]
  rank_single = read(GRASP / "single.csv")
  rank_pair = read(GRASP / "pair.csv")
  core["regular"] = core["regular"] + [r for r in rank_single if r["split"] != "reject"]
  for k in (*ORDINARY, "reject"):
    core[k] = core[k] + [r for r in rank_single if r["split"] == k]
  for k in ("plain", "shelf"):
    core[k] = core[k] + [r for r in rank_pair if r["split"] == k]
  near = read(NEAR / "results.csv")
  core["near"] = near
  for gap in GAPS:
    core[f"near{gap:g}"] = [r for r in near if float(r["true_gap"]) == gap]
  tight = read(TIGHT / "results.csv")
  core["tight"] = tight
  for gap in GAPS_NEW:
    core[f"tight{gap:g}"] = [r for r in tight if float(r["true_gap"]) == gap]
  scenes = read(PATTERN / "results.csv")
  core["pattern_all"] = scenes
  for k in GROUPS:
    core[k] = [r for r in scenes if r["split"] == k]
  surface = read(SCALE / "results.csv")
  core["scale"] = [x for x in surface if x["split"] == "scale"]
  core["negative_scale"] = [x for x in surface if x["split"] == "reject"]
  incline = read(INCLINE / "results.csv")
  base_slope = [r for r in incline if r["init"] == "31"]
  core["incline"] = [
    r for r in base_slope if r["noise"] == "normal" and float(r["slope"]) > 0
  ]
  for name, angle, noise in CONDITIONS:
    core[name] = [r for r in base_slope if r["split"] == name]
  retest = read(RECHECK / "results.csv")
  for name in ("recheck_light", "recheck_normal"):
    core[name] = [r for r in retest if r["split"] == name]
  mono = read(MONO / "results.csv")
  core["mono"] = [r for r in mono if r["camera"] == "clear"]
  core["mono_light"] = [r for r in core["mono"] if r["noise"] == "light"]
  core["mono_one"] = [r for r in mono if r["camera"] == "one"]
  sensor_checks = {}
  for condition in ("one", "both"):
    view = [r for r in mono if r["camera"] == condition and r["method"] == "mono"]
    blind = [
      r for r in mono if r["camera"] == condition and r["method"] == "mono_no_check"
    ]
    no = [r for r in mono if r["camera"] == condition and r["method"] == "mono_once"]
    assert len(view) == len(blind) == len(no) == 16
    sensor_checks[condition] = dict(
      n=len(view),
      checked=sum(int(r["checked"]) == 2 and int(r["success"]) for r in view),
      before=sum(int(r["n"]) < 4 for r in view),
      overload=sum(r["state"] == "overload" and int(r["n"]) < 4 for r in view),
      completed_prefix=sum(int(r["n"]) >= 4 for r in view),
      switch=sum(int(r["extra_views"]) for r in view),
      prefix=sum(
        v["prefix"] == q["prefix"] == t["prefix"]
        and v["seed"] == q["seed"] == t["seed"]
        for v, q, t in zip(view, no, blind)
      ),
      raw=quant([number(r, "initial_check") for r in view]),
      after=quant([number(r, "check0") for r in view]),
      hold=sum(
        r["state"] == "bottom_shape"
        and int(r["n"]) == 4
        and int(r["held"]) == 1
        and int(r["vented"]) == 0
        for r in view
      ),
      blind=sum(int(r["success"]) for r in blind),
      no=sum(int(r["success"]) for r in no),
    )
  tracking = read(TRACKING / "results.csv")
  core["tracking"] = tracking
  for phase in ("late", "early", "static"):
    core["tracking_" + phase] = [r for r in tracking if r["split"] == phase]
  custom = read(SKETCH / "results.csv")
  primary = [r for r in custom if r["split"] in BANDS and r["init"] == "31"]
  core["sketch"] = primary
  for key in BANDS:
    core["sketch_" + key] = [r for r in primary if r["split"] == key]
  core["sketch_light"] = [r for r in primary if r["noise"] == "light"]
  stops = {}
  for group_name, reason in [("ambiguous", "unmatched"), ("ribbon", "no_seal")]:
    controls = defaultdict(list)
    for r in custom:
      if r["split"] == group_name:
        controls[r["method"]].append(r)
    stops[group_name] = {
      method: dict(
        n=len(rows),
        untouched=sum(int(v["n"]) == 0 for v in rows),
        identified=sum(v["state"] == reason and int(v["n"]) == 0 for v in rows),
      )
      for method, rows in controls.items()
    }
  book = dict(
    sensors=sensor_checks,
    monitoring={
      key: dict(
        n=len(rows) // 3,
        valid=sum(int(r["monitor"]) for r in rows if r["method"] == "track"),
        earlier=sum(r["refresh"] == "2" for r in rows if r["method"] == "track"),
        later=sum(r["refresh"] == "3" for r in rows if r["method"] == "track"),
        equal=len(
          {(v["seed"], v.get("prefix_sha")) for v in rows if v["monitor"] == "1"}
        ),
        true_mm=quant(
          [number(r, "true_shift") for r in rows if r["method"] == "track"]
        ),
        additional_s=quant(
          [number(r, "overhead") for r in rows if r["method"] == "track"]
        ),
        chosen_deg=quant(
          [number(r, "replan_deg") for r in rows if r["method"] == "track"]
        ),
      )
      for key, rows in core.items()
      if key.startswith("tracking")
    },
    draw_stops=stops,
    draw_repeat=repeats(primary, [r for r in custom if r["init"] != "31"]),
    slope_models=[
      load(INCLINE.parent / "models" / str(s) / "result.json") for s in SEEDS
    ],
    repeat_slope=repeats(base_slope, [r for r in incline if r["init"] != "31"]),
    gap_fine=ENGAGE_MM,
    switch=load(PATTERN / "switches.json"),
    gap_limit=LIMIT,
    input_diagnostic=load(OUT / "intervention" / "metrics.json"),
    groups={k: group(k, g) for k, g in core.items()},
    repeat=repeats(single, read(ROOT / "repeat" / "results.csv")),
    repeat_dual=repeats(dual, read(EXTRA / "robust" / "results.csv")),
    counter=check_colors(read(ROOT / "counter" / "results.csv")),
  )
  book["attempts"] = {
    name: load(p / name / "protocol.json")["rollouts" if p == EXTRA else "runs"]
    for name, p in [
      ("main", ROOT),
      ("repeat", ROOT),
      ("counter", ROOT),
      ("dual", EXTRA),
      ("transfer", EXTRA),
      ("robust", EXTRA),
      ("shelf", EXTRA),
    ]
  }
  book["grasp"] = load(GRASP.parent / "result.json")
  book["attempts"]["ranking"] = len(rank_single) + len(rank_pair)
  book["optics"] = load(LIGHT.parent / "result.json")
  book["unique"] = len(
    {
      r["seed"]
      for r in single
      + dual
      + pantry
      + optics
      + near
      + tight
      + scenes
      + axes
      + incline
      + retest
      + custom
      + mono
      + tracking
    }
  )
  book["attempts"]["axis"] = len(axes)
  book["attempts"]["sketch"] = len(custom)
  book["attempts"]["mono"] = len(mono)
  book["attempts"]["tracking"] = len(tracking)
  book["attempts"]["scale"] = len(surface)
  book["attempts"]["incline"] = len(incline)
  book["attempts"]["incline_vision"] = len(retest)
  book["attempts"]["near"] = len(near)
  book["attempts"]["tight"] = len(tight)
  book["attempts"]["templates"] = len(scenes)
  book["attempts"]["swap_missing"] = 2 * book["switch"]["scenes"]
  if (OUT / "latency" / "metrics.json").exists():
    book["latency"] = load(OUT / "latency" / "metrics.json")
  book["attempts"]["sensor"] = len(optics)
  book["order"] = load(OUT / "order" / "metrics.json")
  book["attempts"]["order"] = book["order"]["trials"]
  save(destination / "metrics.json", book)
  table(
    destination / "summary.csv",
    [
      dict(
        domain=k,
        method=m,
        **{key: v for key, v in d.items() if key not in ("axes", "states", "ci")},
        lo=d["ci"][0],
        hi=d["ci"][1],
      )
      for k, g in book["groups"].items()
      for m, d in g["items"].items()
    ],
  )
  print("completed", book["unique"], book["attempts"], flush=True)


def charts():
  runs = []
  for tag in ("r2", "r1"):
    for seed in SEEDS:
      for name in ("act_fk", "act", "bc"):
        p = ACTORS / tag / f"{name}_{seed}"
        if not (p / "result.json").is_file():
          continue
        result = load(p / "result.json")
        config = load(p / "config.json")
        history = read(p / "training.csv")
        runs.append(
          dict(
            tag=tag,
            name=TITLES[name],
            key=name,
            seed=seed,
            demos=config["demos"],
            valid=config["validation"],
            params=config["num_parameters"],
            horizon=config["horizon"],
            best=result["best"],
            epochs=len(history),
            sha=result["deploy_sha"],
            curve=[
              [int(r["epoch"]), float(r["contact_mm"]), float(r["contact_p95_mm"])]
              for r in history
            ],
          )
        )
  counts = {d: load(DATA / d / "manifest.json")["passes"] for d in ("fit", "valid")}
  if (PAIRS / "fit" / "manifest.json").exists():
    counts["pairs"] = load(PAIRS / "fit" / "manifest.json")["success"]
  return dict(runs=runs, counts=counts)


if __name__ == "__main__":
  main()
