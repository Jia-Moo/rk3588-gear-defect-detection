"""
sweep.py — 用带 ground truth 的合成图对流水线做参数扫描 (ROC 式选参)

场景: 真实背景(已 inpaint 掉真划痕) 切成若干 320x320 小块,
      每块注入一条已知深度/形状的划痕; 另加空白块统计误检。
选参准则: 固定"每图误检 ≤ 0.25 条"的约束下, 比较各参数组合的检出率。
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2, numpy as np
import scratch_lib as S

TILE, NCOL = 320, 4
CACHE = "out/val_scene2.npz"
DEPTHS = [1.5, 2.5, 4.0, 6.0]
KINDS = ["line", "groove"]                       # 对称暗线 / 带亮边的沟槽
N_REP = 2                                        # 每 (深度,形状) 重复次数
N_BLANK = 5
rng = np.random.default_rng(11)


def profile(kind, sigma=1.3):
    """横截面模板: line=对称高斯; groove=暗核+偏移亮边(模拟真实沟槽受光)。"""
    xs = np.arange(-6, 6.01, 1.0)
    p = np.exp(-0.5 * (xs / sigma) ** 2)
    if kind == "groove":
        p = p - 0.45 * np.exp(-0.5 * ((xs - 2.0) / 1.2) ** 2)
    return xs, p


def draw(tile, kind, depth, angle_deg, length=200):
    h, w = tile.shape
    m = 30
    for _ in range(80):
        cy, cx = rng.integers(m, h - m), rng.integers(m, w - m)
        th = np.deg2rad(angle_deg)
        u = np.array([np.cos(th), np.sin(th)]); n = np.array([-u[1], u[0]])
        p0 = np.array([cx, cy]) - length / 2 * u; p1 = np.array([cx, cy]) + length / 2 * u
        if p0.min() > 6 and p1.min() > 6 and p0[0] < w - 6 and p1[0] < w - 6 \
           and p0[1] < h - 6 and p1[1] < h - 6:
            break
    xs, pf = profile(kind)
    acc = np.zeros((h, w), np.float32); wsum = np.zeros((h, w), np.float32)
    for off, a in zip(xs, pf):
        m = np.zeros((h, w), np.float32)
        cv2.line(m, tuple((p0 + n * off).astype(int)), tuple((p1 + n * off).astype(int)),
                 1.0, 1, cv2.LINE_AA)
        acc += a * m; wsum += m
    img = acc / np.maximum(wsum, 1e-6)
    img /= max(np.abs(img).max(), 1e-6)
    gt = np.abs(acc) > 0.35 * np.abs(pf).max()
    tile -= depth * img
    return gt


def build(src):
    if os.path.exists(CACHE):
        d = np.load(CACHE, allow_pickle=True)
        return d["scene"], list(d["truth"])
    g = S.load_gray(src)
    pk, H = S.find_banding_peaks(g)
    fm = S.notch_mask_from_peaks((g.shape[0] + 192, g.shape[1] + 192), (pk, H))
    sc0 = S.line_detector(g, (41, 81, 121, 181), (24, 36, 48, 60), freq_mask=fm)
    m = cv2.dilate(S.hysteresis(cv2.GaussianBlur(sc0, (0, 0), 1.0), 3.5, 1.8, 40)[0],
                   np.ones((9, 9), np.uint8))
    bg = cv2.inpaint(np.clip(g, 0, 255).astype(np.uint8), m, 7,
                     cv2.INPAINT_TELEA).astype(np.float32)
    items = []
    for d in DEPTHS:
        for k in KINDS:
            for r in range(N_REP):
                items.append(("scratch", d, k))
    items += [("blank", 0.0, "-")] * N_BLANK
    Hh, Ww = bg.shape
    tiles, truth = [], []
    for kind, d, kk in items:
        y0 = int(rng.integers(0, Hh - TILE)); x0 = int(rng.integers(0, Ww - TILE))
        t = bg[y0:y0 + TILE, x0:x0 + TILE].copy()
        ang = float(rng.uniform(0, 180))
        gt = draw(t, kk, d, ang) if kind == "scratch" else np.zeros((TILE, TILE), bool)
        tiles.append(t); truth.append(dict(kind=kind, depth=d, shape=kk, angle=ang, gt=gt))
    rows = int(np.ceil(len(tiles) / NCOL))
    scene = np.full((rows * TILE, NCOL * TILE), float(np.median(bg)), np.float32)
    for i, t in enumerate(tiles):
        r, c = divmod(i, NCOL)
        scene[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = t
    np.savez_compressed(CACHE, scene=scene, truth=np.array(truth, dtype=object))
    return scene, truth


def comps_of(z, hi, lo, min_area=30):
    m, info = S.hysteresis(cv2.GaussianBlur(z, (0, 0), 1.0), hi, lo, min_area)
    lab = cv2.connectedComponentsWithStats(m, 8)[1]
    out = []
    for d in info:
        x, y, w, h = d["bbox"]
        cnts, _ = cv2.findContours(np.uint8(m[y:y + h, x:x + w]), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        (_, (rw, rh), ang) = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
        ln = max(rw, rh); el = ln / max(min(rw, rh), 1e-3)
        sub = np.zeros((z.shape[0], z.shape[1]), bool)
        sub[y:y + h, x:x + w] = m[y:y + h, x:x + w] > 0
        out.append(dict(len=float(ln), elong=float(el), mask=sub))
    return out


def score_cfg(ztiles, hi, lo, min_len, min_el, pre=None):
    """返回 (空白块误检数, {深度: 命中块数/总块数, 平均覆盖率}); pre=预计算的组件"""
    fp = 0; det = {}; cov = {}
    for ti, t in enumerate(ztiles):
        cs = [c for c in (pre[ti] if pre is not None else comps_of(t["z"], hi, lo, 30))
              if c["len"] >= min_len and c["elong"] >= min_el]
        if t["kind"] == "blank":
            fp += len(cs); continue
        gt = t["gt"]
        best = max([( (c["mask"] & gt).sum() / max(gt.sum(), 1)) for c in cs], default=0.0)
        det[t["depth"]] = det.get(t["depth"], 0) + (1 if best > 0.30 else 0)
        cov[t["depth"]] = cov.get(t["depth"], 0.0) + best
    n = {}
    for t in ztiles:
        if t["kind"] == "scratch":
            n[t["depth"]] = n.get(t["depth"], 0) + 1
    return fp, {d: det.get(d, 0) / max(n.get(d, 1), 1) for d in DEPTHS}, \
           {d: cov.get(d, 0.0) / max(n.get(d, 1), 1) for d in DEPTHS}


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "img/img1.png"
    scene, truth = build(src)
    nb = sum(1 for t in truth if t["kind"] == "blank")
    print(f"场景 {scene.shape}  划痕块={len(truth)-nb} 空白块={nb} 深度={DEPTHS}")
    cv2.imwrite("out/val_scene2.png", S.stretch(scene, 1, 99))
    pk, H = S.find_banding_peaks(scene)
    fm = S.notch_mask_from_peaks((scene.shape[0] + 192, scene.shape[1] + 192), (pk, H))
    print("notch:", [round(H / b, 2) for b, _ in pk])

    results = []
    for sl, sb in [(0.8, 3.5), (1.3, 3.5), (1.3, 6.0), (2.0, 6.0), (0.8, 8.0), (2.0, 10.0)]:
        t0 = time.time()
        stacks = S.line_raw(scene, (41, 81, 121), (24, 36, 48), sigma_line=sl,
                            sigma_bg=sb, freq_mask=fm)
        for norm in ("mean_std", "med_mad", "q75_iqr"):
            z = S.fuse_scores(stacks, norm=norm)
            zt = []
            for i, tr in enumerate(truth):
                r, c = divmod(i, NCOL)
                zt.append(dict(z=z[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE], **tr))
            best = None
            HIS = (3.0, 4.0, 5.5, 7.5, 10.0, 14.0)
            precache = {hi: [comps_of(t["z"], hi, hi / 2, 30) for t in zt] for hi in HIS}
            for hi in HIS:
                for ml in (40, 60, 80):
                    fp, det, cov = score_cfg(zt, hi, hi / 2, ml, 3.0, precache[hi])
                    if fp / nb <= 0.25:                       # 误检预算约束
                        key = sum(det[d] for d in (2.5, 4.0))  # 关键深度段检出率之和
                        if best is None or key > best[0]:
                            best = (key, hi, ml, det, cov)
            if best:
                key, hi, ml, det, cov = best
                print(f"  sl={sl} sb={sb} {norm:<9} ({time.time()-t0:4.0f}s) "
                      f"hi={hi:<4} minlen={ml}  检出率=" +
                      " ".join(f"{d}:{det[d]*100:3.0f}%" for d in DEPTHS) +
                      "  覆盖率=" + " ".join(f"{d}:{cov[d]*100:3.0f}%" for d in DEPTHS))
                results.append(dict(sl=sl, sb=sb, norm=norm, hi=hi, minlen=ml,
                                    det={str(k): round(v, 3) for k, v in det.items()},
                                    cov={str(k): round(v, 3) for k, v in cov.items()}))
        del stacks
    json.dump(results, open("out/sweep.json", "w"), ensure_ascii=False, indent=1)
