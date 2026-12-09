"""
validate.py — 用"真实背景 + 人工注入划痕"做定量验证 (有 ground truth)

做法:
  1. 从真实图里把可见划痕 inpaint 掉, 得到"纯背景纹理"(颗粒+周期条纹, 统计特性 100% 真实)
  2. 拼成多块拼图, 每块注入一条已知深度/角度/长度的划痕; 另留 2 块空白块做假阳性对照
  3. 跑同一套流水线, 统计 不同划痕深度 -> 检出率, 以及 空白块里的误检数
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2, numpy as np
import scratch_lib as S

rng = np.random.default_rng(7)
TILE, NCOL = 400, 4


def clean_bg(path, box=None):
    """把真实图上可见的划痕补掉, 得到纯背景。"""
    g = S.load_gray(path)
    pk, H = S.find_banding_peaks(g)
    fm = S.notch_mask_from_peaks((g.shape[0] + 192, g.shape[1] + 192), (pk, H))
    sc = S.line_detector(g, (41, 81, 121, 181), (24, 36, 48, 60), freq_mask=fm)
    m, info = S.hysteresis(cv2.GaussianBlur(sc, (0, 0), 1.0), 3.5, 1.8, 40)
    m = cv2.dilate(m, np.ones((9, 9), np.uint8))
    u8 = np.clip(g, 0, 255).astype(np.uint8)
    bg = cv2.inpaint(u8, m, 7, cv2.INPAINT_TELEA).astype(np.float32)
    print(f"  inpainted {int((m>0).sum())} px ({(m>0).mean()*100:.1f}%)")
    return bg


def draw_scratch(tile, depth, angle_deg, length=220, width=1.4, margin=40):
    """在 tile 上画一条抗锯齿的暗线(深度 depth 个灰阶)。返回其像素掩膜。"""
    h, w = tile.shape
    for _ in range(60):
        cy, cx = rng.integers(margin, h - margin), rng.integers(margin, w - margin)
        th = np.deg2rad(angle_deg)
        p0 = np.array([cx, cy]) - length / 2 * np.array([np.cos(th), np.sin(th)])
        p1 = np.array([cx, cy]) + length / 2 * np.array([np.cos(th), np.sin(th)])
        if p0.min() > 8 and p1.min() > 8 and p0[0] < w - 8 and p1[0] < w - 8 \
           and p0[1] < h - 8 and p1[1] < h - 8:
            break
    mask = np.zeros((h, w), np.float32)
    cv2.line(mask, tuple(p0.astype(int)), tuple(p1.astype(int)), 1.0, 1, cv2.LINE_AA)
    # 沿宽度做高斯扩散, 逼近真实划痕的截面
    mask = cv2.GaussianBlur(mask, (0, 0), width)
    mask /= max(mask.max(), 1e-6)
    tile -= depth * mask
    return mask > 0.25


def build_scene(bg, depths, n_blank=2):
    """拼多块拼图: 每块随机取背景, 注入一条随机角度的划痕。"""
    tiles, truth = [], []
    H, W = bg.shape
    items = [("scratch", d) for d in depths] + [("blank", 0.0)] * n_blank
    for kind, d in items:
        y0 = int(rng.integers(0, H - TILE)); x0 = int(rng.integers(0, W - TILE))
        t = bg[y0:y0 + TILE, x0:x0 + TILE].copy()
        if kind == "scratch":
            m = draw_scratch(t, d, float(rng.uniform(0, 180)))
        else:
            m = np.zeros((TILE, TILE), bool)
        tiles.append(t); truth.append((kind, d, m))
    rows = int(np.ceil(len(tiles) / NCOL))
    scene = np.full((rows * TILE, NCOL * TILE), float(np.median(bg)), np.float32)
    masks = [None] * len(tiles)
    for i, t in enumerate(tiles):
        r, c = divmod(i, NCOL)
        scene[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = t
    return scene, truth, rows


def run_pipeline(g):
    pk, H = S.find_banding_peaks(g)
    fm = S.notch_mask_from_peaks((g.shape[0] + 192, g.shape[1] + 192), (pk, H))
    _, ss = S.line_detector(g, (41, 81, 121, 181), (24, 36, 48, 60),
                            freq_mask=fm, return_scales=True)
    return np.sort(ss, 0)[-2:].mean(0)


def evaluate(z, truth, rows, hi=4.0, lo=2.0, min_area=40, min_len=50, min_elong=3.0):
    """返回每个 tile 的 TP 覆盖长度 / FP 组件数。"""
    res = []
    for i, (kind, d, gt) in enumerate(truth):
        r, c = divmod(i, NCOL)
        sl = (slice(r * TILE, (r + 1) * TILE), slice(c * TILE, (c + 1) * TILE))
        zt = z[sl]
        m, comps = S.hysteresis(cv2.GaussianBlur(zt, (0, 0), 1.0), hi, lo, min_area)
        n_ok, best_cov, best_len = 0, 0.0, 0
        for cc in comps:
            x, y, w, h = cc["bbox"]
            # 用 minAreaRect 判细长比
            cnts, _ = cv2.findContours(np.uint8(m[y:y+h, x:x+w]), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            (_, (rw, rh), _) = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
            elong = max(rw, rh) / max(min(rw, rh), 1e-3)
            ln = max(rw, rh)
            if ln < min_len or elong < min_elong:
                continue
            sub = np.zeros((TILE, TILE), bool); sub[y:y+h, x:x+w] = (m[y:y+h, x:x+w] > 0)
            cov = (sub & gt).sum() / max(gt.sum(), 1)
            if cov > 0.3:
                n_ok += 1
                best_cov = max(best_cov, cov); best_len = max(best_len, ln)
            else:
                best_len = best_len
        res.append(dict(kind=kind, depth=d, n_comp=len(comps), tp=int(n_ok > 0),
                        cov=float(best_cov), fp=int(sum(1 for _ in [0]) * 0)))
    # 单独统计空白块的误检
    fp = 0
    for i, (kind, d, gt) in enumerate(truth):
        if kind != "blank":
            continue
        r, c = divmod(i, NCOL)
        zt = z[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE]
        m, comps = S.hysteresis(cv2.GaussianBlur(zt, (0, 0), 1.0), hi, lo, min_area)
        for cc in comps:
            x, y, w, h = cc["bbox"]
            cnts, _ = cv2.findContours(np.uint8(m[y:y+h, x:x+w]), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            (_, (rw, rh), _) = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
            if max(rw, rh) >= min_len and max(rw, rh) / max(min(rw, rh), 1e-3) >= min_elong:
                fp += 1
    return res, fp


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "img/img1.png"
    depths = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    print(f"### 背景来自 {os.path.basename(src)}")
    bg = clean_bg(src)
    scene, truth, rows = build_scene(bg, depths)
    cv2.imwrite("out/val_scene.png", S.stretch(scene, 1, 99))
    z = run_pipeline(scene)
    print(f"  scene={scene.shape} z: max={z.max():.2f} p99.9={np.percentile(z,99.9):.2f}")
    for hi, lo, ml in [(4.0, 2.0, 50), (3.5, 1.8, 60), (3.0, 1.6, 80), (4.5, 2.2, 40)]:
        res, fp = evaluate(z, truth, rows, hi, lo, 40, ml, 3.0)
        det = {f"{r['depth']:.1f}": ("Y" if r["tp"] else "-") for r in res if r["kind"] == "scratch"}
        cov = {f"{r['depth']:.1f}": round(r["cov"], 2) for r in res if r["kind"] == "scratch"}
        print(f"  hi={hi} lo={lo} minlen={ml}: 空白块误检={fp}  检出={det}  覆盖={cov}")
    np.save("out/val_z.npy", z)
