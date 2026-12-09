#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
enhance_scratches.py — 工件表面微弱划痕增强/检出 (OpenCV + NumPy)

用法:
    python3 temp/enhance_scratches.py [img1.png img2.png ...] [--out out]
                                      [--hi 4.0] [--minlen 60] [--no-notch]

流程(每一步都针对"划痕比表面颗粒噪声还浅"这一难点):
  1) 周期条纹陷波   find_banding_peaks/notch_mask_from_peaks
                    去除整幅图横向摩尔/扫描线(否则水平方向会被彻底污染)
  2) 旋转方向匹配滤波 line_raw
                    频域构造"沿线均值 × 跨线 DoG"核, 一次 FFT 出所有角度/尺度
                    -> 沿划痕方向做线积分, SNR 提升 ~sqrt(L)
  3) 三级归一化 fuse_scores
                    逐角度 MAD -> 逐像素跨方向 z -> 逐尺度 MAD 融合
                    -> 各向同性颗粒纹理被压平, 定向的划痕凸显
  4) 滞后分割 + 几何筛选 hysteresis
                    双阈值生长接上浅淡尾端, 再用"长度+细长比"排除噪声碎块
输出: 增强灰度图 / 显著性伪彩 / 二值掩膜 / 原图叠加 / JSON 报告
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
import scratch_lib as S

# ---- 默认参数(由 temp/sweep.py 在合成 ground-truth 上标定) ----
# 这些取值不是拍脑袋来的: 由 temp/sweep_fine.py 在"真实背景+注入划痕"的
# ground-truth 场景上扫描得到 —— 约束是"每 320x320 图块误检 <= 0.25 条",
# 在此约束下让浅划痕(2~3 灰阶)检出率最高。
#   sigma_line=0.8 sigma_bg=8.0 fuse=mean_std hi=3.0 minlen=60
#   -> 深度2.0灰阶:检出50%  2.5:50%  3.0:75%  4.0:100%(覆盖90%)
DEF = dict(lengths="41,81,121,181", nang="24,36,48,60", sigma_line=0.8,
           sigma_bg=8.0, fuse="mean_std", hi=3.0, lo=1.5, minlen=60, minel=3.0,
           smooth=1.0)


def enhance_detail(g, freq_mask, hp=25.0, smooth=0.8, lo=0.5, hi=99.5, clip=0.0):
    """人眼友好的增强灰度图: 去条纹 -> 去低频 -> 轻度平滑 -> 百分位拉伸。"""
    x = np.asarray(g, np.float32)
    if freq_mask is not None:
        x = np.fft.irfft2(np.fft.rfft2(x) * freq_mask, s=x.shape).astype(np.float32)
    hp_img = cv2.GaussianBlur(x, (0, 0), hp) - x          # 暗划痕 -> 正
    hp_img = cv2.medianBlur(hp_img, 3)                    # 去孤立颗粒(细线可保留)
    if smooth > 0:
        hp_img = cv2.GaussianBlur(hp_img, (0, 0), smooth)
    m = np.median(hp_img)
    sd = float(np.median(np.abs(hp_img - m)) * 1.4826) + 1e-6
    u8 = np.clip((hp_img - m) / sd * 28.0 + 128.0, 0, 255).astype(np.uint8)
    if clip > 0:
        u8 = cv2.createCLAHE(clip, (8, 8)).apply(u8)
    return u8


def analyse(g, args, log=print):
    """核心分析: 返回 (score, freq_mask_display, bands, comps, mask)
    freq_mask_display 是"未填充尺寸"的陷波掩膜, 供增强灰度图使用;
    滤波器内部用的是填充尺寸的掩膜(避免 FFT 环绕)。"""
    pk, H = S.find_banding_peaks(g)
    freq_mask = None
    disp_mask = None
    bands = []
    if pk and not args.no_notch:
        pad = 96
        freq_mask = S.notch_mask_from_peaks((g.shape[0] + 2 * pad, g.shape[1] + 2 * pad),
                                            (pk, H))
        disp_mask = S.notch_mask_from_peaks(g.shape, (pk, H))
        bands = [dict(period_px=round(H / b, 2), bin=int(b), prominence=float(r))
                 for b, r in pk]
        log(f"  周期条纹: " + ", ".join(f"{b['period_px']}px(x{b['prominence']:.0f})"
                                        for b in bands) + "  -> 已陷波")
    elif pk:
        log(f"  检测到周期条纹但按 --no-notch 保留")

    Ls = [int(v) for v in args.lengths.split(",")]
    Na = [int(v) for v in args.nang.split(",")]
    stacks = S.line_raw(g, Ls, Na, sigma_line=args.sigma_line,
                        sigma_bg=args.sigma_bg, freq_mask=freq_mask)
    score = S.fuse_scores(stacks, norm=args.fuse)
    if args.smooth > 0:
        score = cv2.GaussianBlur(score, (0, 0), args.smooth)
    mask, raw_comps = S.hysteresis(score, args.hi, args.lo, 30)

    # 几何筛选: 用 minAreaRect 的长边/短边同时约束"长度"与"细长比"
    comps = []
    keep = np.zeros_like(mask)
    lab = cv2.connectedComponentsWithStats(mask, 8)[1]
    # 骨架(中心线): 滞后掩膜会横向长胖, 细化后才能得到划痕的真实走向与宽度
    try:                                   # 骨架化: ximgproc 提供, 缺失时退化为原掩膜
        skel = cv2.ximgproc.thinning(
            mask, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    except AttributeError:
        skel = mask
    skel_lab = cv2.connectedComponentsWithStats(skel, 8)[1]
    for cid in range(1, lab.max() + 1):
        comp = np.uint8(lab == cid)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
        ln, wd = max(rw, rh), max(min(rw, rh), 1e-3)
        # 长边的真实方向(0~180)
        pts = cv2.boxPoints(((cx, cy), (rw, rh), ang))
        e = pts[1] - pts[0]; f = pts[2] - pts[1]
        v = e if np.hypot(*e) >= np.hypot(*f) else f
        ang = float(np.rad2deg(np.arctan2(v[1], v[0])) % 180.0)
        if ln < args.minlen or ln / wd < args.minel:
            continue
        zvals = score[comp > 0]
        sk = thin_mask(comp)                                  # 该组件的骨架
        sk_pts = cv2.findNonZero(sk)
        if sk_pts is not None and len(sk_pts) > 2:
            (sx, sy), (srw, srh), sang = cv2.minAreaRect(sk_pts)
            ln_skel = max(srw, srh)
        else:
            ln_skel = ln
        width_eff = float(comp.sum()) / max(ln_skel, 1.0)     # 等效宽度 = 面积/长
        peak = float(zvals.max())
        comps.append(dict(
            centerline_len_px=round(float(ln_skel), 1),
            width_eff_px=round(width_eff, 2),
            skel_px=int((sk > 0).sum()),
            # 分级依据"峰值 z": 峰值越高越不可能是噪声。经验分界 = 2x / 1.5x 阈值
            confidence=("high" if peak >= 2.0 * args.hi else
                        "medium" if peak >= 1.5 * args.hi else "low"),
            len_px=round(float(ln), 1), width_px=round(float(wd), 1),
            elong=round(float(ln / wd), 1), angle_deg=round(float(ang), 1),
            area_px=int(comp.sum()),
            mean_score=round(float(zvals.mean()), 2),
            peak_score=round(peak, 2),
            # 排序用综合分: 峰值与长度都重要(长而强 = 最可信)
            rank_score=round(peak * np.sqrt(max(ln_skel, 1.0) / 100.0), 2),
            center=[round(float(cx), 1), round(float(cy), 1)],
            bbox=[int(v) for v in cv2.boundingRect(c)]))
        cv2.drawContours(keep, [c], -1, 255, -1)
    skel = thin_mask(keep)          # 只细化"已通过筛选"的划痕 -> 叠加图干净
    comps.sort(key=lambda d: -d["rank_score"])
    for i, d in enumerate(comps, 1):
        d["id"] = i
    groups = group_segments(comps, gap=45.0, perp=7.0, dang=12.0)
    return score, disp_mask, bands, comps, keep, groups, skel


def thin_mask(m):
    """细化成 1px 中心线 (在包围盒内做, 快); 无 ximgproc 时退回原掩膜。"""
    if m is None or not m.any():
        return np.zeros_like(m) if m is not None else m
    x, y, w, h = cv2.boundingRect(m)
    roi = m[y:y + h, x:x + w]
    try:
        t = cv2.ximgproc.thinning(roi, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    except AttributeError:
        t = roi
    out = np.zeros_like(m)
    out[y:y + h, x:x + w] = t
    return out


def group_segments(comps, gap=45.0, perp=7.0, dang=12.0):
    """把"同一直线上、方向相近、间距很小"的分段归为同一道划痕(并查集)。
    真实划痕常是断续的, 分段检出后归组才符合人工判读习惯。"""
    n = len(comps)
    par = list(range(n))
    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for i in range(n):
        for j in range(i + 1, n):
            a, b = comps[i], comps[j]
            da = abs((a["angle_deg"] - b["angle_deg"] + 90) % 180 - 90)
            if da > dang:
                continue
            (x1, y1), (x2, y2) = a["center"], b["center"]
            d = np.hypot(x2 - x1, y2 - y1)
            if d < 1:
                continue
            th = np.deg2rad(a["angle_deg"])
            u = np.array([np.cos(th), np.sin(th)])
            perp_d = abs(-(x2 - x1) * u[1] + (y2 - y1) * u[0])
            along = abs((x2 - x1) * u[0] + (y2 - y1) * u[1])
            edge = along - (a["len_px"] + b["len_px"]) / 2.0
            if perp_d <= perp and edge <= gap:
                par[find(i)] = find(j)
    grp = {}
    for i in range(n):
        grp.setdefault(find(i), []).append(i + 1)
    for i in range(n):
        comps[i]["group"] = grp[find(i)]
    comps_groups = [dict(members=v, ids=v,
                         total_len_px=round(sum(comps[k - 1]["len_px"] for k in v), 1),
                         angle_deg=round(float(np.mean([comps[k - 1]["angle_deg"]
                                                        for k in v])), 1))
                    for v in grp.values()]
    return comps_groups


def annotate(base_u8, comps, mask, thick=2):
    """原图上高亮检出划痕: 半透明红色覆盖 + 轮廓 + 编号标签。"""
    out = cv2.cvtColor(base_u8, cv2.COLOR_GRAY2BGR)
    red = np.zeros_like(out); red[..., 2] = 255
    glow = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    a = (glow > 0).astype(np.float32)[..., None] * 0.45
    out = (out * (1 - a) + red * a).astype(np.uint8)
    out[mask > 0] = (0, 0, 255)
    for d in comps:
        x, y, w, h = d["bbox"]
        cv2.rectangle(out, (x - 3, y - 3), (x + w + 3, y + h + 3), (0, 255, 255), 1)
        cv2.putText(out, f"#{d['id']} {d['len_px']:.0f}px", (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def panel(txt, w):
    bar = np.full((26, w, 3), 24, np.uint8)
    cv2.putText(bar, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1,
                cv2.LINE_AA)
    return bar


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("imgs", nargs="*", default=["img/img1.png", "img/img2.png"])
    ap.add_argument("--out", default="out")
    ap.add_argument("--lengths", default=DEF["lengths"])
    ap.add_argument("--nang", default=DEF["nang"])
    ap.add_argument("--sigma-line", type=float, default=DEF["sigma_line"])
    ap.add_argument("--sigma-bg", type=float, default=DEF["sigma_bg"])
    ap.add_argument("--fuse", default=DEF["fuse"], choices=["med_mad", "mean_std", "q75_iqr"])
    ap.add_argument("--hi", type=float, default=DEF["hi"])
    ap.add_argument("--lo", type=float, default=DEF["lo"])
    ap.add_argument("--minlen", type=float, default=DEF["minlen"])
    ap.add_argument("--minel", type=float, default=DEF["minel"])
    ap.add_argument("--smooth", type=float, default=DEF["smooth"])
    ap.add_argument("--no-notch", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    report = {}

    for path in args.imgs:
        name = os.path.splitext(os.path.basename(path))[0]
        t0 = time.time()
        print(f"\n=== {path}")
        g = S.load_gray(path)
        score, fm, bands, comps, mask, groups, skel = analyse(g, args)
        print(f"  检出 {len(comps)} 条: " +
              ", ".join(f"#{d['id']}={d['centerline_len_px']:.0f}px@{d['angle_deg']:.0f}°"
                        f"[{d['confidence']},peak={d['peak_score']:.1f}]"
                        for d in comps[:6]))

        detail = enhance_detail(g, fm)
        heat = S.heat(score, lo=1.0, hi=np.percentile(score, 99.99),
                      cmap=cv2.COLORMAP_INFERNO)
        # 显著性伪彩(截断到 0..hi+2 让背景压暗, 划痕发光)
        top = args.hi + 2.0
        sat8 = (np.clip(score, 0, top) / top * 255).astype(np.uint8)
        heat_sat = cv2.applyColorMap(sat8, cv2.COLORMAP_INFERNO)
        ov = annotate(np.clip(g, 0, 255).astype(np.uint8), comps, skel)
        cv2.imwrite(f"{args.out}/{name}_enhanced.png", detail)
        cv2.imwrite(f"{args.out}/{name}_score.png", heat_sat)
        cv2.imwrite(f"{args.out}/{name}_mask.png", mask)
        cv2.imwrite(f"{args.out}/{name}_centerline.png", skel)
        cv2.imwrite(f"{args.out}/{name}_overlay.png", ov)
        np.save(f"{args.out}/{name}_score.npy", score)

        W = g.shape[1]
        tiles = [cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
                 cv2.cvtColor(detail, cv2.COLOR_GRAY2BGR), heat_sat, ov]
        labels = ["1 original (28 grey levels, scratch < noise)",
                  "2 enhanced: notch+flat-field+detail gain",
                  "3 directional matched-filter score (z)",
                  f"4 detected: {len(comps)} scratch(es), red = scratch"]
        rows = [np.hstack([np.hstack([t, np.full((g.shape[0], 4, 3), 60, np.uint8)])
                           for t in tiles])[:, :W * 4 + 12]]
        hdr = np.hstack([np.hstack([panel(l, W), np.full((26, 4, 3), 60, np.uint8)])
                         for l in labels])[:, :W * 4 + 12]
        cv2.imwrite(f"{args.out}/{name}_all.png", np.vstack([hdr, rows[0]]))

        report[name] = dict(size=[int(g.shape[1]), int(g.shape[0])],
                            grey_range=[float(g.min()), float(g.max())],
                            banding_notched=bands, params=vars(args),
                            n_segments=len(comps), n_groups=len(groups),
                            note=("len_px=minAreaRect长边; centerline_len_px=骨架长度; "
                                  "width_eff_px=面积/骨架长; confidence 按峰值z分级"),
                            scratch_groups=groups, scratches=comps,
                            runtime_s=round(time.time() - t0, 2))
    with open(f"{args.out}/report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"\n-> {args.out}/report.json")


if __name__ == "__main__":
    main()
