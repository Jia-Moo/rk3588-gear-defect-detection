"""
scratch_lib.py — 工件表面微弱划痕增强工具库 (OpenCV + NumPy)

适用场景: 低对比度、强颗粒纹理背景下的细(1~4px)暗色线性划痕。
核心思想:
  1) 平场/背景归一化  : 去掉低频光照不均, 只留下"相对背景更暗"的划痕
  2) 方向性增强       : 划痕是"细长"结构, 噪声/颗粒是"各向同性"结构,
                        沿方向做线积分(滤波)可让 SNR 提升 ~sqrt(长度)
                        -> Frangi(Hessian) / Gabor 组 / 方向导数
  3) 形态学黑帽       : 经典"暗细线"提取算子, 与 2) 互补
  4) 对比度可视化     : 百分位拉伸 + CLAHE + 伪彩/叠加
"""
import cv2
import numpy as np


# --------------------------------------------------------------------------
# 基础 IO / 可视化
# --------------------------------------------------------------------------
def load_gray(path):
    """读图并转成单通道 float32 (原图 BGR 三通道相同, alpha 不透明)。"""
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 3:
        if im.shape[2] == 4:
            im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return im.astype(np.float32)


def stretch(img, lo=0.5, hi=99.5, floor=None):
    """百分位线性拉伸到 0..255, 用于可视化(不改变相对结构)。"""
    a = np.asarray(img, np.float32)
    a = np.where(np.isfinite(a), a, np.nanmin(a) if np.isfinite(a).any() else 0.0)
    lo_v, hi_v = np.percentile(a, lo), np.percentile(a, hi)
    if hi_v - lo_v < 1e-6:
        hi_v = lo_v + 1e-6
    out = np.clip((a - lo_v) / (hi_v - lo_v), 0, 1) * 255.0
    return out.astype(np.uint8)


def heat(img, lo=0.5, hi=99.9, cmap=cv2.COLORMAP_INFERNO):
    """伪彩热力图, 便于观察响应强度分布。"""
    u8 = stretch(img, lo, hi)
    return cv2.applyColorMap(u8, cmap)


def normalize01(a):
    a = np.asarray(a, np.float64)
    mx = a.max()
    return a / mx if mx > 1e-12 else a


# --------------------------------------------------------------------------
# 1. 背景/平场归一化
# --------------------------------------------------------------------------
def flat_field(g, ksize=101, method="divide"):
    """
    去除低频光照渐变。
      divide : g / blur(g)*mean  —— 保乘性光照, 抗斑点(推荐)
      minus  : g - blur(g)
    用中值(或大 sigma 高斯)估计背景, 因为划痕很细, 大核中值不会被它拉动。
    """
    k = ksize | 1
    bg = cv2.medianBlur(np.uint8(np.clip(g, 0, 255)), min(k, 99)).astype(np.float32)
    if method == "minus":
        return g - bg
    return g / np.maximum(bg, 1e-3) * float(np.median(bg))


def highpass(g, sigma=15.0):
    """高频残差(去低频): 返回 g - gaussian(g, sigma), 划痕呈正值=更暗。"""
    blur = cv2.GaussianBlur(g, (0, 0), sigma)
    return blur - g  # 注意取反: 暗划痕 -> 正响应


# --------------------------------------------------------------------------
# 2a. Frangi / Hessian 线结构(Hessian)增强
# --------------------------------------------------------------------------
def _dog_kernels(sigma, order, trunc=3.0):
    """构造 1D 高斯及其导数核(order=1,2), 并对二阶核做 sigma^2 尺度归一化。"""
    t = np.arange(-int(np.ceil(trunc * sigma)), int(np.floor(trunc * sigma)) + 1,
                 dtype=np.float64)
    g = np.exp(-t ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    if order == 0:
        k = g
    elif order == 1:
        k = -t / sigma ** 2 * g
    else:
        k = (t ** 2 - sigma ** 2) / sigma ** 4 * g
        k *= sigma ** 2                      # scale-normalized Hessian
    return k.astype(np.float32)


def _separable(img, krow, kcol):
    out = cv2.filter2D(img, cv2.CV_32F, krow.reshape(1, -1), borderType=cv2.BORDER_REFLECT)
    out = cv2.filter2D(out, cv2.CV_32F, kcol.reshape(-1, 1), borderType=cv2.BORDER_REFLECT)
    return out


def hessian_ridges(g, sigma=2.0, dark_ridges=True):
    """
    返回二阶方向导数(跨线方向)的响应图: 越亮 = 越像"暗细线"中心。
    对 Hessian 做解析特征值分解, 取 |λ| 较大者(=垂直于线的二阶导)。
    """
    g = np.asarray(g, np.float32)
    g = (g - g.mean()) / (g.std() + 1e-6)          # 尺度无关
    k0 = _dog_kernels(sigma, 0)
    k2 = _dog_kernels(sigma, 2)

    hxx = _separable(g, k2, k0)                     # d2/dx2
    hyy = _separable(g, k0, k2)                     # d2/dy2
    hxy = _separable(g, _dog_kernels(sigma, 1), _dog_kernels(sigma, 1))

    # 2x2 解析特征值 (按绝对值排序: |l1| <= |l2|)
    tr = 0.5 * (hxx + hyy)
    dt = hxx * hyy - hxy * hxy
    disc = np.sqrt(np.maximum(tr * tr - dt, 0.0))
    la, lb = tr + disc, tr - disc
    big = np.where(np.abs(la) >= np.abs(lb), la, lb)   # λ2 (跨线方向)
    small = np.where(np.abs(la) >= np.abs(lb), lb, la)  # λ1 (沿线方向)

    # 暗线 -> 强度跨线方向是极小值 -> 二阶导 > 0
    ridge = big if dark_ridges else -big
    ridge = np.maximum(ridge, 0)

    # Frangi 比值: 抑制各向同性纹理(blob), 保留线状结构
    beta = 0.5
    ra = np.abs(small) / (np.abs(big) + 1e-6)
    vessel = (1.0 - np.exp(-ra ** 2 / (2 * beta ** 2))) * ridge
    # 归一化到 ridge 量级, 便于叠加
    rmx, vmx = ridge.max(), vessel.max()
    if vmx > 1e-12:
        vessel = vessel * (rmx / vmx)
    return ridge, vessel.astype(np.float32)


def multiscale_ridges(g, sigmas=(1.0, 1.5, 2.0, 3.0, 4.0), mode="vessel"):
    """跨尺度取最大 —— 划痕宽度不均时必需。"""
    acc = None
    for s in sigmas:
        _, v = hessian_ridges(g, s)
        r = v if mode == "vessel" else hessian_ridges(g, s)[0]
        acc = r if acc is None else np.maximum(acc, r)
    return acc.astype(np.float32)


# --------------------------------------------------------------------------
# 2b. 以下为"备选/对照算子"(开发过程中试过, 最终流水线未用, 保留便于对比)
# --------------------------------------------------------------------------
def gabor_bank(g, angles=None, ksize=31, sigma=3.0, lambd=8.0, gamma=0.5, psi=0.0):
    """
    多方向 Gabor, 返回逐像素"最强方向能量 + 最优方向"。
    Gabor 对细长周期/线状结构最敏感, 对孤立噪声点响应低。
    """
    if angles is None:
        angles = np.arange(0, 180, 15)
    g = np.asarray(g, np.float32)
    g = g - cv2.GaussianBlur(g, (0, 0), max(sigma, 1.0))   # 去低频
    energy = np.zeros(g.shape, np.float32)
    orient = np.zeros(g.shape, np.float32)
    for a in angles:
        kern = cv2.getGaborKernel((ksize, ksize), sigma, np.deg2rad(a),
                                  lambd, gamma, psi, ktype=cv2.CV_32F)
        kern -= kern.mean()
        resp = np.abs(cv2.filter2D(g, cv2.CV_32F, kern, borderType=cv2.BORDER_REFLECT))
        upd = resp > energy
        energy = np.where(upd, resp, energy)
        orient = np.where(upd, float(a), orient)
    return energy, orient


# --------------------------------------------------------------------------
# 2c. 方向线积分(旋转 + 沿行均值) —— 对"长直"划痕极有效
# --------------------------------------------------------------------------
def directional_streak(g, angles=None, length=61, sigma_perp=1.2):
    """
    在每个角度上: 沿该方向做长度 length 的线积分, 再减垂直方向模糊
    (即"沿线的平均" - "局部的平均"), 得到沿方向拉长的脊响应。
    """
    if angles is None:
        angles = np.arange(0, 180, 10)
    g = np.asarray(g, np.float32)
    h, w = g.shape
    kern = np.ones((1, length), np.float32) / length          # 沿 x 的线核
    perp = cv2.getGaussianKernel(int(4 * sigma_perp) * 2 + 1, sigma_perp)
    best = np.zeros((h, w), np.float32)
    best_ang = np.zeros((h, w), np.float32)
    for a in angles:
        rot = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        rg = cv2.warpAffine(g, rot, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT)
        along = cv2.filter2D(rg, cv2.CV_32F, kern, borderType=cv2.BORDER_REFLECT)
        across = cv2.sepFilter2D(rg, cv2.CV_32F, np.ones((1, 3), np.float32) / 3,
                                 perp.astype(np.float32), borderType=cv2.BORDER_REFLECT)
        resp = np.clip(along - across, 0, None) * np.cos(np.deg2rad(0))  # 暗线: 沿线均值 < 局部
        back = cv2.warpAffine(resp, cv2.invertAffineTransform(rot), (w, h),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        upd = back > best
        best = np.where(upd, back, best)
        best_ang = np.where(upd, float(a), best_ang)
    return best, best_ang


# --------------------------------------------------------------------------
# 3. 形态学: 黑帽(暗线) / 顶帽(亮线)
# --------------------------------------------------------------------------
def blackhat(g, ksize=15, shape=cv2.MORPH_ELLIPSE):
    k = cv2.getStructuringElement(shape, (ksize | 1, ksize | 1))
    u8 = np.uint8(np.clip(g / max(g.max(), 1e-6) * 255.0, 0, 255))
    return cv2.morphologyEx(u8, cv2.MORPH_BLACKHAT, k).astype(np.float32)


def multiblackhat(g, ksizes=(7, 11, 15, 21)):
    acc = None
    for k in ksizes:
        r = blackhat(g, k)
        acc = r if acc is None else np.maximum(acc, r)
    return acc


# --------------------------------------------------------------------------
# 4. 后处理: 掩膜 / 连通域筛选 / 叠加
# --------------------------------------------------------------------------
def clahe(u8, clip=3.0, grid=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(u8)


def make_mask(score, thresh=None, open_k=3, close_k=5, min_area=15,
              min_elongation=2.5):
    """
    score: 响应图(越大越像划痕) -> 二值划痕掩膜。
    自动阈值 = mean + 3.5*std(稳健), 再开/闭 + 连通域"长度&细长比"筛选。
    """
    s = np.asarray(score, np.float32)
    med = np.median(s)
    mad = np.median(np.abs(s - med)) * 1.4826 + 1e-6
    if thresh is None:
        thresh = med + 3.5 * mad
    m = np.uint8(s > thresh) * 255
    if open_k > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)))
    if close_k > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))
    if min_area <= 0:
        return m, []
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    info = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        if len(c) < 5:
            continue
        (cx, cy), (ma, ma2), ang = cv2.fitEllipse(c)
        major, minor = max(ma, ma2), max(min(ma, ma2), 1e-3)
        elong = major / minor
        fill = area / max(cv2.boundingRect(c)[2] * cv2.boundingRect(c)[3], 1)
        if elong < min_elongation:
            continue
        cv2.drawContours(keep, [c], -1, 255, -1)
        info.append(dict(id=len(info) + 1, area=int(area), elong=float(elong),
                         major=float(major), angle=float(ang), fill=float(fill),
                         bbox=[int(x), int(y), int(w), int(h)],
                         centroid=[float(cent[i][0]), float(cent[i][1])]))
    return keep, info


def overlay(base_u8, mask, color=(0, 0, 255), alpha=0.45, outline=True):
    """把掩膜叠加到原图(BGR)上。"""
    bgr = cv2.cvtColor(base_u8, cv2.COLOR_GRAY2BGR)
    if outline:
        m = cv2.dilate(mask, np.ones((3, 3), np.uint8)) - mask
        bgr[m > 0] = (0, 0, 255)
    else:
        reg = mask > 0
        bgr[reg] = (1 - alpha) * bgr[reg] + alpha * np.array(color, np.float32)
    return bgr


# --------------------------------------------------------------------------
# 2d. 方向匹配滤波器组 + 跨方向归一化 (核心算法, 类 Neumann Line Filter)
# --------------------------------------------------------------------------
def _box_blur_f(a, k):
    k = k | 1
    return cv2.boxFilter(a, cv2.CV_32F, (k, k), normalize=True,
                         borderType=cv2.BORDER_REFLECT)


def _rotate(a, ang, inv=False):
    h, w = a.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
    if inv:
        M = cv2.invertAffineTransform(M)
    return cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def oriented_line_filter(g, lengths=(21, 41, 81), n_ang=12, across=5,
                         return_stack=False):
    """
    方向匹配滤波: 划痕是"长条暗带", 噪声/颗粒是各向同性的。
      对每个角度 θ:
        1. 旋转图像使 θ 方向水平
        2. resid = I - box_across(I)      -> 去掉垂直于线的低频背景
        3. along = box_L ⊛ (-resid)        -> 沿线做线积分(暗->正响应)
        4. 旋转回原方向
      得到 S[θ] 后做跨方向归一化:  score = (max_θ S - mean_θ S) / std_θ S
      —— 各向同性纹理在所有角度响应相近 -> score≈0
         划痕只在自身角度强响应        -> score 很高
    这是让"比噪声还浅"的划痕显形的关键一步。
    """
    g = np.asarray(g, np.float32)
    angles = np.arange(0, 180, 180.0 / n_ang)
    responses = []
    for L in lengths:
        kern = np.ones((1, int(L)), np.float32) / float(L)
        per_ang = []
        for a in angles:
            rg = _rotate(g, a)
            resid = rg - _box_blur_f(rg, across)          # 去垂直方向背景
            along = cv2.filter2D(-resid, cv2.CV_32F, kern,
                                 borderType=cv2.BORDER_REFLECT)
            per_ang.append(_rotate(along, a, inv=True))
        S = np.stack(per_ang)
        responses.append(S)
    S = np.concatenate(responses, axis=0)                 # (n_ang*nL, H, W)

    mean = S.mean(0)
    std = S.std(0) + 1e-6
    best = S.max(0)
    score = (best - mean) / std                           # 方向显著性 z-score
    best_ang = angles[(S.argmax(0) % n_ang)]
    if return_stack:
        return score.astype(np.float32), best_ang.astype(np.float32), S
    return score.astype(np.float32), best_ang.astype(np.float32)


# --------------------------------------------------------------------------
# 2e. 改进版方向线滤波 (逐尺度归一化 + 多尺度融合)  —— 推荐主算法
# --------------------------------------------------------------------------
def hysteresis(score, hi_z=4.0, lo_z=2.0, min_len=20, connectivity=8,
               grow_iters=0):
    """
    双阈值滞后分割: 高阈值确定"种子"(一定是划痕), 低阈值向外生长
    (沿划痕延伸, 把浅淡的尾端也接上), 再用长度过滤掉孤立噪声块。
    返回 mask(uint8 0/255) 与连通域信息列表。
    """
    s = np.asarray(score, np.float32)
    med = np.median(s)
    mad = np.median(np.abs(s - med)) * 1.4826 + 1e-6
    hi, lo = med + hi_z * mad, med + lo_z * mad
    seeds = np.uint8(s > hi)
    weak = np.uint8(s > lo) * 255
    # 形态学重建(滞后分割) = "保留含有种子的弱连通域"。
    # 用一次连通域标记代替反复膨胀, 结果完全等价但快 1~2 个数量级。
    n, lab = cv2.connectedComponents(weak, connectivity)
    seed_ids = np.unique(lab[seeds > 0])
    seed_ids = seed_ids[seed_ids > 0]
    if seed_ids.size == 0:
        return np.zeros_like(weak), []
    m = np.isin(lab, seed_ids).astype(np.uint8) * 255
    if grow_iters:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                     (2 * grow_iters + 1, 2 * grow_iters + 1)))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity)
    keep = np.zeros_like(m)
    info = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_len:
            continue
        comp = np.uint8(lab == i)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        length = max(w, h)
        info.append(dict(area=int(area), length=int(length),
                         bbox=[int(x), int(y), int(w), int(h)],
                         centroid=[round(float(cent[i][0]), 1), round(float(cent[i][1]), 1)]))
        cv2.drawContours(keep, [c], -1, 255, -1)
    info.sort(key=lambda d: -d["area"])
    return keep, info


# --------------------------------------------------------------------------
# 2f. 频域方向匹配滤波器 (主算法, 无旋转插值伪影)  ★推荐
# --------------------------------------------------------------------------
# 设计: 暗划痕 = 沿θ方向的细长暗带。用"沿线均值 box_L × 跨线方向 DoG"
#       作为匹配滤波器核:
#           k_θ = rect_L(∥) ⊗ [ G_σl(⊥) - G_σb(⊥) ]
#       它在频域有闭式表达, 可直接在频率网格上生成 → FFT 相乘, 无需旋转图像,
#       因此不会出现 warpAffine 线性插值造成的"梳状"伪影, 且角度可任意密。
#           K_θ(f) = sinc(L·f∥) · [ exp(-2π²σl²f⊥²) - exp(-2π²σb²f⊥²) ]
_LINE_FILTER_CACHE = {}


def _sinc(x):
    return np.where(np.abs(x) < 1e-8, 1.0, np.sin(np.pi * x) / (np.pi * np.where(np.abs(x) < 1e-8, 1.0, x)))


# --------------------------------------------------------------------------
# 2g. 周期性横向条纹(摩尔/扫描线)自动检测与陷波
# --------------------------------------------------------------------------
def find_banding_peaks(g, ratio=4.0, axis_tol=2, max_peaks=3, min_period=4.0):
    """
    自动定位"水平周期条纹": 在功率谱中表现为 fx≈0 轴(fy 轴)上的离散强峰。
    只检查正频率 2..H/2, 避免把极低频的光照梯度误判为条纹。
    返回 [(signed_period_px, prominence), ...]  符号表示频率方向。
    """
    g = np.asarray(g, np.float32)
    H, W = g.shape
    win = cv2.createHanningWindow((W, H), cv2.CV_32F)
    P = np.abs(np.fft.rfft2((g - g.mean()) * win)) ** 2
    fw = P.shape[1]
    col = P[:, :max(axis_tol, 1)].mean(1)              # fx≈0 那一列
    base = np.median(P[:, min(5, fw - 1):], axis=1) + 1e-12
    hi = int(H / min_period)
    cands = []
    for b in range(2, min(H // 2, hi) + 1):
        r = col[b] / base[b]
        nb = col[max(b - 3, 1):b + 4]
        if r >= ratio and col[b] >= nb.max() - 1e-12:
            cands.append((b, float(r)))
    out, seen = [], []
    for b, r in sorted(cands, key=lambda t: -t[1]):
        if any(abs(b - v) <= 2 for v in seen):
            continue
        seen.append(b)
        out.append((float(b), r))                      # 正频率 bin
    return out[:max_peaks], H                          # 附带 H 以便换算周期


def notch_mask_from_peaks(shape, peaks_H, df=1.3, dfx=1.6, harmonics=3, depth=0.985):
    """
    shape: 目标频域尺寸(注意要传"填充后"的尺寸, 因为 bin 数会变)
    peaks_H: (bins, H) —— 周期以 px 表示, 换算到任意尺寸都正确
    """
    Hn, Wn = shape
    H = peaks_H[1]
    fy = (np.fft.fftfreq(Hn) * Hn)[:, None]            # 本网格的 bin 坐标
    fx = (np.fft.rfftfreq(Wn) * Wn)[None, :]
    mask = np.ones((Hn, Wn // 2 + 1), np.float32)
    for b, _prom in peaks_H[0]:
        f0 = b / float(H)                              # cycles/pixel
        for k in range(1, harmonics + 1):
            c = f0 * k * Hn
            if c > Hn / 2:
                continue
            for sgn in (1, -1):
                n = np.exp(-0.5 * (((fx) / dfx) ** 2 + ((fy - sgn * c) / df) ** 2))
                mask *= (1.0 - depth * n)
    return mask


# --------------------------------------------------------------------------
# 2i. 旋转方向匹配滤波器 —— 最终版  ★★★★
# --------------------------------------------------------------------------
def line_detector(g, lengths=(41, 81, 121), n_ang=24, sigma_line=1.0,
                  sigma_bg=3.5, pad=96, freq_mask=None, along_mode="dog",
                  dog_ratio=(0.25, 2.0), return_angle=False, return_scales=False):
    """
    在频域构造"旋转方向匹配滤波器", 一次 FFT 完成所有角度/尺度的滤波。
    注意: 频率一律用 cycles/pixel (0~0.5), sigma 单位是像素, 二者必须一致。

    核 = [沿线算子] × [跨线 DoG]
      跨线 DoG:  G(σ_line) - G(σ_bg)      只响应宽度 ≈σ_line 的细暗带
      沿线算子:
        "box"  sinc(L·f∥)                 纯线积分, 对"又长又均匀"的划痕最敏感,
                                          但孤立脏点会拉出很弱的长星芒(幅度 ~d/L)
        "dog"  G(L·a) - G(L·b)            沿线也零和 -> 完全消除星芒,
                                          代价: 极长且极均匀的划痕中段响应会回落
    归一化三步(让比噪声还浅的划痕显形的关键):
      (a) 逐角度全局 MAD 归一  -> 消除个别方向被条纹/拉丝污染的系统偏差
      (b) 逐像素跨方向 z 分数   -> 各向同性颗粒纹理各方向响应相近 -> ≈0
      (c) 逐尺度 MAD 归一取最大 -> 适应深浅/宽窄/长短不均的划痕
    """
    g = np.asarray(g, np.float32)
    h, w = g.shape
    gp = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    H, W = gp.shape
    gp = gp - cv2.GaussianBlur(gp, (0, 0), max(sigma_bg, 1.0))     # 去低频(平场)
    F = np.fft.rfft2(gp)
    if freq_mask is not None:
        F = F * freq_mask

    # ---- 频率坐标: cycles/pixel, 与 sigma(px) 匹配 ----
    fy = np.fft.fftfreq(H)[:, None].astype(np.float32)              # (H,1)
    fx = np.fft.rfftfreq(W)[None, :].astype(np.float32)             # (1,Wf)
    Ls = [int(v) | 1 for v in lengths]
    nangs = [int(n_ang)] * len(Ls) if np.isscalar(n_ang) else [int(v) for v in n_ang]
    # 角度步长要满足: 末端漂移 L/2*sin(Δ/2) 不超过跨线带宽, 长线需要更密的角度
    if len(nangs) == 1 and len(Ls) > 1:
        nangs = nangs * len(Ls)

    best = np.full(g.shape, -np.inf, np.float32)
    best_ang = np.zeros(g.shape, np.float32)
    scales = []
    for L, na in zip(Ls, nangs):
        angles = np.arange(0, 180, 180.0 / na, dtype=np.float32)
        c, s = np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))
        c3, s3 = c[:, None, None], s[:, None, None]
        f_par = fx[None] * c3 + fy[None] * s3       # 沿线频率 (A,H,Wf)
        f_per = -fx[None] * s3 + fy[None] * c3      # 跨线频率
        tp2 = 2.0 * np.pi ** 2
        prof = (np.exp(-tp2 * sigma_line ** 2 * f_per ** 2)
                - np.exp(-tp2 * sigma_bg ** 2 * f_per ** 2))         # 跨线 DoG
        prof[:, 0, 0] = 0.0
        if along_mode == "box":
            along = _sinc(L * f_par)                                 # box_L 的频响
        else:
            sl, sb = L * dog_ratio[0], L * dog_ratio[1]
            along = (np.exp(-tp2 * sl ** 2 * f_par ** 2)
                     - np.exp(-tp2 * sb ** 2 * f_par ** 2))
        R = -np.fft.irfft2(F[None] * (along * prof), s=(H, W)).astype(np.float32)
        R = R[:, pad:pad + h, pad:pad + w]                            # 暗 -> 正
        zang = np.empty_like(R)
        for i in range(R.shape[0]):                                   # (a)
            m = np.median(R[i]); sd = np.median(np.abs(R[i] - m)) * 1.4826 + 1e-6
            zang[i] = (R[i] - m) / sd
        z = (zang.max(0) - zang.mean(0)) / (zang.std(0) + 1e-6)        # (b)
        m = np.median(z); sd = np.median(np.abs(z - m)) * 1.4826 + 1e-6  # (c)
        z = ((z - m) / sd).astype(np.float32)
        scales.append(z)
        upd = z > best
        best = np.where(upd, z, best)
        if return_angle:
            best_ang = np.where(upd, angles[zang.argmax(0)], best_ang)
    best = np.maximum(best, -1e30)
    if return_scales:
        return best.astype(np.float32), np.stack(scales)
    if return_angle:
        return best.astype(np.float32), best_ang.astype(np.float32)
    return best.astype(np.float32)


# --------------------------------------------------------------------------
# 2j. 底层: 只算各角度原始响应(便于参数扫描/多种归一化对比)
# --------------------------------------------------------------------------
def line_raw(g, lengths=(41, 81, 121), n_ang=24, sigma_line=1.0, sigma_bg=3.5,
             pad=96, freq_mask=None, along_mode="box", dog_ratio=(0.25, 2.0)):
    """返回 [(L, angles, R)], R[a,y,x] = 该角度下的沿线暗响应(未归一化)。"""
    g = np.asarray(g, np.float32)
    h, w = g.shape
    gp = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    H, W = gp.shape
    gp = gp - cv2.GaussianBlur(gp, (0, 0), max(sigma_bg, 1.0))
    F = np.fft.rfft2(gp)
    if freq_mask is not None:
        F = F * freq_mask
    fy = np.fft.fftfreq(H)[:, None].astype(np.float32)
    fx = np.fft.rfftfreq(W)[None, :].astype(np.float32)
    Ls = [int(v) | 1 for v in lengths]
    nangs = [int(n_ang)] * len(Ls) if np.isscalar(n_ang) else [int(v) for v in n_ang]
    if len(nangs) == 1:
        nangs = nangs * len(Ls)
    tp2 = 2.0 * np.pi ** 2
    out = []
    for L, na in zip(Ls, nangs):
        angles = np.arange(0, 180, 180.0 / na, dtype=np.float32)
        c, s = np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))
        c3, s3 = c[:, None, None], s[:, None, None]
        f_par = fx[None] * c3 + fy[None] * s3
        f_per = -fx[None] * s3 + fy[None] * c3
        prof = (np.exp(-tp2 * sigma_line ** 2 * f_per ** 2)
                - np.exp(-tp2 * sigma_bg ** 2 * f_per ** 2))
        prof[:, 0, 0] = 0.0
        if along_mode == "box":
            along = _sinc(L * f_par)
        else:
            sl, sb = L * dog_ratio[0], L * dog_ratio[1]
            along = (np.exp(-tp2 * sl ** 2 * f_par ** 2)
                     - np.exp(-tp2 * sb ** 2 * f_par ** 2))
        R = -np.fft.irfft2(F[None] * (along * prof), s=(H, W)).astype(np.float32)
        out.append((L, angles, R[:, pad:pad + h, pad:pad + w]))
    return out


def _rsd(a):
    """鲁棒标准差: 1.4826*MAD"""
    m = np.median(a)
    return float(np.median(np.abs(a - m)) * 1.4826)


def fuse_scores(stacks, norm="med_mad", scale_norm="mad", soft=0):
    """
    把 line_raw 的多组响应做三步归一化并融合。
      norm: 跨方向统计量
        "mean_std"  (max-mean)/std            —— 原版
        "med_mad"   (max-median)/MAD          —— 抗划痕自身抬升, 更灵敏
        "q75_iqr"   (max-q75)/(q75-q25)       —— 更保守
      soft: >0 时用 log-sum-exp 温度 soft 代替硬 max(平滑尺度间竞争)
    """
    zs = []
    for L, angles, R in stacks:
        za = np.empty_like(R)
        for i in range(R.shape[0]):
            if norm == "mean_std":
                m, sd = R[i].mean(), R[i].std() + 1e-6
            elif norm == "q75_iqr":
                q25, q50, q75 = np.percentile(R[i], [25, 50, 75])
                m, sd = q50, (q75 - q25) / 1.349 + 1e-6
            else:                                     # med_mad
                m = np.median(R[i]); sd = _rsd(R[i]) + 1e-6
            za[i] = (R[i] - m) / sd
        if norm == "med_mad":
            top = za.max(0); base = np.median(za, 0); disp = _rsd_np(za)
        elif norm == "q75_iqr":
            top = za.max(0); base = np.percentile(za, 50, axis=0)
            disp = (np.percentile(za, 75, axis=0) - np.percentile(za, 25, axis=0)) / 1.349
        else:
            top = za.max(0); base = za.mean(0); disp = za.std(0)
        z = (top - base) / (disp + 1e-6)
        if scale_norm == "mad":
            m = np.median(z); sd = _rsd(z) + 1e-6
        else:
            m, sd = z.mean(), z.std() + 1e-6
        zs.append(((z - m) / sd).astype(np.float32))
    Z = np.stack(zs)
    if soft > 0:
        m = Z.max(0)
        return (m + soft * np.log(np.exp((Z - m) / soft).sum(0))).astype(np.float32)
    return Z.max(0).astype(np.float32)


def _rsd_np(a, axis=0):
    m = np.median(a, axis=axis, keepdims=True)
    return np.median(np.abs(a - m), axis=axis, keepdims=False) * 1.4826
