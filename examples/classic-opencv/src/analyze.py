import cv2, numpy as np
np.set_printoptions(precision=3, suppress=True)

print("ximgproc:", hasattr(cv2, "ximgproc"))
if hasattr(cv2, "ximgproc"):
    xp = cv2.ximgproc
    for f in ["jointBilateralFilter","frangiSegmentation","spectralRemapping","directionalFilter"]:
        print("  ", f, hasattr(xp, f))

for name in ["img1","img2"]:
    bgra = cv2.imread(f"img/{name}.png", cv2.IMREAD_UNCHANGED)
    print(f"\n=== {name}  shape={bgra.shape} ===")
    for i,ch in enumerate("BGRA"):
        c = bgra[...,i]
        print(f"  ch{ch}: min={c.min()} p1={np.percentile(c,1):.1f} mean={c.mean():.2f} p99={np.percentile(c,99):.1f} max={c.max()} std={c.std():.2f}")
    # alpha fully opaque?
    print("  alpha unique(count):", np.unique(bgra[...,3])[:5], bgra[...,3].min(), bgra[...,3].max())
    bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # channel correlation -> is it truly gray?
    b,g2,r = cv2.split(bgr)
    print("  B-G std", (b.astype(int)-g2.astype(int)).std(), " R-G std", (r.astype(int)-g2.astype(int)).std())
    # gradient magnitude stats: how strong are edges vs noise
    gx = cv2.Sobel(g, cv2.CV_32F,1,0,ksize=3); gy = cv2.Sobel(g, cv2.CV_32F,0,1,ksize=3)
    gm = cv2.magnitude(gx,gy)
    print(f"  grad mag: mean={gm.mean():.2f} p50={np.percentile(gm,50):.2f} p99={np.percentile(gm,99):.2f} max={gm.max():.1f}")
    # noise estimate: sigma from Laplacian-free diff of high-freq residual
    hp = g.astype(np.float32) - cv2.GaussianBlur(g,(0,0),3).astype(np.float32)
    print(f"  high-freq resid std (texture+noise) = {hp.std():.3f}")
    # after removing low freq (large blur), what is residual contrast?
    low = cv2.GaussianBlur(g,(0,0),25).astype(np.float32)
    res = g.astype(np.float32)-low
    print(f"  lowfreq-removed resid: std={res.std():.3f} p0.5={np.percentile(res,0.5):.2f} p99.5={np.percentile(res,99.5):.2f}")
    # black-hat
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
    print(f"  blackhat15: mean={bh.mean():.2f} p99={np.percentile(bh,99):.1f} max={bh.max()}")
