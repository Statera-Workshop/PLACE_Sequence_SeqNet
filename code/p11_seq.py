"""
Phase 11 W8 - place recognition along ROUTES (PLACE), light re-implementations. KITTI Object has no second drive, so routes are synthetic:
  image route : test images (frame id % 5 == 0) are joined side by side to a strip; a 96x160 window moves 40 px per frame = database. The query traverse has another
                speed (28-52 px per frame), and every frame is changed (darker, noise, blur, small warp). Correct = within 2 database frames. value = recall@1.
                Reference: grey 32x32 pixels of the SINGLE frame.
  lidar route : 5 virtual positions (4 m apart) along x inside every test scan; query = other points, shifted up to 1 m, yaw up to 10 deg (seqlpd) / any yaw (overlapnet, one position).
                Reference: 32-bin height histogram of the single cloud.
pass >= reference + 0.05 (reference above 0.90: half of its remaining error must go; fixed before the runs); learned models also last-10% <= 0.8 x first-10% loss.
  not learned (CPU, S-run, must repeat): seqslam fabmap cohog mpf      learned: stavpr echovpr seqnet seqlpd overlapnet
"""
import argparse
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import p2common as P
import p11_place as L

W, STEP, LS = 160, 40, 10
CPU = ("seqslam", "fabmap", "cohog", "mpf")


def strip(x):                                   # n,96,320,3 uint8 -> 3,96,320n float
    return x.permute(0, 3, 1, 2).permute(1, 2, 0, 3).flatten(2).float() / 255


def views(s, x0):                               # windows of the strip at left edges x0
    i = x0.long()[:, None] + torch.arange(W, device=s.device); return s[:, :, i].permute(2, 0, 1, 3)


def dusk(x, g):                                 # condition change of the second traverse
    r = lambda *z: torch.rand(*z, device=x.device, generator=g); x = L.change(x, g); B = len(x); x = F.interpolate(F.avg_pool2d(x, 2), scale_factor=2); return ((x * (r(B, 1, 1, 1) * .35 + .25)) + torch.randn(x.shape, device=x.device, generator=g) * .05).clamp(0, 1)


def small(x, h=32, w=32):
    z = F.interpolate(x.mean(1, keepdim=True), size=(h, w), mode="area")[:, 0]; z = z.flatten(1) - z.mean((1, 2))[:, None]; return F.normalize(z, dim=1)


def routes(X, te, dev, n=150):
    s = strip(X[torch.from_numpy(np.where(te)[0][:n])].to(dev)); N = s.shape[2]; db = torch.arange(0, N - W, STEP, device=dev).float(); g = torch.Generator(dev).manual_seed(12345); v = 28 + 24 * torch.rand(len(db) * 2, device=dev, generator=g); v = F.avg_pool1d(v[None, None], 9, 1, 4)[0, 0]; q = v.cumsum(0); q = q[q < N - W]; a = views(s, db); b = torch.cat([dusk(c, g) for c in views(s, q).split(100)]); return a, b, q / STEP


def rec(S, gt, k0=LS - 1):                      # similarity query x db; only frames with a full history count
    return float(((S.argmax(1).float() - gt).abs() <= 2)[k0:].float().mean())


def seqscore(D, vs=(.6, .7, .8, .9, 1., 1.1, 1.2, 1.3, 1.4), n=LS):   # SeqSLAM line search: mean of D along straight lines that end at (query i, database j)
    Q, N = D.shape; o = torch.full_like(D, -1e9); j = torch.arange(N, device=D.device).float()
    for v in vs:
        s = torch.zeros_like(D)
        for k in range(n):
            c = (j - k * v).round().long(); ok = c >= 0; t = torch.full_like(D, -1.); t[k:] = D[:Q - k][:, c.clamp(min=0)]; t[:, ~ok] = -1.; s += t
        o = torch.maximum(o, s / n)
    return o


# ---------------------------------------------------------------- not learned
def pnorm(x, h=32, w=64, p=8):                  # patch-normalised grey thumbnail
    z = F.interpolate(x.mean(1, keepdim=True), size=(h, w), mode="area"); u = F.unfold(z, p, stride=p); u = (u - u.mean(1, keepdim=True)) / (u.std(1, keepdim=True) + .02); return u.flatten(1)


def seqslam(a, b, _):                           # difference matrix, local contrast enhancement over the database, line search
    A, B = pnorm(a), pnorm(b); D = -torch.cdist(B, A, p=1) / A.shape[1]; k = 21; m = F.avg_pool1d(D[:, None], k, 1, k // 2, count_include_pad=False)[:, 0]; v = (F.avg_pool1d(D[:, None] ** 2, k, 1, k // 2, count_include_pad=False)[:, 0] - m ** 2).clamp(min=1e-8).sqrt(); return seqscore((D - m) / v)


def hog(x, c=8):                                # smoothing, 8-bin gradient histograms per cell, L2-normalised over 2x2 cells -> B,32,11,19
    y = F.avg_pool2d(x.mean(1, keepdim=True), 5, 1, 2, count_include_pad=False); gx, gy = F.pad(y[..., 2:] - y[..., :-2], (1, 1)), F.pad(y[..., 2:, :] - y[..., :-2, :], (0, 0, 1, 1)); m = (gx ** 2 + gy ** 2).sqrt(); t = ((torch.atan2(gy, gx) % math.pi) / math.pi * 8).long().clamp(0, 7); h = F.avg_pool2d(torch.zeros(len(x), 8, *x.shape[2:], device=x.device).scatter_(1, t, m), c); b = torch.cat([h[..., :-1, :-1], h[..., 1:, :-1], h[..., :-1, 1:], h[..., 1:, 1:]], 1); return F.normalize(b, dim=1)


def cohog(a, b, _):                             # regions of interest by local entropy, HOG descriptors, convolutional matching: best database region for every query region
    A, B = hog(a).flatten(2), hog(b).flatten(2); q = (F.interpolate(b.mean(1, keepdim=True), size=(96, 160)) * 15).long()[:, 0]; H = torch.zeros(len(b), 16, 96, 160).scatter_(1, q[:, None], 1.); p = F.avg_pool2d(H, 16, 8).clamp(min=1e-6); e = -(p * p.log()).sum(1).flatten(1); w = (e >= e.median(1, keepdim=True)[0]).float(); o = []
    for i in range(len(B)):
        S = torch.einsum("dn,adm->anm", B[i], A).amax(2); o.append((S * w[i]).sum(1) / w[i].sum())
    return torch.stack(o)


def gist(x):                                    # oriented filter energies on a 4x4 grid
    y = x.mean(1, keepdim=True); t = torch.arange(-7, 8).float(); yy, xx = torch.meshgrid(t, t, indexing="ij"); k = []
    for s, f in ((1.5, .35), (3., .17)):
        for i in range(6):
            a = math.pi * i / 6; u = xx * math.cos(a) + yy * math.sin(a); z = torch.exp(-(xx ** 2 + yy ** 2) / (2 * s * s)); c = z * torch.cos(2 * math.pi * f * u); k.append(c - z * c.sum() / z.sum())
    return F.normalize(F.adaptive_avg_pool2d(F.conv2d(y, torch.stack(k)[:, None], padding=7).abs(), 4).flatten(1), dim=1)


def mpf(a, b, _):                               # hierarchical multi-process fusion: parallel techniques per tier pass their best candidates to the next tier, sequence at the end
    z = lambda S: (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True); S1 = z(hog(b).flatten(1) @ hog(a).flatten(1).T) + z(gist(b) @ gist(a).T); k1 = S1 >= S1.topk(100, 1)[0][:, -1:]; S2 = z(-torch.cdist(pnorm(b), pnorm(a), p=1)) + z(small(b) @ small(a).T); S2 = torch.where(k1, S1 + S2, S1.amin()); k2 = S2 >= S2.topk(20, 1)[0][:, -1:]; return seqscore(torch.where(k2, z(S1) + z(S2), torch.tensor(-1.)))


def fabmap(a, b, tr, words=400):                # SIFT words, Chow-Liu tree of word co-occurrence, detector model p(z|e), Bayes over places
    import cv2
    cv2.setRNGSeed(777); sf = cv2.SIFT_create(150, contrastThreshold=.01)

    def ds(x):
        o = []
        for y in x:
            g = cv2.resize((y.mean(0).numpy() * 255).astype(np.uint8), None, fx=2, fy=2); g = cv2.createCLAHE(3., (4, 4)).apply(g); d = sf.detectAndCompute(g, None)[1]; o.append(np.zeros((0, 128), np.float32) if d is None else d)
        return o
    T = ds(tr); cen = cv2.kmeans(np.concatenate(T)[::3], words, None, (3, 20, 1e-3), 1, cv2.KMEANS_PP_CENTERS)[2]; cs = (cen ** 2).sum(1)

    def bow(D):
        o = np.zeros((len(D), words), bool)
        for i, d in enumerate(D):
            if len(d):
                o[i, (cs[None] - 2 * d @ cen.T).argmin(1)] = True
        return o
    Z = bow(T).astype(float); n = len(Z); p1 = (Z.sum(0) + 1) / (n + 2); J = (Z.T @ Z + .5) / (n + 2); mi = 0
    for u in (0, 1):
        for v in (0, 1):
            pu, pv = (p1 if u else 1 - p1), (p1 if v else 1 - p1); j = J if u and v else (p1[:, None] - J if u else (p1[None] - J if v else 1 - p1[:, None] - p1[None] + J)); j = j.clip(1e-4); mi = mi + j * np.log(j / (pu[:, None] * pv[None]))
    par = np.full(words, -1); inn = np.zeros(words, bool); best, src = np.full(words, -np.inf), np.zeros(words, int); c = 0; inn[0] = True     # maximum spanning tree (Prim)
    for _ in range(words - 1):
        u = mi[c] > best; best[u], src[u] = mi[c][u], c; best[inn] = -np.inf; c = int(best.argmax()); par[c] = src[c]; inn[c] = True
    A, B = bow(ds(a)), bow(ds(b)); PD, PF = .39, .05; pe = np.where(A, PD * p1 / (PD * p1 + PF * (1 - p1)), (1 - PD) * p1 / ((1 - PD) * p1 + (1 - PF) * (1 - p1))); pa = np.where(par < 0, 0, par); c11 = (J[np.arange(words), pa] / p1[pa]).clip(1e-3, 1 - 1e-3); c10 = ((p1 - J[np.arange(words), pa]) / (1 - p1[pa])).clip(1e-3, 1 - 1e-3); S = np.zeros((len(B), len(A)))
    for i, z in enumerate(B):                   # p(z_q | z_parent, place) with the detector model and the tree conditional
        q = np.where(par < 0, p1, np.where(z[pa], c11, c10)); f = lambda e: np.where(z, PD if e else PF, 1 - PD if e else 1 - PF); prior = np.where(z, p1, 1 - p1); cz = np.where(z, q, 1 - q); num = lambda e: 1 / (1 + (prior / (1 - prior)) * (np.where(z, (1 - PD) if e else (1 - PF), PD if e else PF) / f(e)) * (cz / (1 - cz)) ** -1); S[i] = np.log(num(1)[None] * pe + num(0)[None] * (1 - pe)).sum(1)
    return torch.from_numpy(S)


# ---------------------------------------------------------------- learned, images
class Base(L.Cnn):                              # shared small CNN -> 6 x 10 cells of 192 channels; VLAD descriptor
    def __init__(s):
        super().__init__(); s.v = L.VLAD(192); s.extra()

    def extra(s):
        pass

    def desc(s, x):
        return F.normalize(s.v(s.b(x).flatten(2)), dim=1)


def nce(a, b, t=.1):
    y = torch.arange(len(a), device=a.device); S = F.normalize(a, dim=1) @ F.normalize(b, dim=1).T / t; return (F.cross_entropy(S, y) + F.cross_entropy(S.T, y)) / 2


class STAVPR(Base):                             # column features; spatial alignment by adaptive dynamic time warping, temporal alignment by local matching DTW
    def cols(s, x):
        return F.normalize(s.b(x).mean(2), dim=1)   # B,192,10

    def loss(s, A, B):                          # A, B: sequences n,LS,3,96,160 (database / query view); frame descriptors and aligned columns
        a, b = A[:, ::3].flatten(0, 1), B[:, ::3].flatten(0, 1); return nce(s.desc(a), s.desc(b)) + .5 * nce(s.cols(a).transpose(1, 2).flatten(0, 1)[::5], s.cols(b).transpose(1, 2).flatten(0, 1)[::5])

    @staticmethod
    def dtw(C):                                 # C ...,n,m cost (smaller = better); free start and end along m
        n, m = C.shape[-2:]; d = C[..., 0, :]
        for i in range(1, n):
            up = d; l = torch.cat([torch.full_like(d[..., :1], 1e3), d[..., :-1]], -1); l2 = torch.cat([torch.full_like(d[..., :2], 1e3), d[..., :-2]], -1); d = C[..., i, :] + torch.minimum(torch.minimum(up + .05, l), l2 + .05)
        return d / n

    def score(s, a, b):
        S = torch.cat([s.desc(c) for c in b.split(100)]) @ torch.cat([s.desc(c) for c in a.split(100)]).T; ca, cb = [torch.cat([s.cols(c) for c in z.split(100)]) for z in (a, b)]; top = S.topk(min(60, S.shape[1]), 1)[1]; D = torch.full_like(S, .8)
        for i in range(len(b)):
            C = 1 - torch.einsum("dn,kdm->knm", cb[i], ca[top[i]]); D[i, top[i]] = .5 * s.dtw(C).amin(-1) + .5 * (1 - S[i, top[i]])
        o = torch.full_like(S, -9.)
        for i in range(LS - 1, len(b)):         # best warped path of the last LS frames that ends at database frame j
            o[i] = -s.dtw(D[i - LS + 1:i + 1])
        return o


class SeqNet(Base):                             # temporal convolution over frame descriptors -> sequence descriptor (shortlist), then sequential matching of single descriptors
    def extra(s):
        s.t = nn.Conv1d(256, 256, 5)

    def sd(s, d):                               # n,T,256
        return F.normalize(s.t(d.transpose(1, 2)).mean(2), dim=1)

    def loss(s, A, B):
        n, T = A.shape[:2]; a, b = s.desc(A.flatten(0, 1)), s.desc(B.flatten(0, 1)); return nce(s.sd(a.view(n, T, -1)), s.sd(b.view(n, T, -1))) + nce(a[::3], b[::3])

    def score(s, a, b):
        da, db = [torch.cat([s.desc(c) for c in z.split(100)]) for z in (a, b)]; f = lambda d: s.sd(d.unfold(0, LS, 1).transpose(1, 2)); S = f(db) @ f(da).T; o = torch.full((len(b), len(a)), -9., device=a.device); k = S >= S.topk(50, 1)[0][:, -1:]; M = seqscore(db @ da.T); o[LS - 1:, LS - 1:] = torch.where(k, M[LS - 1:, LS - 1:], -5.); return o


class EchoVPR(Base):                            # descriptors drive a fixed random reservoir; only a linear read-out is trained on the single database traverse
    def extra(s, R=1500):
        g = torch.Generator().manual_seed(1); w = torch.randn(R, R, generator=g) * (torch.rand(R, R, generator=g) < .02); r = torch.linalg.eigvals(w).abs().max(); s.register_buffer("w", w / r * .9); s.register_buffer("wi", (torch.rand(R, 256, generator=g) * 2 - 1) * (torch.rand(R, 256, generator=g) < .2) * 1.5); s.R = R

    def loss(s, A, B):
        return nce(s.desc(A[:, ::3].flatten(0, 1)), s.desc(B[:, ::3].flatten(0, 1)))

    def res(s, d, a=.5):
        x = torch.zeros(s.R, device=d.device); o = []
        for u in d:
            x = (1 - a) * x + a * torch.tanh(s.wi @ (u * 8) + s.w @ x); o.append(x)
        return torch.stack(o)

    def score(s, a, b):
        da, db = [torch.cat([s.desc(c) for c in z.split(100)]) for z in (a, b)]; g = torch.Generator(a.device).manual_seed(3); X, Y = [], []; n = len(a); T = torch.exp(-((torch.arange(n, device=a.device)[:, None] - torch.arange(n, device=a.device)[None]).float() / 1.5) ** 2)
        for k in range(8):                      # the one traverse, replayed with descriptor noise and other speeds (frame index resampling)
            i = (torch.cumsum(.7 + .6 * F.avg_pool1d(torch.rand(1, 1, 2 * n, device=a.device, generator=g), 9, 1, 4)[0, 0], 0)).long(); i = i[i < n]; X.append(s.res(F.normalize(da[i] + torch.randn(len(i), 256, device=a.device, generator=g) * .03, dim=1))); Y.append(T[i])
        X, Y = torch.cat(X), torch.cat(Y); w = torch.linalg.solve(X.T @ X + 1. * torch.eye(s.R, device=a.device), X.T @ Y); return s.res(db) @ w


# ---------------------------------------------------------------- learned, LiDAR
class SeqLPD(L.LPDNet):                         # LPD-Net descriptors; coarse search with single clouds, fine sequence matching around the candidates
    pass


class OverlapNet(nn.Module):                    # Siamese range-image encoder; delta head predicts the overlap of two scans, correlation head the yaw
    W = 36

    def __init__(s):
        super().__init__(); C = L.Cc; s.f = nn.Sequential(C(3, 32), C(32, 64, (2, 2)), C(64, 64, (2, 1)), C(64, 96, (2, 1)), nn.Conv2d(96, 96, (4, 1)), nn.ReLU()); s.d = nn.Sequential(nn.Conv2d(96, 48, (1, 9), (1, 9)), nn.ReLU(), nn.Conv2d(48, 64, (9, 1), (9, 1)), nn.ReLU(), nn.Conv2d(64, 64, 3), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 4, 1))

    def enc(s, p):                              # B,96,36
        return F.adaptive_avg_pool2d(s.f(L.pano(p, 32, 144)), (1, 36))[:, :, 0]

    def yaw(s, a, b):                           # circular correlation over columns -> scores of 36 shifts
        a, b = F.normalize(a, dim=1), F.normalize(b, dim=1); return torch.stack([(a * b.roll(k, 2)).sum(1).mean(1) for k in range(36)], 1) * 20

    def ov(s, a, b):                            # yaw-aligned columns, then all pairwise absolute differences of columns
        k = s.yaw(a, b).argmax(1); i = (torch.arange(36, device=a.device)[None] - k[:, None]) % 36; b = b.gather(2, i[:, None].expand(-1, 96, -1)); return s.d((a[..., None] - b[:, :, None]).abs())[:, 0]


def lroute(x, g, yaw):                          # x B,N,3 -> database clouds B,5,n,3 and query clouds; positions 4 m apart along x
    B = len(x); n = L.LPDNet.n; o = (torch.arange(5, device=x.device) - 2.) * 4; r = lambda *z: torch.rand(*z, device=x.device, generator=g)

    def cut(sh, noise, w):
        p = L.sub(x, n * 2, g).clone(); p[..., :2] -= sh; k = p[..., :2].norm(dim=-1) < 35; j = (k.float() + r(B, n * 2) * .5).topk(n, 1)[1]; p = p.gather(1, j[..., None].expand(-1, -1, 3)); c, s = w.cos()[:, None], w.sin()[:, None]; p = torch.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1], p[..., 2]], -1); return p + torch.randn_like(p) * noise
    z = torch.zeros(B, device=x.device); A = [cut(torch.stack([o[k].expand(B), 0 * z], -1)[:, None], 0., z) for k in range(5)]; Q = [cut(torch.stack([o[k] + (r(B) - .5) * 2, (r(B) - .5) * 2], -1)[:, None], .03, (r(B) - .5) * 2 * yaw) for k in range(5)]; return torch.stack(A, 1), torch.stack(Q, 1)


M = {"stavpr": STAVPR, "seqnet": SeqNet, "echovpr": EchoVPR, "seqlpd": SeqLPD, "overlapnet": OverlapNet}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=[*CPU, *M]); ap.add_argument("--name", required=True); ap.add_argument("--frames", type=int, default=3000); ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--minutes", type=float, default=15); a = ap.parse_args(); cp = a.model in CPU; li = a.model in ("seqlpd", "overlapnet")

    def body(job):
        torch.manual_seed(P.SEED); dev = torch.device("cuda" if torch.cuda.is_available() and not cp else "cpu"); X, te = L.prep(not li, a.frames); X = torch.from_numpy(X); tr, ts = np.where(~te)[0], np.where(te)[0]; rng = np.random.RandomState(P.SEED); g = torch.Generator(dev).manual_seed(P.SEED); job.extra(data="KITTI Object, synthetic routes", seed=P.SEED, light_reimplementation=True)

        def close(v, ref, *s):
            job.res["criteria"]["metric_min"] = round(min(ref + .05, (1 + ref) / 2), 4); job.res["baseline"] = ref; job.extra(simple_reference_recall1=ref); job.finish(v, *s)
        if not li:
            A, B, gt = routes(X, te, dev); ref = rec(small(B) @ small(A).T, gt); job.extra(database=len(A), queries=len(B))
        if cp:
            T = None
            if a.model == "fabmap":
                s = strip(X[torch.from_numpy(tr[:200])]); T = views(s, torch.arange(0, s.shape[2] - W, 160))[:400]
            f = globals()[a.model]; v = [rec(f(A, B, T), gt) for _ in range(2)]; close(v[0], ref, *(("ok", "") if v[0] == v[1] else ("fail", "not_repeatable"))); return
        net = M[a.model]().to(dev); opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], 1e-3, weight_decay=1e-4); t0 = time.time(); st = 0; job.extra(params=sum(p.numel() for p in net.parameters()))
        while st < a.steps and time.time() - t0 < a.minutes * 60:
            z = max(st / a.steps, (time.time() - t0) / (a.minutes * 60)); opt.param_groups[0]["lr"] = 1e-3 * min(1., (st + 1) / 200) * (.52 + .48 * math.cos(math.pi * z))
            if li:
                x = X[rng.choice(tr, 12 if a.model == "seqlpd" else 16, False)].to(dev).float()
                if a.model == "seqlpd":
                    u, v = lroute(x, g, math.radians(10)); k = rng.randint(5, size=2); l = nce(net(torch.cat([u[:, k[0]], u[:, k[1]]])), net(torch.cat([v[:, k[0]], v[:, k[1]]])))
                else:                           # same scan, known shift and yaw -> overlap = share of points of one view that stay inside 30 m of the other and are visible at the same range
                    n = L.NP // 2; r = torch.rand(16, 3, device=dev, generator=g); sh = torch.stack([(r[:, 0] - .5) * 30, (r[:, 1] - .5) * 6], -1); w = r[:, 2] * 2 * math.pi; u, v = L.sub(x, 2 * n, g).chunk(2, 1); v = v.clone(); v[..., :2] -= sh[:, None]; ov = torch.exp(-(sh.norm(dim=1) / 9) ** 2); c, s_ = w.cos()[:, None], w.sin()[:, None]; v = torch.stack([c * v[..., 0] - s_ * v[..., 1], s_ * v[..., 0] + c * v[..., 1], v[..., 2]], -1); e, f = net.enc(u), net.enc(v); near = ov > .5; ky = (-w / (2 * math.pi) * 36).round().long() % 36; pe, pf, t = torch.cat([e, e]), torch.cat([f, f.roll(1, 0)]), torch.cat([ov, torch.zeros_like(ov)]); l = 4 * F.binary_cross_entropy_with_logits(net.ov(pe, pf), t) + (F.cross_entropy(net.yaw(e, f)[near], ky[near]) if near.any() else 0)
            else:
                i = rng.choice(len(tr) - 2, 6, False); s = torch.stack([strip(X[torch.from_numpy(tr[[k, k + 1, k + 2]])].to(dev)) for k in i]); A_, B_ = [], []
                for q in s:
                    x0 = torch.rand(1, device=dev, generator=g) * 250; u = x0 + torch.arange(LS, device=dev) * STEP; v = x0 + (torch.rand(LS, device=dev, generator=g) * 24 + 28).cumsum(0) - 40; A_.append(views(q, u.clamp(0, 799))); B_.append(views(q, (v if a.model == "seqnet" else u + (torch.rand(LS, device=dev, generator=g) - .5) * 24).clamp(0, 799)))
                A_ = torch.stack(A_); B_ = torch.stack(B_); l = net.loss(A_, dusk(B_.flatten(0, 1), g).view_as(B_))
            opt.zero_grad(set_to_none=True); l.backward(); q = nn.utils.clip_grad_norm_(net.parameters(), 1.)
            if not torch.isfinite(q):
                job.finish(None, "fail", "non_finite_gradient"); return
            opt.step(); job.log_step(st, 0, l.item()); st += 1
            if st % 500 == 0:
                print(st, round(l.item(), 4), f"{(time.time() - t0) / 60:.1f} min", flush=True)
        net.eval(); torch.save(net.state_dict(), job.dir / "model.pth"); job.extra(train_min=round((time.time() - t0) / 60, 1))
        with torch.no_grad():
            if not li:
                S = net.score(A, B); job.extra(recall1_single_descriptor=rec(torch.cat([net.desc(c) for c in B.split(100)]) @ torch.cat([net.desc(c) for c in A.split(100)]).T, gt)); close(rec(S, gt), ref); return
            g = torch.Generator(dev).manual_seed(12345); hs = lambda x: F.normalize(torch.stack([torch.histc(p[:, 2], 32, -3, 3) for p in x]), dim=1); y = torch.arange(len(ts), device=dev)
            if a.model == "seqlpd":
                D, Q, hd, hq = [], [], [], []
                for i in np.array_split(ts, max(1, len(ts) // 16)):
                    u, v = lroute(X[i].to(dev).float(), g, math.radians(10)); D.append(F.normalize(torch.stack([net(u[:, k]) for k in range(5)], 1), dim=2)); Q.append(F.normalize(torch.stack([net(v[:, k]) for k in range(5)], 1), dim=2)); hd.append(hs(u[:, 2])); hq.append(hs(v[:, 2]))
                D, Q = torch.cat(D), torch.cat(Q); C = torch.einsum("ad,bd->ab", Q[:, 2], D[:, 2]); T = torch.einsum("akd,bkd->ab", Q, D) / 5; c = C >= C.topk(min(20, len(ts)), 1)[0][:, -1:]; ref = float(((torch.cat(hq) @ torch.cat(hd).T).argmax(1) == y).float().mean()); job.extra(recall1_single_cloud=float((C.argmax(1) == y).float().mean())); close(float((torch.where(c, T, -1.).argmax(1) == y).float().mean()), ref); return
            D, Q, hd, hq = [], [], [], []
            for i in np.array_split(ts, max(1, len(ts) // 16)):
                u, v = L.sub(X[i].to(dev).float(), L.NP, g).chunk(2, 1); v, _ = L.view(v, g); D.append(net.enc(u)); Q.append(net.enc(v)); hd.append(hs(u)); hq.append(hs(v))
            D, Q = torch.cat(D), torch.cat(Q); S = torch.stack([torch.cat([net.ov(q[None].expand(len(d), -1, -1), d) for d in D.split(200)]) for q in Q]); ref = float(((torch.cat(hq) @ torch.cat(hd).T).argmax(1) == y).float().mean()); close(float((S.argmax(1) == y).float().mean()), ref)
    P.run_guarded(lambda: P.Job(a.name, "PLACE", "S-run" if cp else "S-train", "recall_at_1", criteria={"metric_min": 0.} if cp else {"loss_drop": .8, "metric_min": 0.}), body)
