import torch
import math

eps = 1e-8

def normalize_rows(x):
    # x: (..., 3)
    norm = torch.norm(x, dim=-1, keepdim=True).clamp_min(eps)
    return x / norm

def make_canonical(geom):
    # returns m x 3 tensor of unit vectors for the ideal geometry
    if geom == 'linear':
        U = torch.tensor([[0.,0.,1.],[0.,0.,-1.]])
    elif geom == 'trigonal planar':
        U = torch.tensor([[1.,0.,0.],
                          [-0.5, math.sqrt(3)/2,0.],
                          [-0.5,-math.sqrt(3)/2,0.]])
    elif geom == 'trigonal pyramidal':
        # approximate: three points at equal separation tilted upward
        tilt = 0.40
        base = torch.tensor([[1.,0.,-tilt],
                             [-0.5, math.sqrt(3)/2, -tilt],
                             [-0.5,-math.sqrt(3)/2,-tilt]])
        U = base
    elif geom == 'T shape':
        U = torch.tensor([[1.,0.,0.],[0.,0.,1.],[-1.,0.,0.]])
    elif geom == 'tetrahedral':
        pts = torch.tensor([[1.,1.,1.],[1.,-1.,-1.],[-1.,1.,-1.],[-1.,-1.,1.]])
        U = pts
    elif geom == 'square planar':
        U = torch.tensor([[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.],[0.,-1.,0.]])
    elif geom == 'trigonal bipyramidal':
        eq = torch.tensor([[1.,0.,0.],[-0.5, math.sqrt(3)/2,0.],[-0.5,-math.sqrt(3)/2,0.]])
        ax = torch.tensor([[0.,0.,1.],[0.,0.,-1.]])
        U = torch.vstack([eq, ax])
    elif geom == 'square pyramidal':
        sq = torch.tensor([[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.],[0,-1.,0.]])
        top = torch.tensor([[0.,0.,1.]])
        U = torch.vstack([sq, top])
    elif geom == 'octahedral':
        U = torch.tensor([[1.,0.,0.],[-1.,0.,0.],[0.,1.,0.],[0,-1.,0.],[0.,0.,1.],[0.,0.,-1.]])
    elif geom == 'pentagonal bipyramidal':
        eq = []
        for k in range(5):
            ang = 2*math.pi*k/5
            eq.append([math.cos(ang), math.sin(ang), 0.])
        ax = [[0.,0.,1.],[0.,0.,-1.]]
        U = torch.tensor(eq+ax)
    elif geom == 'pentagonal pyramidal':
        eq = []
        for k in range(5):
            ang = 2*math.pi*k/5
            eq.append([math.cos(ang), math.sin(ang), 0.])
        apex = [[0.,0.,1.]]
        U = torch.tensor(eq+apex)
    else:
        raise ValueError("Unknown geom")
    U = normalize_rows(U)
    return U  # m x 3

def soft_assign(V, U, tau=0.1, sinkhorn_iters=0):
    # V: n x 3, U: m x 3
    # returns A: n x m row-stochastic (each observed vector distributes mass over ideals)
    S = V @ U.t()  # n x m dot-products
    S = S / (tau + 0.0)
    A = torch.softmax(S, dim=1)  # row-stochastic
    if sinkhorn_iters > 0:
        K = torch.exp(S)  # unnormalized
        # simple Sinkhorn (rows then cols)
        for _ in range(sinkhorn_iters):
            K = K / (K.sum(dim=1, keepdim=True) + eps)
            K = K / (K.sum(dim=0, keepdim=True) + eps)
        A = K / (K.sum(dim=1, keepdim=True) + eps)
    return A

def procrustes_loss(coords, geom, tau=0.05, sinkhorn_iters=2):
    # coords: n x 3 (neighbor coords relative to center)
    V = normalize_rows(coords)          # n x 3
    U = make_canonical(geom).to(coords.device).float()  # m x 3
    A = soft_assign(V, U, tau=tau, sinkhorn_iters=sinkhorn_iters)  # n x m

    # Weighted covariance: V^T A U  (3x3)
    M = V.t() @ (A @ U)  # (3 x 3) because V.t(): 3xn, A@U: n? wait shapes: A (n x m) @ U (m x 3) -> n x 3, V.t() (3 x n) @ (n x 3) -> 3x3
    # SVD
    try:
        X, S, Yt = torch.svd(M)  # M = X diag(S) Yt.t()
    except Exception:
        # fallback for older torch
        X, S, Yt = torch.linalg.svd(M, full_matrices=False)
        Yt = Yt.t()
    R = Yt @ X.t()
    # align U to V via assignment then rotation
    aligned = (A @ U) @ R.t()   # (n x 3)
    loss_dir = torch.mean(torch.sum((V - aligned)**2, dim=1))
    loss = loss_dir
    return loss

def gram_loss(coords, geom, tau=0.05, sinkhorn_iters=2):
    V = normalize_rows(coords)          # n x 3
    U = make_canonical(geom).to(coords.device).float()  # m x 3
    A = soft_assign(V, U, tau=tau, sinkhorn_iters=sinkhorn_iters)  # n x m
    G_obs = V @ V.t()   # n x n
    G_ideal = U @ U.t() # m x m
    G_soft = A @ G_ideal @ A.t()  # n x n
    # use upper-triangle only
    n = G_obs.shape[0]
    iu = torch.triu_indices(n, n, offset=1)
    diff = G_obs[iu[0], iu[1]] - G_soft[iu[0], iu[1]]
    loss = torch.mean(diff**2)
    return loss
