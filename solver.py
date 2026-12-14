import torch

def solve_M_with_reg(Y, A, M0, lamb, data_weight=0.1):
    N, D = Y.shape
    R = A.shape[1]

    A = A.unsqueeze(2)
    AT = A.transpose(1, 2)
    AAT = torch.bmm(A, AT)
    AAT_reg = data_weight * AAT + lamb * torch.eye(R, device=A.device).unsqueeze(0)

    AAT_inv = torch.linalg.inv(AAT_reg)

    Y = Y.unsqueeze(2)
    YA = torch.bmm(Y, AT)

    numerator = data_weight * YA + lamb * M0

    M = torch.bmm(numerator, AAT_inv)

    return M


def solve_A_with_prior(Y, M, A0, lamb):
    N, D = Y.shape
    R = A0.shape[1]

    MT = M.transpose(1, 2)
    MTM = torch.bmm(MT, M)
    MTY = torch.bmm(MT, Y.unsqueeze(2))

    I = torch.eye(R, device=M.device).unsqueeze(0)
    reg = lamb * I

    A = torch.linalg.solve(MTM + reg, MTY + lamb * A0.unsqueeze(2))

    return A.squeeze(2)

def soft_threshold(X, tau):
    return torch.sign(X) * torch.clamp(torch.abs(X) - tau, min=0.0)

def tv_proximal_columnwise(A, tau):
    A_new = A.clone()
    for r in range(A.shape[1]):
        diff = A[1:, r] - A[:-1, r]
        diff_thresh = soft_threshold(diff, tau)
        A_new[0, r] = A[0, r]
        A_new[1:, r] = A_new[0, r] + torch.cumsum(diff_thresh, dim=0)
    return A_new

def solve_admm_with_tv(Y, M, A0, A_init, lamb=1e-2, beta=1e-2, gamma=1e-2, rho=1.0, max_iter=100):
    N, D = Y.shape
    _, _, R = M.shape

    A = A_init.clone().detach()
    Z1 = A.clone()
    Z2 = A.clone()
    Z3 = A.clone()

    U1 = torch.zeros_like(A)
    U2 = torch.zeros_like(A)
    U3 = torch.zeros_like(A)

    I = torch.eye(R, device=M.device).unsqueeze(0)
    MT = M.transpose(1, 2)
    MTM = torch.bmm(MT, M)
    MTY = torch.bmm(MT, Y.unsqueeze(2))

    for it in range(max_iter):
        rhs = MTY + rho * (Z1 - U1 + Z2 - U2 + Z3 - U3).unsqueeze(2)
        lhs = MTM + 3 * rho * I
        A = torch.linalg.solve(lhs, rhs).squeeze(2)

        Z1 = soft_threshold(A + U1, beta / rho)

        Z2 = tv_proximal_columnwise(A + U2, gamma / rho)

        Z3 = (rho * (A + U3) + lamb * A0) / (rho + lamb)

        U1 = U1 + A - Z1
        U2 = U2 + A - Z2
        U3 = U3 + A - Z3

        if it % 20 == 0 or it == max_iter - 1:
            residual = torch.norm(A - Z1) + torch.norm(A - Z2) + torch.norm(A - Z3)
            print(f"Iter {it:3d} | Primal residual: {residual.item():.6f}")
    return A
