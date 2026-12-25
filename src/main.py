import math
import random


def norm_ppf(p):
    a = [-3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
          1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00]
    b = [-5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
          6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00]
    d = [ 7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
          3.754408661907416e+00]
    if p < 0.02425:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p > 0.97575:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)


def block1_exp_mle(lam=0.04, m_reps=1000, seed=42):
    rng = random.Random(seed)
    ns = [5, 10, 20, 50, 100, 500, 1000, 5000, 10000]
    out = []
    for n in ns:
        ests = [1.0 / (sum(-math.log(1.0 - rng.random()) / lam for _ in range(n)) / n) for _ in range(m_reps)]
        m_hat = sum(ests) / m_reps
        bias = m_hat - lam
        mse = sum((e - lam) ** 2 for e in ests) / m_reps
        out.append((n, m_hat, bias, mse))
    return out


def block3_proportions(n=500, m=35, gamma=0.95):
    p_hat = m / n
    z = norm_ppf(0.5 + gamma / 2.0)
    se = math.sqrt(p_hat * (1.0 - p_hat) / n)
    wald = (p_hat - z * se, p_hat + z * se)
    denom = 1.0 + z * z / n
    center = (p_hat + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt(p_hat * (1.0 - p_hat) / n + z * z / (4.0 * n * n))) / denom
    wilson = (center - half, center + half)
    n_min = math.ceil((z * z) * p_hat * (1.0 - p_hat) / (0.01 ** 2))
    return p_hat, wald, wilson, n_min


if __name__ == "__main__":
    b1 = block1_exp_mle()
    print("Block 1 (n=10000):", b1[-1])
    print("Block 3:", block3_proportions())
