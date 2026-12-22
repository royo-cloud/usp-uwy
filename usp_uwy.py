"""
usp_uwy.py - USP con triángulos por año de suscripción (UWY)
Método de componentes invariantes, v1.1 (22-12-2026). Acompaña a la nota técnica v1 y a su adenda de incurridos.
Los cálculos con pagos son los de la v1.0, sin cambios. Lo nuevo es la sección 9: triángulos de incurridos.

Uso con pagos
  python usp_uwy.py                            caso de prueba (Anexo C de la nota)
  python usp_uwy.py excel/USP_UWY_v1.xlsx      tu triángulo, tal como esté en la hoja Datos del Excel
  python usp_uwy.py --simular 200              demostración por simulación siniestro a siniestro

Uso con incurridos (hacen falta los dos triángulos: incurrido y pagado)
  python usp_uwy.py --incurrido                caso de prueba de la adenda
  python usp_uwy.py --incurrido excel/USP_UWY_incurridos_v1.xlsx
  python usp_uwy.py --simular-incurrido 200    demostración por simulación

Requiere numpy y scipy (y pandas + openpyxl solo para leer Excel).

Notación
  i = año de suscripción 0..I      k = año de desarrollo contado desde el UWY
  a = año de ocurrencia - UWY (0 ó 1, contratos anuales)       d = k - a
  p[a,d] = parte del siniestro último de un UWY ocurrida en i+a y pagada en el desarrollo d
  q = parte de la exposición del último UWY aún no devengada al cierre (UPR / prima)

Componentes invariantes (valen lo mismo en base UWY y en base AY)
  phi_d  varianza por unidad de media de los siniestros individuales, lineal a trozos en d
  tauU   shock del año de suscripción      tauA  shock del año de ocurrencia
  tauC   shock del año natural (velocidad de pago, inflación); 0 = análogo al Anexo XVII
  tauE   (solo incurridos) shock del año natural en la suficiencia de las reservas de expediente
"""
import sys
import numpy as np
from scipy import stats, optimize

TAU_C_MERCADO = 0.06     # calibrado con 265 triángulos reales (5,0 % en 1988-97 y 6,7 % en 1998-2007)

# ---------------------------------------------------------------- 1. Devengo ---
_x, _w = np.polynomial.legendre.leggauss(120)
_t, _wt = 0.5 * (_x + 1), 0.5 * _w                       # cuadratura en (0,1)


def perfil_devengo(q):
    """Densidad de exposición dentro del año de ocurrencia, para a=0 y a=1.
    q=0.5: suscripción uniforme. q<0.5: mezcla con contratos al 1-ene loss-occurring."""
    if not 0 < q <= 0.5:
        raise ValueError("v1.0 cubre contratos anuales con 0 < q <= 0.5 (con q=0, UWY = AY)")
    s = 1 - 2 * q
    return np.vstack([s + (1 - s) * _t, (1 - s) * (1 - _t)])


# ------------------------------------------------------ 2. Curva de desarrollo ---
FAMILIAS = {
    "weibull":     lambda x, a, b: 1 - np.exp(-(x / b) ** a),
    "lognormal":   lambda x, a, b: stats.norm.cdf(np.log(np.maximum(x, 1e-12) / b) / a),
    "loglogistic": lambda x, a, b: x ** a / (x ** a + b ** a),
    "gamma":       lambda x, a, b: stats.gamma.cdf(x, a, scale=b),
}


def patron(fam, a, b, q, n):
    """p[a,d] en rejilla anual, normalizado a n años de desarrollo."""
    h = perfil_devengo(q)
    G = np.vstack([FAMILIAS[fam](np.maximum(d - _t, 0), a, b) for d in range(n + 1)])
    p = (h[:, None, :] * np.diff(G, axis=0)[None] * _wt).sum(axis=2)
    return p / p.sum()


def patron_uwy(p):
    u = p[0].copy()
    u[1:] += p[1, :-1]
    return u


def ajustar_curva(beta, q):
    """Elige entre 4 familias la que mejor reproduce el patrón UWY observado (ji-cuadrado)."""
    n = len(beta)
    peso = np.arange(n, 0, -1.0)

    def obj(z, fam):
        try:
            u = patron_uwy(patron(fam, *np.exp(z), q, n))
        except (FloatingPointError, ValueError):
            return 1e9
        u = np.maximum(u / u.sum(), 1e-9)
        val = (peso * (beta - u) ** 2 / u).sum()
        return val if np.isfinite(val) else 1e9

    mejor = None
    for fam in FAMILIAS:
        for ini in ([0.0, 0.0], [0.4, 0.8]):
            r = optimize.minimize(obj, ini, args=(fam,), method="Nelder-Mead",
                                  options=dict(xatol=1e-4, fatol=1e-9, maxiter=400))
            if mejor is None or r.fun < mejor[0]:
                mejor = (r.fun, fam, np.exp(r.x))
    _, fam, par = mejor
    return fam, par, patron(fam, *par, q, n)


# ------------------------------------------- 3. Componentes de dispersión ---
def base_phi(n):
    """Funciones sombrero con nudos en d = 0, 2 y n-1 (phi_d lineal a trozos)."""
    nudos = np.array([0, 2, n - 1.0])
    return np.array([np.interp(np.arange(n), nudos, e) for e in np.eye(3)])


def matrices(P, p):
    """Celdas UWY observadas y matrices de covarianza por componente, en unidades de prima (ULR = 1)."""
    n = len(P)
    B = base_phi(n)
    celdas = [(i, k) for i in range(n) for k in range(n - i)]
    N = len(celdas)
    X, D = np.zeros((N, n)), np.zeros((3, N))
    U, A, C = np.zeros((N, n)), np.zeros((N, n + 1)), np.zeros((N, n))
    for r, (i, k) in enumerate(celdas):
        X[r, k] = P[i]
        for a in (0, 1):
            d = k - a
            if d >= 0:
                m = P[i] * p[a, d]
                D[:, r] += m * B[:, d]
                U[r, i] += m
                A[r, i + a] += m
                C[r, i + k] += m
    return celdas, X, [np.diag(v) for v in D] + [U @ U.T, A @ A.T, C @ C.T]


def minque(y, X, V, theta0):
    """Sistema del estimador cuadrático insesgado MINQUE (Rao, 1971): F theta = u."""
    W = np.linalg.inv(sum(t * v for t, v in zip(theta0, V)))
    WX = W @ X
    Pi = W - WX @ np.linalg.solve(X.T @ WX, WX.T)
    PV = [Pi @ v for v in V]
    F = np.array([[np.sum(a * b.T) for b in PV] for a in PV])
    z = Pi @ y
    return F, np.array([z @ v @ z for v in V])


def resolver(F, u, activos, fijo=None):
    """Componentes >= 0: si uno sale negativo se anula y se reestiman los demás.
    fijo = (índice, valor) deja un componente dado (el shock de calendario de mercado)."""
    t = np.zeros(len(u))
    if fijo is not None:
        t[fijo[0]] = fijo[1]
        u = u - F[:, fijo[0]] * fijo[1]
    A = list(activos)
    d = np.sqrt(np.diag(F))[A]
    L = np.linalg.cholesky(F[np.ix_(A, A)] / np.outer(d, d) + 1e-10 * np.eye(len(A)))
    t[A] = optimize.nnls(L.T, np.linalg.solve(L, u[A] / d))[0] / d
    return t


# --------------------------------------------------- 4. Métodos de BE (UWY) ---
def vistas(n, dg):
    """Columnas observadas por fila cuando la última diagonal conocida es dg."""
    return [min(dg - i + 1, n) for i in range(n)]


def ultimos(Y, P, dg, metodo, prior=None, nbf=4):
    """Siniestralidad última por UWY y última esperada del UWY más reciente (para descontar lo no devengado
    con el mismo ULR que usa el método). metodo: aditivo, bf, capecod, mixto o cl.
    prior = ULR a priori por UWY; sin prior, bf y mixto usan el ratio Cape Cod.
    mixto = chain ladder salvo en los nbf UWY más recientes, que van por BF."""
    n = len(P)
    fil = vistas(n, dg)
    pag = np.array([Y[i, :fil[i]].sum() for i in range(n)])
    if metodo == "aditivo":
        m = np.array([sum(Y[i, k] for i in range(n) if k < fil[i]) / sum(P[i] for i in range(n) if k < fil[i])
                      for k in range(n)])
        return pag + np.array([P[i] * m[fil[i]:].sum() for i in range(n)]), P[-1] * m.sum()
    C = np.cumsum(Y, axis=1)
    f = np.array([sum(C[i, j + 1] for i in range(n) if j + 1 < fil[i]) / sum(C[i, j] for i in range(n) if j + 1 < fil[i])
                  for j in range(n - 1)])
    M = np.append(1 / np.cumprod(f[::-1])[::-1], 1.0)
    v = np.array([M[fil[i] - 1] for i in range(n)])                  # % desarrollado
    cl = pag / v
    if metodo == "cl":
        return cl, cl[-1]
    if metodo == "capecod":
        prior = None                                                 # Cape Cod estima su propio ratio
    pr = P * (np.asarray(prior) if prior is not None else pag.sum() / (P * v).sum())
    bf = pag + pr * (1 - v)
    return (bf if metodo in ("bf", "capecod") else np.where(np.arange(n) >= n - nbf, bf, cl)), pr[-1]


def cdr(Y, N, P, q, s10, metodo, **kw):
    """Resultado de desarrollo a un año de los siniestros ya ocurridos en I, y su BE inicial.
    Y incluye la diagonal I+1; N = pagos en I+1 de siniestros aún no ocurridos en I."""
    n = len(P)
    I = n - 1
    dg = np.add.outer(np.arange(n), np.arange(n))
    Y0 = np.where(dg <= I, Y, 0.0)
    u0, e0 = ultimos(Y0, P, I, metodo, **kw)
    u1, e1 = ultimos(np.where(dg <= n, Y, 0.0), P, I + 1, metodo, **kw)
    pag0, nueva = Y0.sum(axis=1), Y[dg == n].sum()
    R0 = (u0 - pag0).sum() - q * e0
    R1 = (u1 - pag0).sum() - nueva - (q - s10) * e1
    return R0 - (nueva - N) - R1, R0


def formas(P, p, metodo, **kw):
    """Q tales que Var(CDR) = suma de Q x componente, para el método de BE elegido.
    Gradiente del CDR en el triángulo esperado; exacto si el BE es lineal en los datos."""
    n = len(P)
    I, q, B = n - 1, p[1].sum(), base_phi(n)
    mu, Ym = np.zeros((n, 2, n)), np.zeros((n, n))
    for i in range(n):
        for a in (0, 1):
            for d in range(n - a):
                if i + a + d <= I + 1:
                    mu[i, a, d] = P[i] * p[a, d]
                    Ym[i, a + d] += mu[i, a, d]
    c, h = np.zeros((n, 2, n)), 1e-4
    for i in range(n):
        for k in range(n):
            if i + k <= n and Ym[i, k] > 0:
                v = []
                for s in (1 + h, 1 - h):
                    Z = Ym.copy()
                    Z[i, k] *= s
                    v.append(cdr(Z, mu[I, 1, 0], P, q, p[1, 0], metodo, **kw)[0])
                g = (v[0] - v[1]) / (2 * h * Ym[i, k])
                c[i, 0, k] = g
                if k >= 1:
                    c[i, 1, k - 1] = g
    c[I, 1, 0] += 1                                                  # aún no ocurrido: no es riesgo de reserva
    i_, a_, d_ = np.indices(mu.shape)
    g = c * mu
    suma = lambda idx: sum(g[idx == t].sum() ** 2 for t in range(n + 1))
    return np.r_[B @ (c ** 2 * mu).sum(axis=(0, 1)), suma(i_), suma(i_ + a_), suma(i_ + a_ + d_)]


# ------------------------------------------ 5. Espejo del Método 2 (AY, CL) ---
def cl_cdr_ay(X):
    """CDR a un año chain ladder sobre un triángulo AY incremental con la diagonal I+1."""
    n = len(X)
    I = n - 1
    C = np.cumsum(X, axis=1)
    f0 = [C[:I - j, j + 1].sum() / C[:I - j, j].sum() for j in range(n - 1)]
    f1 = [C[:I - j + 1, j + 1].sum() / C[:I - j + 1, j].sum() for j in range(n - 1)]
    return sum(C[i, I - i] * np.prod(f0[I - i:]) - C[i, I - i + 1] * np.prod(f1[I - i + 1:]) for i in range(1, n))


def espejo_merz_wuthrich(Y, p, phi, tauC2):
    """Fórmula del Método 2 con niveles AY reasignados y sigma2_d derivadas de phi (no del triángulo AY)."""
    n = len(Y)
    I, J = n - 1, n - 1
    A = p.sum(axis=0)
    M = np.cumsum(A)
    f = M[1:] / M[:-1]
    v = A * phi
    s2 = (v[1:] + (f - 1) ** 2 * np.cumsum(v)[:-1]) / M[:-1]         # = phi f (f-1) si phi es constante
    u = patron_uwy(p)
    cuota0 = np.where(u > 0, p[0] / np.maximum(u, 1e-300), 1.0)
    Z = np.zeros((n, n))
    for j in range(n):
        for d in range(n - j):
            Z[j, d] = Y[j, d] * cuota0[d]
            if j >= 1 and d + 1 < n:
                Z[j, d] += Y[j - 1, d + 1] * (1 - cuota0[d + 1])
    C = np.cumsum(Z, axis=1)
    AY = range(1, n)                                                 # el AY 0 queda incompleto
    S = np.array([C[1:max(I - j, 2), j].sum() for j in range(J)])
    Sp = np.array([C[1:I - j + 1, j].sum() for j in range(J)])
    Qd = s2 / f ** 2
    diag = np.array([C[i, I - i] for i in range(n)])
    ult = np.array([diag[i] * np.prod(f[I - i:]) for i in range(n)])
    L = np.zeros(n)
    for i in AY:
        L[i] = Qd[I - i] / S[I - i] + sum(C[I - j, j] / Sp[j] * Qd[j] / S[j] for j in range(I - i + 1, J))
    ms = sum(ult[i] ** 2 * Qd[I - i] / diag[i] for i in AY)
    ms += sum(ult[i] * ult[l] * L[min(i, l)] for i in AY for l in AY)
    if tauC2 > 0:                                                    # shock de año natural
        esp = np.array([C[a, I - a] / M[I - a] for a in range(n)])
        esp[0] = esp[1]
        dg, h = np.add.outer(np.arange(n), np.arange(n)), 1e-4
        mu = np.where(dg <= n, esp[:, None] * A, 0.0)
        for t in range(n + 1):
            r = [cl_cdr_ay(np.where(dg == t, mu * s, mu)) for s in (1 + h, 1 - h)]
            ms += tauC2 * ((r[0] - r[1]) / (2 * h)) ** 2
    R = sum(ult[i] - diag[i] for i in AY)
    return np.sqrt(ms) / R, R


# --------------------------------------------------------- 6. Método completo ---
def credibilidad(T, lento=False):
    """Factor c del Anexo XVII. lento=True para los segmentos 1, 5 y 6 del Anexo II."""
    tabla = ({5: .34, 6: .43, 7: .51, 8: .59, 9: .67, 10: .74, 11: .81, 12: .87, 13: .92, 14: .96}
             if lento else {5: .34, 6: .51, 7: .67, 8: .81, 9: .92})
    return 0.0 if T < 5 else tabla.get(T, 1.0)


def usp_uwy(Y, P, q=0.5, E_prox=None, tau_C=0.0, metodos=("aditivo", "capecod", "mixto"), prior=None, nbf=4, curva=None):
    """Y: triángulo incremental n x n (NaN en lo no observado). P: prima por UWY.
    q: UPR al cierre / prima del último UWY. E_prox: prima devengada de los próximos 12 meses.
    tau_C: 0 (análogo al Anexo XVII), un número (p. ej. TAU_C_MERCADO) o "estimar".
    curva: (familia, a, b) para fijar la curva de pago; si no, se ajusta."""
    Y, P = np.nan_to_num(np.asarray(Y, float)), np.asarray(P, float)
    n = len(P)
    I = n - 1
    S = np.array([P[:n - k].sum() for k in range(n)])
    m = np.array([Y[:n - k, k].sum() / S[k] for k in range(n)])
    lam = m.sum()                                                    # ULR
    C = np.cumsum(Y, axis=1)
    f = np.array([C[:I - j, j + 1].sum() / C[:I - j, j].sum() for j in range(I)])
    M = np.append(1 / np.cumprod(f[::-1])[::-1], 1.0)
    beta = np.maximum(np.diff(np.insert(M, 0, 0.0)), 1e-6)           # patrón UWY observado
    fam, par, p = ajustar_curva(beta, q) if curva is None else (curva[0], np.array(curva[1:]), patron(*curva, q, n))

    celdas, X, V = matrices(P, p)
    y = np.array([Y[i, k] for i, k in celdas])
    ult = np.array([C[i, I - i] / M[I - i] for i in range(n)])
    fit = np.maximum(np.array([ult[i] * beta[k] for i, k in celdas]), 1e-9)
    phi_ini = ((y - fit) ** 2 / fit).sum() / (len(y) - 2 * n + 1)    # Pearson del ajuste CL sobre UWY
    con_C = tau_C != 0
    t0 = np.r_[np.full(3, phi_ini * lam), (.1 * lam) ** 2, (.1 * lam) ** 2,
               (.05 * lam) ** 2 if tau_C == "estimar" else (tau_C * lam) ** 2 if con_C else 0.0]
    F, u = minque(y, X, V, t0)
    base = (0, 1, 2, 3, 4) + ((5,) if tau_C == "estimar" else ())
    fijo = (5, (tau_C * lam) ** 2) if con_C and tau_C != "estimar" else None
    t = resolver(F, u, base, fijo)

    B, w = base_phi(n), p.sum(axis=1)
    kappa = (w ** 2).sum()
    if E_prox is None:
        E_prox = w[0] * P[-1] + w[1] * P[-2]

    def prima(t):
        phi_med = (t[:3] @ B * p.sum(axis=0)).sum()
        return np.sqrt(phi_med / (lam ** 2 * E_prox)
                       + (t[4] + kappa * t[3] + (p.sum(axis=0) ** 2).sum() * t[5]) / lam ** 2)

    pag = np.array([C[i, I - i] for i in range(n)])
    reserva = {}
    for met in metodos:
        kw = {} if met in ("aditivo", "cl") else dict(prior=prior, nbf=nbf)
        ul, esp = ultimos(Y, P, I, met, **kw)
        R = (ul - pag).sum() - q * esp                               # BE de lo ya ocurrido
        # la forma Q se evalúa en unidades de ULR = 1; el prior se expresa relativo al ULR
        kq = dict(kw, prior=np.asarray(prior) / lam) if kw and prior is not None else kw
        Q = formas(P, p, met, **kq)
        reserva[met] = dict(BE=R, sigma=np.sqrt(t @ Q) / R, aporte=t * Q / max(t @ Q, 1e-300))
    phi = t[:3] @ B / lam
    s, R = espejo_merz_wuthrich(Y, p, phi, t[5] / lam ** 2)
    reserva["espejo Merz-Wüthrich"] = dict(BE=R, sigma=s, aporte=None)
    return dict(ULR=lam, familia=fam, curva=par, p=p, q=q, kappa=kappa, phi=phi, F=F, u=u, theta=t,
                tauU=np.sqrt(t[3]) / lam, tauA=np.sqrt(t[4]) / lam, tauC=np.sqrt(t[5]) / lam,
                reserva=reserva, sigma_prima=prima(t),
                sigma_prima_solo_U=prima(resolver(F, u, [b for b in base if b != 4], fijo)),
                sigma_prima_solo_A=prima(resolver(F, u, [b for b in base if b != 3], fijo)))


def informe(Y, P, q=0.5, **kw):
    a, b = usp_uwy(Y, P, q, **kw), usp_uwy(Y, P, q, tau_C=TAU_C_MERCADO, **kw)
    n = len(P)
    print(f"  Curva {a['familia']} {np.round(a['curva'], 4)}   ULR {a['ULR']:.4f}   q {q:.3f}   kappa {a['kappa']:.3f}")
    print(f"  phi_d {np.round(a['phi'], 4)}")
    print(f"  tauU {a['tauU']:.4f}   tauA {a['tauA']:.4f}")
    print(f"  {'Riesgo de reserva':24s}{'BE ocurrido':>12s}{'sigma':>10s}{'con shock de año natural ' + format(TAU_C_MERCADO, '.0%'):>36s}")
    for met in a["reserva"]:
        print(f"  {met:24s}{a['reserva'][met]['BE']:12.2f}{a['reserva'][met]['sigma']:10.4f}{b['reserva'][met]['sigma']:36.4f}")
    print(f"  Riesgo de prima: sigma {a['sigma_prima']:.4f}   (si el shock es solo de suscripción "
          f"{a['sigma_prima_solo_U']:.4f}; si es solo de ocurrencia {a['sigma_prima_solo_A']:.4f})")
    print(f"  Credibilidad c del Anexo XVII con {n} años: {credibilidad(n):.0%} (segmentos 1, 5 y 6: {credibilidad(n, True):.0%})")
    return a


# --------------------------------------------------------------- 7. Datos ----
def leer_excel(ruta, acumulado=False):
    """Lee el libro USP_UWY (hoja Datos) o una hoja simple con columnas UWY | Prima | 0 | 1 | 2 | ...
    Devuelve triángulo incremental, prima y q (None si el fichero no lo trae)."""
    import pandas as pd
    hojas = pd.read_excel(ruta, sheet_name=None, header=None)
    if "Datos" in hojas:
        d = hojas["Datos"]
        Y, P, q = d.iloc[15:27, 2:14].to_numpy(float), d.iloc[15:27, 1].to_numpy(float), float(d.iloc[3, 1])
    else:
        d = next(iter(hojas.values())).iloc[1:]
        P, q = d.iloc[:, 1].to_numpy(float), None
        Y = d.iloc[:, 2:2 + len(P)].to_numpy(float)
    if acumulado:
        Y = np.diff(np.hstack([np.zeros((len(P), 1)), Y]), axis=1)
    return Y, P, q


CASO_P = np.array([103, 110, 105, 118, 125, 112, 130, 138, 133, 150, 160, 155])
CASO_Y = np.full((12, 12), np.nan)
CASO_Y[0, :12] = [5.96, 18.34, 16.64, 8.32, 3.90, 0.95, 0.87, 1.49, 0.16, 0.27, 0.19, 0.00]
CASO_Y[1, :11] = [4.95, 28.13, 22.25, 9.62, 4.26, 2.20, 2.27, 2.23, 0.06, 0.14, 0.00]
CASO_Y[2, :10] = [6.17, 21.58, 19.61, 12.15, 5.84, 5.57, 1.05, 1.44, 0.32, 0.00]
CASO_Y[3, :9] = [9.33, 34.45, 22.35, 14.54, 6.76, 2.29, 2.51, 1.31, 0.61]
CASO_Y[4, :8] = [8.20, 26.86, 20.10, 8.42, 6.55, 1.56, 0.72, 1.53]
CASO_Y[5, :7] = [7.46, 27.11, 22.93, 10.95, 6.40, 4.02, 6.11]
CASO_Y[6, :6] = [8.02, 25.19, 24.64, 14.17, 6.33, 3.34]
CASO_Y[7, :5] = [4.56, 24.84, 18.39, 12.65, 5.39]
CASO_Y[8, :4] = [7.57, 29.46, 23.60, 12.88]
CASO_Y[9, :3] = [9.04, 28.89, 19.72]
CASO_Y[10, :2] = [10.51, 46.52]
CASO_Y[11, :1] = [5.51]


# ---------------------------------------------------- 8. Demostración --------
def simular_cartera(rng, P, lam=.7, sev=.12, cv=2., forma=1.1, escala=.8, lag=.8, npag=1., tU=.1, tA=.1):
    """Siniestro a siniestro: pagos parciales, siniestros grandes más lentos. P incluye el UWY -1.
    Devuelve subceldas X[i, a, d]."""
    n = len(P) - 1
    ln = lambda c, size: np.exp(rng.normal(-np.log(1 + c * c) / 2, np.sqrt(np.log(1 + c * c)), size))
    th, ps = ln(tU, n + 1), ln(tA, n + 2)
    X = np.zeros((n + 1, 2, n))
    for i in range(n + 1):
        for a in (0, 1):
            c = rng.poisson(P[i] * lam / sev * .5 * th[i] * ps[i + a])
            t = np.sqrt(rng.random(c))
            t = 1 - t if a else t
            z = ln(cv, c)
            x = sev * z
            lento = (z * np.sqrt(1 + cv * cv)) ** .12
            T = t + escala * lento * rng.exponential(size=c) ** (1 / forma)
            m = np.minimum(1 + rng.poisson(npag * z ** .3), 10)
            idx = np.repeat(np.arange(c), m)
            peso = rng.exponential(size=len(idx))
            peso /= np.bincount(idx, peso, c)[idx]
            paso = lag * lento[idx] * rng.exponential(size=len(idx))
            ini = np.r_[0, np.cumsum(m)[:-1]]
            paso[ini] = 0
            ac = np.cumsum(paso)
            d = (T[idx] + ac - ac[ini][idx]).astype(int)
            ok = d < n
            np.add.at(X[i, a], d[ok], (x[idx] * peso)[ok])
    return X


def a_uwy(X):
    n = X.shape[2]
    Y = X[1:, 0].copy()
    Y[:, 1:] += X[1:, 1, :n - 1]
    return Y


def a_ay(X):
    return X[1:, 0] + X[:-1, 1]


def recortar(Y):
    n = len(Y)
    return np.where(np.add.outer(np.arange(n), np.arange(n)) <= n - 1, Y, np.nan)


def chain_ladder(Y):
    n = len(Y)
    C = np.cumsum(np.nan_to_num(Y), axis=1)
    return C, np.array([C[:n - 1 - j, j + 1].sum() / C[:n - 1 - j, j].sum() for j in range(n - 1)])


def merz_wuthrich(Z):
    """Método 2 del Anexo XVII sobre un triángulo incremental: sqrt(MSEP) / reserva."""
    n = len(Z)
    I, J = n - 1, n - 1
    C, f = chain_ladder(Z)
    s2 = np.zeros(J)
    for j in range(J - 1):
        c = C[:I - j, j]
        s2[j] = (c * (C[:I - j, j + 1] / c - f[j]) ** 2).sum() / (I - j - 1)
    s2[J - 1] = min(s2[J - 2], s2[J - 3], s2[J - 2] ** 2 / s2[J - 3] if s2[J - 3] > 0 else 0)
    S = np.array([C[:I - j, j].sum() for j in range(J)])
    Sp = np.array([C[:I - j + 1, j].sum() for j in range(J)])
    Qd = s2 / f ** 2
    diag = np.array([C[i, I - i] for i in range(n)])
    ult = np.array([diag[i] * np.prod(f[I - i:]) for i in range(n)])
    L = np.zeros(n)
    for i in range(1, n):
        L[i] = Qd[I - i] / S[I - i] + sum(C[I - j, j] / Sp[j] * Qd[j] / S[j] for j in range(I - i + 1, J))
    ms = sum(ult[i] ** 2 * Qd[I - i] / diag[i] for i in range(1, n))
    ms += sum(ult[i] * ult[l] * L[min(i, l)] for i in range(1, n) for l in range(1, n))
    return np.sqrt(ms) / (ult - diag).sum()


def demostracion(N, semilla=1):
    rng = np.random.default_rng(semilla)
    P = 100 * np.array([1, 1.03, 1.10, 1.05, 1.18, 1.25, 1.12, 1.30, 1.38, 1.33, 1.50, 1.60, 1.55])
    filas = []
    for s in range(N):
        X = simular_cartera(rng, P)
        Y, Z = recortar(a_uwy(X)), recortar(a_ay(X))
        r = usp_uwy(Y, P[1:], metodos=("aditivo",))
        filas.append([merz_wuthrich(Z), merz_wuthrich(Y), r["reserva"]["espejo Merz-Wüthrich"]["sigma"],
                      r["reserva"]["aditivo"]["sigma"], r["sigma_prima"]])
        if (s + 1) % 50 == 0:
            print(f"  {s + 1}/{N}", flush=True)
    F = np.array(filas)
    print("\n  Media de cada estimador (cartera tipo Autos RC, tauU = tauA = 10%)")
    for nom, c in (("Merz-Wüthrich sobre AY (referencia)", 0), ("Merz-Wüthrich directo sobre UWY", 1),
                   ("Espejo de Merz-Wüthrich desde UWY", 2), ("Sigma de reserva aditiva desde UWY", 3),
                   ("Sigma de prima desde UWY", 4)):
        print(f"  {nom:40s} {F[:, c].mean():.4f}   CV {F[:, c].std() / F[:, c].mean():.2f}")
    return F


# ------------------------------------------------------- 9. Incurridos (v1.1) ---
# Qué cambia frente a pagos
#   a) La media puede pasar del 100 % y bajar: M(k) = (1 + c) F1(k) - c F2(k), con F2 más lenta que F1.
#   b) La varianza no es proporcional a la media (que puede ser cero o negativa): lleva su propia curva,
#      la de actividad, siempre positiva y ajustada a las varianzas por columna del triángulo UWY.
#   c) La reasignación a año de ocurrencia se hace sobre acumulados.
#   d) Un cambio de criterio en los expedientes mueve toda la diagonal en proporción a la reserva pendiente
#      y revierte al año siguiente: componente tauE, que se estima con los triángulos incurrido y pagado.
#   e) El denominador de sigma es la provisión completa (expedientes + IBNR), nunca el IBNR solo.
FORMAS = {"weibull": np.linspace(.45, 3.0, 16), "lognormal": np.linspace(.35, 2.2, 16)}
ESCALA0, PASO, NESC = .04, 1.2, 30           # escalas .04, .048, ... (30 valores)
SALTOS = (5, 10)                             # F2 usa una escala 1.2^5 o 1.2^10 veces mayor
SUELO = 1.5e-4                               # actividad mínima por subcelda
PESOS_SHOCK = np.array([0, .05, .1, .2, .3, .45, .6, .8])


def tabla_curvas(n, q):
    """Tabla única de curvas para la media, los pagos y la actividad. p[g,a,d] sin normalizar."""
    h = perfil_devengo(q)
    p, ini, nom = [], [], []
    for fam, formas_ in FORMAS.items():
        for a in formas_:
            for j in range(NESC + max(SALTOS)):
                b = ESCALA0 * PASO ** j
                G = np.vstack([FAMILIAS[fam](np.maximum(d - _t, 0), a, b) for d in range(n + 1)])
                p.append((h[:, None, :] * np.diff(G, axis=0)[None] * _wt).sum(axis=2))
                ini.append(j < NESC)
                nom.append((fam, a, b))
    p, ini = np.array(p), np.array(ini)
    u = p[:, 0].copy()
    u[:, 1:] += p[:, 1, :-1]
    z, tot = u.sum(axis=1), p.sum(axis=(1, 2))
    A = (1 - 2 * n * SUELO) * p / tot[:, None, None] + SUELO         # curvas de actividad (suman 1)
    UA = A[:, 0].copy()
    UA[:, 1:] += A[:, 1, :-1]
    return dict(p=p, z=z, MU=np.cumsum(u, axis=1) / z[:, None], media=ini & (z > .3), nom=nom,
                A=A, UA=UA, activ=ini & (tot > .5))


def factores_cl(C):
    n = len(C)
    f = np.array([C[:n - 1 - j, j + 1].sum() / C[:n - 1 - j, j].sum() for j in range(n - 1)])
    return f, np.append(1 / np.cumprod(f[::-1])[::-1], 1.0)


def curva_media(M, tab):
    """(1+c) F1 - c F2 sobre el acumulado UWY observado M; c >= 0 sale en forma cerrada para cada curva."""
    n = len(M)
    w, ix, mejor = np.arange(n, 0, -1.0), np.where(tab["media"])[0], None
    for r in SALTOS:
        a = tab["MU"][ix]
        df, e = a - tab["MU"][ix + r], M - a
        c = np.clip((e * df * w).sum(axis=1) / np.maximum((df * df * w).sum(axis=1), 1e-12), 0, 1.5)
        o = ((e - c[:, None] * df) ** 2 * w).sum(axis=1)
        g = o.argmin()
        if mejor is None or o[g] < mejor[0]:
            mejor = (o[g], ix[g], r, c[g])
    _, g, r, c = mejor
    p = (1 + c) * tab["p"][g] / tab["z"][g] - c * tab["p"][g + r] / tab["z"][g + r]
    return p / p.sum(), dict(curva=tab["nom"][g], curva2=tab["nom"][g + r], sobrepaso=c, fila=g, fila2=g + r)


def curva_actividad(Y, P, tab):
    """Curva de la varianza: verosimilitud ji-cuadrado de las varianzas por columna del ajuste aditivo.
    Cada columna mezcla ruido de siniestros (peso 1-w) y shock de nivel (peso w)."""
    n = len(P)
    S = np.array([P[:n - k].sum() for k in range(n - 1)])
    m = np.array([Y[:n - k, k].sum() for k in range(n - 1)]) / S
    gl = np.arange(n - 1, 0, -1.0)
    s2 = np.maximum([(Y[:n - k, k] ** 2 / P[:n - k]).sum() - m[k] ** 2 * S[k] for k in range(n - 1)], 0) / gl
    ck = np.array([m[k] ** 2 * (S[k] - (P[:n - k] ** 2).sum() / S[k]) for k in range(n - 1)]) / gl
    s2 = np.maximum(s2, 3e-4 * (s2 * gl).sum() / gl.sum())
    ix = np.where(tab["activ"])[0]
    U = tab["UA"][ix][:, :n - 1]
    su = U.sum(axis=1)
    h = ((1 - PESOS_SHOCK)[None, :, None] * (U / su[:, None])[:, None, :]
         + PESOS_SHOCK[None, :, None] * (ck / ck.sum())[None, None, :])
    V = (gl * s2 / h).sum(axis=2) / gl.sum()
    g, w = np.unravel_index((gl.sum() * np.log(V) + (gl * np.log(h)).sum(axis=2)).argmin(), V.shape)
    return tab["A"][ix[g]], V[g, w] * (1 - PESOS_SHOCK[w]) / su[g], dict(curva=tab["nom"][ix[g]], fila=ix[g],
                                                                         w=PESOS_SHOCK[w])


def gradiente(P, p, metodo, **kw):
    """Derivada del CDR a un año respecto de cada subcelda (i, a, d), en el triángulo esperado (ULR = 1)."""
    n = len(P)
    I, q = n - 1, p[1].sum()
    Ym = np.zeros((n, n))
    for i in range(n):
        for a in (0, 1):
            for d in range(n - a):
                if i + a + d <= I + 1:
                    Ym[i, a + d] += P[i] * p[a, d]
    N, c = P[I] * p[1, 0], np.zeros((n, 2, n))
    for i in range(n):
        for k in range(min(n, n - i + 1)):
            v, h = [], 1e-4 * P[i]
            for s in (h, -h):
                Z = Ym.copy()
                Z[i, k] += s
                v.append(cdr(Z, N, P, q, p[1, 0], metodo, **kw)[0])
            g = (v[0] - v[1]) / (2 * h)
            c[i, 0, k] = g
            if k >= 1:
                c[i, 1, k - 1] = g
    c[I, 1, 0] += 1                                                  # aún no ocurrido: no es riesgo de reserva
    i_, a_, d_ = np.indices(c.shape)
    c[(i_ + a_ + d_ > I + 1) | (a_ + d_ > I)] = 0
    return c


def usp_uwy_incurrido(Yi, Yp, P, q=0.5, tau_E="estimar", metodos=("aditivo", "capecod", "mixto"), prior=None, nbf=4):
    """Yi, Yp: triángulos UWY INCREMENTALES de incurrido declarado y de pagos. P: prima por UWY.
    tau_E: "estimar" (recomendado), 0 (análogo al Anexo XVII) o un número.
    Devuelve sigma de reserva sobre la provisión completa. La sigma de prima se saca de los pagos."""
    Yi, Yp, P = np.nan_to_num(np.asarray(Yi, float)), np.nan_to_num(np.asarray(Yp, float)), np.asarray(P, float)
    n = len(P)
    I, tab = n - 1, tabla_curvas(n, q)
    Ci, Cp = np.cumsum(Yi, axis=1), np.cumsum(Yp, axis=1)
    S = np.array([P[:n - k].sum() for k in range(n)])
    lam = sum(Yi[:n - k, k].sum() / S[k] for k in range(n))          # ULR
    p, dm = curva_media(factores_cl(Ci)[1], tab)
    pp, dp = curva_media(factores_cl(Cp)[1], tab)
    A, phi_ini, da = curva_actividad(Yi, P, tab)
    pi = np.clip(Cp[0, -1] / Ci[0, -1], .3, 1.0)                     # pagado / incurrido del UWY más antiguo
    osr = np.maximum(np.cumsum(p, axis=1) - pi * np.cumsum(pp, axis=1), 0)      # reserva de expediente por subcelda
    ac = A.sum(axis=0)
    tarde = np.cumsum(ac) - ac / 2
    B = np.array([1 - tarde, tarde])                                 # dispersión temprana y tardía

    celdas = [(i, k) for i in range(n) for k in range(n - i)]
    N = len(celdas)
    X, D, U, V, E = np.zeros((N, n)), np.zeros((2, N)), np.zeros((N, n)), np.zeros((N, n + 1)), np.zeros((N, n))
    for r, (i, k) in enumerate(celdas):
        X[r, k] = P[i]
        for a in (0, 1):
            d = k - a
            if d >= 0:
                D[:, r] += P[i] * A[a, d] * B[:, d]
                U[r, i] += P[i] * p[a, d]
                V[r, i + a] += P[i] * p[a, d]
                E[r, i + k] += P[i] * osr[a, d]
                if d >= 1:
                    E[r, i + k - 1] -= P[i] * osr[a, d - 1]          # lo añadido un año revierte al siguiente
    y = np.array([Yi[i, k] for i, k in celdas])
    con_E = tau_E == "estimar" or tau_E > 0
    t0 = np.r_[phi_ini, phi_ini, (.1 * lam) ** 2, (.1 * lam) ** 2,
               (.05 * lam) ** 2 if tau_E == "estimar" else (tau_E * lam) ** 2 if con_E else 0.0]
    F, u = minque(y, X, [np.diag(D[0]), np.diag(D[1]), U @ U.T, V @ V.T, E @ E.T], t0)
    t = resolver(F, u, (0, 1, 2, 3) + ((4,) if tau_E == "estimar" else ()),
                 (4, t0[4]) if con_E and tau_E != "estimar" else None)

    diag, pagado = np.array([Ci[i, I - i] for i in range(n)]), np.array([Cp[i, I - i] for i in range(n)])
    exped = (diag - pagado).sum()                                    # toda la reserva de expediente es de lo ya ocurrido
    i_, a_, d_ = np.indices((n, 2, n))
    suma = lambda x, idx: np.bincount(idx.ravel(), x.ravel(), 2 * n + 2)
    Pi, ant = P[:, None, None], np.zeros((2, n))
    ant[:, 1:] = osr[:, :-1]
    reserva = {}
    for met in metodos:
        kw = {} if met in ("aditivo", "cl") else dict(prior=prior, nbf=nbf)
        ul, esp = ultimos(Yi, P, I, met, **kw)
        be = (ul - diag).sum() - q * esp + exped                     # expedientes + IBNR de lo ya ocurrido
        c = gradiente(P, p, met, **(dict(kw, prior=np.asarray(prior) / lam) if kw and prior is not None else kw))
        t_ = i_ + a_ + d_
        rE = suma(c * Pi * osr, t_) - np.r_[suma(c * Pi * ant, t_)[1:], 0]
        Q = np.r_[[(c ** 2 * Pi * A * b).sum() for b in B], (suma(c * Pi * p, i_) ** 2).sum(),
                  (suma(c * Pi * p, i_ + a_) ** 2).sum(), (rE ** 2).sum()]
        reserva[met] = dict(BE=be, IBNR=be - exped, sigma=np.sqrt(t @ Q) / be, aporte=t * Q / max(t @ Q, 1e-300))

    # Espejo del Método 2: niveles AY reasignados sobre ACUMULADOS, sigma2_d desde la actividad
    M0, M1 = np.cumsum(p[0]), np.r_[0, np.cumsum(p[1])[:-1]]
    c0 = np.clip(M0 / (M0 + M1), 0, 1)
    CA = Ci * c0
    CA[1:, :-1] += Ci[:-1, 1:] * (1 - c0[1:])
    a_d = p.sum(axis=0)
    MA = np.cumsum(a_d)
    f, v = MA[1:] / MA[:-1], (t[:2] @ B) * ac / lam
    s2 = (v[1:] + (f - 1) ** 2 * np.cumsum(v)[:-1]) / MA[:-1]
    ms, R = msep_metodo2(CA, f, s2)
    aporte_E = 0.0
    if t[4] > 0:
        esp = np.array([CA[j, I - j] / MA[I - j] for j in range(n)])
        esp[0] = esp[1]
        dg, h, o_d = np.add.outer(np.arange(n), np.arange(n)), 1e-3, osr.sum(axis=0)
        mu = np.where(dg <= n, esp[:, None] * a_d, 0.0)
        for s in range(n + 1):
            g = np.where(dg == s, esp[:, None] * o_d, 0) - np.where(dg == s + 1, esp[:, None] * np.r_[0, o_d[:-1]], 0)
            g = np.where(dg <= n, g, 0.0)
            aporte_E += t[4] / lam ** 2 * ((cl_cdr_ay(mu + h * g) - cl_cdr_ay(mu - h * g)) / (2 * h)) ** 2
    reserva["espejo Merz-Wüthrich"] = dict(BE=R + exped, IBNR=R, sigma=np.sqrt(ms + aporte_E) / (R + exped), aporte=None)
    return dict(ULR=lam, media=dm, pagos=dp, actividad=da, p=p, A=A, os=osr, phi=t[:2] / lam, theta=t, F=F, u=u,
                theta0=t0, tauU=np.sqrt(t[2]) / lam, tauA=np.sqrt(t[3]) / lam, tauE=np.sqrt(t[4]) / lam,
                expedientes=exped, reserva=reserva)


def msep_metodo2(C, f, s2):
    """MSEP a un año (letra D del Anexo XVII) con f_d y sigma2_d dadas y el AY 0 incompleto."""
    n = len(C)
    I = J = n - 1
    AY = range(1, n)
    S = np.array([C[1:max(I - j, 2), j].sum() for j in range(J)])
    Sp = np.array([C[1:I - j + 1, j].sum() for j in range(J)])
    Qd = s2 / f ** 2
    diag = np.array([C[i, I - i] for i in range(n)])
    ult = np.array([diag[i] * np.prod(f[I - i:]) for i in range(n)])
    L = np.zeros(n)
    for i in AY:
        L[i] = Qd[I - i] / S[I - i] + sum(C[I - j, j] / Sp[j] * Qd[j] / S[j] for j in range(I - i + 1, J))
    ms = sum(ult[i] ** 2 * Qd[I - i] / diag[i] for i in AY)
    ms += sum(ult[i] * ult[l] * L[min(i, l)] for i in AY for l in AY)
    return ms, sum(ult[i] - diag[i] for i in AY)


def incrementar(C):
    return np.diff(np.hstack([np.zeros((len(C), 1)), C]), axis=1)


CASO_I_P = np.array([103, 110, 105, 118, 125, 112, 130, 138, 133, 150, 160, 155])
CASO_I_INC = np.full((12, 12), np.nan)                  # acumulado
CASO_I_INC[0, :12] = [25.60, 61.22, 61.90, 60.92, 61.10, 60.37, 60.89, 60.88, 60.88, 60.88, 60.88, 60.88]
CASO_I_INC[1, :11] = [16.24, 58.41, 62.68, 66.14, 66.17, 65.50, 65.16, 64.88, 65.03, 64.56, 65.64]
CASO_I_INC[2, :10] = [30.53, 79.00, 81.76, 82.98, 79.84, 79.64, 79.52, 80.00, 80.18, 80.21]
CASO_I_INC[3, :9] = [28.64, 93.59, 101.64, 103.10, 101.72, 101.84, 102.21, 101.72, 101.85]
CASO_I_INC[4, :8] = [32.17, 87.03, 94.52, 94.16, 93.15, 94.08, 93.18, 92.77]
CASO_I_INC[5, :7] = [34.62, 102.85, 103.21, 97.06, 98.83, 97.60, 98.53]
CASO_I_INC[6, :6] = [41.36, 107.38, 110.38, 114.82, 113.56, 114.20]
CASO_I_INC[7, :5] = [36.31, 96.92, 103.42, 100.42, 101.62]
CASO_I_INC[8, :4] = [25.66, 77.06, 79.92, 78.40]
CASO_I_INC[9, :3] = [34.65, 94.63, 103.85]
CASO_I_INC[10, :2] = [29.08, 110.34]
CASO_I_INC[11, :1] = [51.45]
CASO_I_PAG = np.full((12, 12), np.nan)                  # acumulado
CASO_I_PAG[0, :12] = [6.19, 26.87, 44.39, 53.35, 56.97, 59.09, 60.72, 60.84, 60.84, 60.88, 60.88, 60.88]
CASO_I_PAG[1, :11] = [4.90, 26.50, 45.08, 53.25, 58.26, 61.46, 62.04, 62.17, 62.24, 63.65, 63.81]
CASO_I_PAG[2, :10] = [8.66, 36.72, 60.15, 69.16, 74.30, 76.27, 77.82, 78.71, 79.65, 79.67]
CASO_I_PAG[3, :9] = [8.97, 46.51, 70.95, 86.02, 95.21, 99.42, 100.23, 101.06, 101.43]
CASO_I_PAG[4, :8] = [10.94, 40.20, 64.79, 80.41, 86.85, 88.58, 90.16, 91.66]
CASO_I_PAG[5, :7] = [8.15, 39.17, 62.34, 73.65, 81.29, 87.49, 89.77]
CASO_I_PAG[6, :6] = [8.77, 49.05, 76.13, 95.23, 104.77, 110.97]
CASO_I_PAG[7, :5] = [7.69, 42.23, 68.72, 84.15, 91.03]
CASO_I_PAG[8, :4] = [7.06, 32.70, 59.16, 67.55]
CASO_I_PAG[9, :3] = [10.21, 42.65, 68.30]
CASO_I_PAG[10, :2] = [7.47, 41.62]
CASO_I_PAG[11, :1] = [8.98]


def informe_incurrido(Yi, Yp, P, q=0.5, **kw):
    a, b = usp_uwy_incurrido(Yi, Yp, P, q, tau_E=0, **kw), usp_uwy_incurrido(Yi, Yp, P, q, tau_E="estimar", **kw)
    n = len(P)
    print(f"  ULR {a['ULR']:.4f}   reservas de expediente {a['expedientes']:.2f}   q {q:.3f}")
    print(f"  Curva media {a['media']['curva'][0]}, sobrepaso {a['media']['sobrepaso']:.3f}   "
          f"curva de actividad {a['actividad']['curva'][0]}")
    print(f"  Sin tauE: tauU {a['tauU']:.4f}  tauA {a['tauA']:.4f}   |   con tauE: tauU {b['tauU']:.4f}  "
          f"tauA {b['tauA']:.4f}  tauE {b['tauE']:.4f}")
    print(f"  {'Riesgo de reserva':24s}{'IBNR':>9s}{'Provisión':>11s}{'sin tauE':>11s}{'con tauE':>11s}")
    for met in a["reserva"]:
        r, s = a["reserva"][met], b["reserva"][met]
        print(f"  {met:24s}{r['IBNR']:9.2f}{r['BE']:11.2f}{r['sigma']:11.4f}{s['sigma']:11.4f}")
    print(f"  Sigma de prima: úsala de los pagos -> {usp_uwy(Yp, P, q)['sigma_prima']:.4f}")
    print(f"  Credibilidad c del Anexo XVII con {n} años: {credibilidad(n):.0%} (segmentos 1, 5 y 6: "
          f"{credibilidad(n, True):.0%}). Ojo: el Método 2 del Anexo XVII pide pagos acumulados, no incurridos.")
    return a, b


def leer_excel_incurrido(ruta):
    """Lee la hoja Datos del libro USP_UWY_incurridos_v1.xlsx. Devuelve incurrido y pagos incrementales, prima y q."""
    import pandas as pd
    d = pd.read_excel(ruta, sheet_name="Datos", header=None)
    T = [d.iloc[f:f + 12, 2:14].to_numpy(float) for f in (10, 26)]
    if str(d.iloc[4, 1]).strip().upper() != "INCREMENTAL":
        T = [incrementar(t) for t in T]
    return T[0], T[1], d.iloc[10:22, 1].to_numpy(float), float(d.iloc[3, 1])


def simular_incurrido(rng, P, lam=.7, sev=.12, cv=2., forma=1.1, escala=.8, lag=.8, npag=1., tU=.08, tA=.08,
                      sesgo=1.1, ruido=.4, revisa=.4, tE=.05, rho=.5):
    """Como simular_cartera, con reserva de expediente: estimación con sesgo y ruido, revisiones anuales y un nivel
    de suficiencia por año natural (AR1). Devuelve pagos e incurrido por subcelda [i, a, d]."""
    n = len(P) - 1
    ln = lambda c, size: np.exp(rng.normal(-np.log(1 + c * c) / 2, np.sqrt(np.log(1 + c * c)), size))
    th, ps, sE = ln(tU, n + 1), ln(tA, n + 2), np.sqrt(np.log(1 + tE * tE))
    nivel = np.empty(2 * n + 3)
    nivel[0] = sE * rng.normal()
    for j in range(1, len(nivel)):
        nivel[j] = rho * nivel[j - 1] + np.sqrt(1 - rho ** 2) * sE * rng.normal()
    nivel = np.exp(nivel - sE ** 2 / 2)
    X, Z = np.zeros((n + 1, 2, n)), np.zeros((n + 1, 2, n))
    anyos = np.arange(n)
    for i in range(n + 1):
        for a in (0, 1):
            c = rng.poisson(P[i] * lam / sev * .5 * th[i] * ps[i + a])
            if c == 0:
                continue
            t = np.sqrt(rng.random(c))
            t = 1 - t if a else t
            z = ln(cv, c)
            x, lento = sev * z, (z * np.sqrt(1 + cv * cv)) ** .12
            T = t + escala * lento * rng.exponential(size=c) ** (1 / forma)
            decl = np.minimum(t + .35 * escala * lento * rng.exponential(size=c), T)
            m = np.minimum(1 + rng.poisson(npag * z ** .3), 10)
            idx, ini = np.repeat(np.arange(c), m), np.r_[0, np.cumsum(m)[:-1]]
            peso = rng.exponential(size=len(idx))
            peso /= np.bincount(idx, peso, c)[idx]
            paso = lag * lento[idx] * rng.exponential(size=len(idx))
            paso[ini] = 0
            ac = np.cumsum(paso)
            tt = T[idx] + ac - ac[ini][idx]
            pag = np.array([np.bincount(idx, peso * (tt < d + 1), c) for d in anyos]).T         # % pagado al cierre de d
            abierto = tt[ini + m - 1][:, None] >= anyos + 1
            err, d0 = ln(ruido, (c, n)), decl.astype(int)
            for d in range(1, n):
                igual = (rng.random(c) >= revisa) & (d > d0)
                err[igual, d] = err[igual, d - 1]
            inc = np.where(abierto, pag + (1 - pag) * sesgo * err * nivel[i + a + anyos], 1.0) * (anyos >= d0[:, None])
            X[i, a] = np.diff(x @ (pag * 1.0), prepend=0)
            Z[i, a] = np.diff(x @ inc, prepend=0)
    return X, Z


def demostracion_incurrido(N, semilla=1):
    """Compara cada sigma con la volatilidad a un año que de verdad se observa en N carteras simuladas."""
    rng = np.random.default_rng(semilla)
    P = 100 * np.array([1, 1.03, 1.10, 1.05, 1.18, 1.25, 1.12, 1.30, 1.38, 1.33, 1.50, 1.60, 1.55])
    n, filas = len(P) - 1, []
    I, obs = n - 1, np.add.outer(np.arange(n), np.arange(n)) <= n - 1
    for s in range(N):
        X, Z = simular_incurrido(rng, P)
        Ay, Ap = a_ay(Z), a_ay(X)
        C, f = chain_ladder(recortar(Ay))
        diag = np.array([C[j, I - j] for j in range(n)])
        ibnr = (diag * np.append(1.0, np.cumprod(f[::-1]))).sum() - diag.sum()
        prov = ibnr + (Ay * obs).sum() - (Ap * obs).sum()
        Yi, Yp = recortar(a_uwy(Z)), recortar(a_uwy(X))
        r0 = usp_uwy_incurrido(Yi, Yp, P[1:], tau_E=0, metodos=("aditivo",))["reserva"]
        r1 = usp_uwy_incurrido(Yi, Yp, P[1:], metodos=("aditivo",))["reserva"]
        e = "espejo Merz-Wüthrich"
        filas.append([cl_cdr_ay(Ay), prov, merz_wuthrich(recortar(Ay)) * ibnr / prov, r0[e]["sigma"], r1[e]["sigma"],
                      r1["aditivo"]["sigma"]])
        if (s + 1) % 50 == 0:
            print(f"  {s + 1}/{N}", flush=True)
    F = np.array(filas)
    real = F[:, 0].std() / F[:, 1].mean()
    print(f"\n  Volatilidad a un año observada en {N} carteras (BE chain ladder sobre AY): {real:.4f}")
    for nom, k in (("Merz-Wüthrich sobre incurrido AY", 2), ("Espejo desde UWY, sin tauE", 3),
                   ("Espejo desde UWY, con tauE", 4), ("BE aditivo desde UWY, con tauE", 5)):
        print(f"  {nom:36s} mediana {np.median(F[:, k]):.4f}   ({np.median(F[:, k]) / real - 1:+.0%})")
    return F


if __name__ == "__main__":
    np.seterr(all="ignore")
    orden = sys.argv[1] if len(sys.argv) > 1 else ""
    if orden == "--simular" and len(sys.argv) > 2:
        demostracion(int(sys.argv[2]))
    elif orden == "--simular-incurrido" and len(sys.argv) > 2:
        demostracion_incurrido(int(sys.argv[2]))
    elif orden == "--incurrido":
        if len(sys.argv) > 2:
            Yi, Yp, P, q = leer_excel_incurrido(sys.argv[2])
        else:
            print("Caso de prueba de incurridos (adenda)")
            Yi, Yp, P, q = incrementar(CASO_I_INC), incrementar(CASO_I_PAG), CASO_I_P, 0.5
        informe_incurrido(Yi, Yp, P, q)
    else:
        if orden:
            Y, P, q = leer_excel(orden)
            q = 0.5 if q is None else q
        else:
            print("Caso de prueba (Anexo C de la nota)")
            Y, P, q = CASO_Y, CASO_P, 0.5
        informe(Y, P, q)
