"""Finite checks of the colouring in Section 2, written from the definitions in the paper.

q = 2: every triangle on the 64 vertices, multiset classes intersected directly.
q = 4: all 4096 vertices, by the three cases (one, two or three groups).
Also the arithmetic of the constants."""
import itertools
import numpy as np

IRR = {2: 0b111, 3: 0b1011, 4: 0b10011, 5: 0b100101}


def mul(a, b, k):
    r = 0
    for i in range(k):
        if b >> i & 1:
            r ^= a << i
    for i in range(2 * k - 2, k - 1, -1):
        if r >> i & 1:
            r ^= IRR[k] << (i - k)
    return r


def setup(d):
    q = 2 ** d
    m, s, kF, kE = q * q, q ** 4, d + 3, 2 * d
    H = np.array([[(i // q) ^ mul(t, i % q, kF) for t in range(8 * q)] for i in range(m)])
    P = np.array([[(x // m) ^ mul(j, x % m, kE) for j in range(m)] for x in range(s)])
    low = [[0 if b == f else (b ^ f) & -(b ^ f) for f in range(q)] for b in range(q)]
    lam = lambda b, f, v: int(bool(v & low[b][f]))
    tF = np.array([[mul(t, f, kF) for f in range(q)] for t in range(8 * q)])
    # internal colour (x, r, e, h) as arrays over groups and pairs x < y
    X, Y = np.triu_indices(s, 1)
    dig = np.array([[x // q ** (3 - r) % q for r in range(4)] for x in range(s)])
    R = np.argmax(dig[X] != dig[Y], axis=1)
    T0 = 2 * (q * R + dig[X, R])
    E = np.zeros((m, len(X)), dtype=np.int64)
    for i in range(m):
        for j in range(i + 1, m):
            b, f = i % q, j % q
            if b == f:
                continue
            hit = np.nonzero(P[X, j] == P[Y, j])[0]
            for n in hit:
                ok = [e for e in (0, 1) if lam(b, f, int(H[i, T0[n] + e]) ^ int(tF[T0[n] + e, f])) != lam(b, f, j // q)]
                assert len(ok) == 1
                E[i, n] = ok[0]
    T = T0[None, :] + E
    val = np.take_along_axis(H, T, axis=1)
    IC = ((X[None, :] * 4 + R[None, :]) * 2 + E) * 8 * q + val
    return q, m, s, H, P, lam, X, Y, T, IC


def full(d):
    q, m, s, H, P, lam, X, Y, T, IC = setup(d)
    idx = {(int(x), int(y)): n for n, (x, y) in enumerate(zip(X, Y))}

    def col(u, v):
        if u > v:
            u, v = v, u
        (i, x), (j, y) = u, v
        if i == j:
            return (0, int(IC[i, idx[x, y]]))
        return (1, i + j, i % q, lam(i % q, j % q, j // q), int(P[x, j]))
    V = [(i, x) for i in range(m) for x in range(s)]
    C = {e: col(*e) for e in itertools.combinations(V, 2)}
    cls, cnt = {}, 0
    for u, v, w in itertools.combinations(V, 3):
        k = tuple(sorted((C[u, v], C[u, w], C[v, w])))
        cls[k] = cls.get(k, {u, v, w}) & {u, v, w}
        cnt += 1
    print('q', q, 'vertices', len(V), 'colours used', len(set(C.values())), 'bound', 68 * q ** 5, 'triangles', cnt, 'multisets', len(cls),
          'without a common vertex', sum(not z for z in cls.values()))


def determined(keys, groups):
    """True if equal keys always carry equal groups."""
    o = np.argsort(keys, kind='stable')
    k, g = keys[o], groups[o]
    return not np.any((k[1:] == k[:-1]) & (g[1:] != g[:-1]))


def cases(d, forget_choice=False):
    q, m, s, H, P, lam, X, Y, T, IC = setup(d)
    if forget_choice:          # control: always use the first evaluation point
        T0 = T & ~1
        IC = ((IC // (16 * q)) * 2) * 8 * q + np.take_along_axis(H, T0, axis=1)
        T = T0
    # one group: xy and yz (x<y<z) use different points, and two points determine the group
    pos = np.full((s, s), -1)
    pos[X, Y] = np.arange(len(X))
    one = True
    for y in range(1, s - 1):
        a, b = pos[:y, y], pos[y, y + 1:]
        for i in range(m):
            one &= not np.intersect1d(T[i, a], T[i, b]).size
    inter = all((H[i] == H[j]).sum() <= 1 for i in range(m) for j in range(i))
    # two groups
    kq, gq, kd, gd = [], [], [], []
    for i in range(m):
        for j in range(i + 1, m):
            b, f, eta = i % q, j % q, lam(i % q, j % q, j // q)
            tag = (b * q + f) * 2 + eta
            same = P[X, j] == P[Y, j]
            kq += [IC[i, same] * 2 * q * q + tag, IC[j] * 2 * q * q + tag]     # equal external colours: lower, upper repeated
            gq += [np.full(same.sum(), i), np.full(len(X), j)]
            kd.append(IC[i, ~same] * q + b)                                    # different external colours
            gd.append(np.full((~same).sum(), i))
    two_eq = determined(np.concatenate(kq), np.concatenate(gq))
    two_df = determined(np.concatenate(kd), np.concatenate(gd))
    # three groups: two evaluations determine the label
    three = all(len(set(zip(P[:, j].tolist(), P[:, k].tolist()))) == s for j in range(m) for k in range(j))
    print('q', q, 'control' if forget_choice else 'colouring', 'one group', bool(one and inter), 'two groups', bool(two_eq), bool(two_df), 'three groups', three,
          'patterns checked', sum(map(len, kq)) + sum(map(len, kd)), flush=True)


full(1)
cases(1)
cases(2)
cases(2, True)
print('68*32 =', 68 * 32, ' 2176^6 = %.4e' % 2176 ** 6, ' 68*2^35 = %.4e' % (68 * 2 ** 35), ' 2^42 = %.4e' % 2 ** 42)
print('smallest n with 2176 n^(5/6) < n:', 2176 ** 6 + 1)
for Q in (16, 32, 64, 128, 256):
    print('q', Q, 'colours/vertices bound', 68 / Q)
print('39/79 =', 39 / 79, ' (79*78)/(12*6400) =', 79 * 78 / (12 * 6400), '>= 1/16', ' 432^(1/3) =', 432 ** (1 / 3), ' 80^4/432 =', 80 ** 4 / 432)
