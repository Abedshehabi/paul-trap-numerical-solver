"""Axisymmetric Laplace solver: DC field at the Paul trap centre (lengths in mm)."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

RING_R_IN, RING_R_OUT, RING_H = 20.5 / 2, 24.93 / 2, 3.2
Z0, CAP_R, CAP_T = 17.0, 14.86 / 2, 1.0
V_BAL, G = 285.0, 9.81

h, r_box, z_box = 0.1, 60.0, 60.0
nr, nz = int(r_box / h) + 1, int(2 * z_box / h) + 1
r = np.arange(nr) * h
z = -z_box + np.arange(nz) * h
R, Z = np.meshgrid(r, z, indexing="ij")
eps = 1e-9

# Bottom cap -1 V; top cap, ring and outer boundary 0 V
fixed = np.zeros((nr, nz), bool)
fixed[-1, :] = fixed[:, 0] = fixed[:, -1] = True
ring = (R >= RING_R_IN - eps) & (R <= RING_R_OUT + eps) & (np.abs(Z) <= RING_H / 2 + eps)
top = (R <= CAP_R + eps) & (Z >= Z0 - eps) & (Z <= Z0 + CAP_T + eps)
bot = (R <= CAP_R + eps) & (Z <= -Z0 + eps) & (Z >= -Z0 - CAP_T - eps)
fixed |= ring | top | bot
value = np.where(bot, -1.0, 0.0)

idx = np.arange(nr * nz).reshape(nr, nz)
fi = idx[fixed]
rows, cols, data = [fi], [fi], [np.ones(fi.size)]
b = np.zeros(nr * nz)
b[fi] = value[fixed]

I, J = np.nonzero(~fixed)
k = idx[I, J]
wz = np.full(k.size, 1 / h**2)
# On the axis (r = 0) the radial term becomes 2 d^2/dr^2
axis = I == 0
ri = np.where(axis, 1.0, r[I])
w_out = np.where(axis, 4 / h**2, (r[I] + h / 2) / (ri * h**2))
w_in = np.where(axis, 0.0, (r[I] - h / 2) / (ri * h**2))
for ii, jj, w in [(I, J + 1, wz), (I, J - 1, wz),
                  (I + 1, J, w_out), (np.where(axis, 1, I - 1), J, w_in),
                  (I, J, -(2 * wz + w_out + w_in))]:
    rows.append(k); cols.append(idx[ii, jj]); data.append(w)

A = sp.csc_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                  shape=(nr * nz, nr * nz))
phi = spla.spsolve(A, b).reshape(nr, nz)

jc = int(z_box / h)
E_per_volt = abs(phi[0, jc + 1] - phi[0, jc - 1]) / (2 * h) * 1e3   # V/m per volt
E_dc = E_per_volt * V_BAL

print(f"E_z per volt : {E_per_volt:.2f} V/m")
print(f"E_DC         : {E_dc:.0f} V/m")
print(f"|Q/m|        : {G / E_dc:.3e} C/kg")
