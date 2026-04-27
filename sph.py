# Create a single self-contained SH particle generator script with plotting
import os, sys
sys.path.append(os.path.abspath('..'))
import numpy as np
import matplotlib.pyplot as plt
import mpl_toolkits.mplot3d as mplot3d
import matplotlib as mpl
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib import cm, colors
from stl import mesh
from funcs import *
from SHPSG import *
import trimesh as tri
from scipy.ndimage import distance_transform_edt
try:
    from SHPSG.funcs import sph2cart
except ImportError:
    from funcs import sph2cart

np.random.seed(42)
from scipy.special import sph_harm_y
from scipy.spatial import ConvexHull

import vtk.util.numpy_support as vtk_np
from paraview.simple import *


# ------------------------------------------------
# Plot curvature
# ------------------------------------------------
def plot_mean_curvature(current_stl, ax=None, norm=None):
    reds = [(103/255, 0, 31/255), (178/255, 24/255, 43/255), (214/255, 96/255, 77/255), 
        (244/255, 165/255, 130/255), (253/255, 219/255, 199/255)]

    blues = [(5/255, 48/255, 97/255), (33/255, 102/255, 172/255), (67/255, 147/255, 195/255),
            (146/255, 197/255, 222/255), (209/255, 229/255, 240/255)]

    greens = [(0, 104/255, 55/255), (26/255, 152/255, 80/255), (102/255, 189/255, 99/255),
                (26/255, 152/255, 80/255), (217/255, 239/255, 139/255)]
    stl_reader = STLReader(FileNames=[current_stl])
    curv_filter = Curvature(Input=stl_reader)
    curv_filter.CurvatureType = "Mean"

    stl_reader.UpdatePipeline()
    curv_filter.UpdatePipeline()

    mesh = servermanager.Fetch(stl_reader)
    data_vtk = servermanager.Fetch(curv_filter)
    pv_curv_points = vtk_np.vtk_to_numpy(data_vtk.GetPointData().GetArray("Mean_Curvature"))

    points = vtk_np.vtk_to_numpy(mesh.GetPoints().GetData())
    polys = vtk_np.vtk_to_numpy(mesh.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
    triangles = points[polys]
    face_curv = pv_curv_points[polys].mean(axis=1)

    if ax is None:
        fig = plt.figure(figsize=(8, 6), dpi=100)
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure
        ax.cla()

    if norm is None:
        norm = colors.Normalize(vmin=-5, vmax=5)

    cmap = mpl.colormaps.get_cmap("coolwarm")
    facecolors = cmap(norm(face_curv))

    mesh_collection = Poly3DCollection(
        triangles,
        facecolors=facecolors,
        edgecolor="none",
        linewidths=0.0,
        alpha=1.0,
    )
    ax.add_collection3d(mesh_collection)

    ax.view_init(elev=0, azim=-90)
    ax.set_proj_type('persp', focal_length=0.5)
    ax.axis('Equal')
    # ax.set_axis_off()
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, shrink=0.3, pad=-0.15, orientation='horizontal', location='top')
    cax = fig.axes[-1]  # colorbar axis (last axis added to figure)
    cax.set_xlim(norm.vmin, norm.vmax)
    cax.set_xticks([norm.vmin, norm.vmax])
    cax.set_xticklabels([f"{norm.vmin:g}", f"{norm.vmax:g}"], fontsize=18)
    cax.tick_params(axis="x", direction="in", length=6, width=1.2, pad=-25)

    return fig, ax

# ------------------------------------------------------------
# Frobenius norm descriptor
# d_l = ||C_l||_F
# ------------------------------------------------------------
def descriptor(C):
    """Compute spherical descriptor d_l = ||C_l||_F"""
    return np.linalg.norm(C, 'fro')


# ------------------------------------------------------------
# Construct first-degree ellipsoid (FDE)
# Corresponds to C1
# ------------------------------------------------------------
def construct_C1(EI, FI):

    C1 = np.zeros((3,3),dtype=complex)

    factor = -np.sqrt(np.pi/6)
    #                           m=-1          m=0           m=1
    C1[0,:] = factor * np.array([-1,            0,          1])
    C1[1,:] = factor * np.array([EI*1j,         0,          EI*1j])
    C1[2,:] = factor * np.array([0,     np.sqrt(2)*EI*FI,   0])

    return C1


# ------------------------------------------------------------
# Compute spherical descriptors d_l
# Where, d1 = descriptor(C1)
# D2_8 = (descriptor(C2) + ... + descriptor(C8)) / d1 = (d2 + ... + d8) / d1 = d2_8 / d1
# D9_15 = (descriptor(C9) + ... + descriptor(C15)) / d1 = (d9 + ... + d15) / d1 = d9_15 / d1
# ------------------------------------------------------------
def compute_descriptors(d1, D2_8, D9_15, alpha=1.387, beta=1.426):

    alpha = alpha
    beta = beta

    denom2 = sum((2/l)**alpha for l in range(2,9))
    denom9 = sum((9/l)**beta for l in range(9,16))

    d2 = D2_8/denom2 * d1
    d9 = D9_15/denom9 * d1

    d = {}
    for l in range(2,9):
        d[l] = d2*(2/l)**alpha

    for l in range(9,16):
        d[l] = d9*(9/l)**beta

    return d


def construct_Cl(l, dl):

    dx = dl/np.sqrt(3)
    dy = dl/np.sqrt(3)
    dz = dl/np.sqrt(3)

    alpha = np.random.uniform(0,1,2*l+1)
    beta  = np.random.uniform(0,1,2*l+1)
    eps   = np.random.uniform(0,1,2*l+1)

    denom_x = alpha[0]**2 + 2*np.sum(alpha[1:]**2)
    denom_y = beta[0]**2  + 2*np.sum(beta[1:]**2)
    denom_z = eps[0]**2   + 2*np.sum(eps[1:]**2)

    kx = np.sqrt(dx**2 / denom_x)
    ky = np.sqrt(dy**2 / denom_y)
    kz = np.sqrt(dz**2 / denom_z)

    C = np.zeros((3,2*l+1),dtype=complex)

    # m = 0
    C[0,l] = kx * alpha[0]
    C[1,l] = ky * beta[0]
    C[2,l] = kz * eps[0]

    for m in range(1,l+1): #TODO
        sign = (-1)**m
        re_x, im_x = alpha[2*m-1], alpha[2*m]
        re_y, im_y = beta[2*m-1], beta[2*m]
        re_z, im_z = eps[2*m-1], eps[2*m]

        C[0, l+m] = kx * (re_x + 1j*im_x)
        C[0, l-m] = sign * kx * (re_x - 1j*im_x)

        C[1, l+m] = ky * (re_y + 1j*im_y)
        C[1, l-m] = sign * ky * (re_y - 1j*im_y)

        C[2, l+m] = kz * (re_z + 1j*im_z)
        C[2, l-m] = sign * kz * (re_z - 1j*im_z)

    return C

# ------------------------------------------------------------
# Generate SH coefficient matrices
# ------------------------------------------------------------
def generate_SH_coefficients(EI, FI, D2_8, D9_15, null_SH_degree_idx=None):

    C = {}
    # C[0] = np.zeros((3,1), dtype=complex) # C0 assumed zero
    C[1] = construct_C1(EI,FI)

    d1 = descriptor(C[1])

    print(f"Constructed C1 with descriptor d1={d1:.4f}")
    # d1 = d1/np.sqrt(3) # normalise by sqrt(3) to make it comparable to d_l for l>1

    d = compute_descriptors(d1,D2_8,D9_15)

    for l in range(2,16):
        if null_SH_degree_idx is not None and l in null_SH_degree_idx:
            C[l] = np.zeros((3, 2*l+1), dtype=complex)
            d[l] = 0
            continue
        C[l] = construct_Cl(l,d[l])
    for l in range(1,16):
        print(f"l={l}, d={d1 if l == 1 else d[l]:.4f}, ||C_l||_F={descriptor(C[l]):.4f}, len(C_l)={C[l].shape}")
    assert np.isclose(d1, descriptor(C[1]), atol=1e-4), f"d1={d1} does not match descriptor of C1={descriptor(C[1])}"
    return C, d, d1

def flatten_coefficients(C, lmax=8):
    """
    Convert dict of SH matrices C_l (3 x (2l+1))
    into flattened coefficient array ((lmax+1)^2 x 3)
    """

    ncoeff = (lmax + 1)**2
    coeff = np.zeros((ncoeff,3),dtype=complex)

    index = 0

    for l in range(0, lmax+1):

        if l == 0:
            # C0 assumed zero
            coeff[index,:] = 0
            index += 1
            continue

        Cl = C[l]

        for m in range(-l, l+1):
            coeff[index,:] = Cl[:,m+l]
            index += 1

    return coeff

def car2sph(xyz):
    ptsnew = np.zeros((xyz.shape[0], 6))

    x, y, z = xyz[:,0], xyz[:,1], xyz[:,2]

    xy = x**2 + y**2

    ptsnew[:,3] = np.sqrt(xy + z**2)                       # r
    ptsnew[:,4] = np.arctan2(np.sqrt(xy), z)               # θ
    # ptsnew[:,4] = np.arccos(z / np.sqrt(xy + z**2))         # θ
    ptsnew[:,5] = np.arctan2(y, x)                         # φ
    # ptsnew[:,5] = np.sign(y) * np.arccos(x / np.sqrt(xy))    # φ

    return ptsnew


# # calculate sphercial coordinates based on xyz
# def car2sph(xyz):
#     ptsnew = np.hstack((xyz, np.zeros(xyz.shape)))
#     xy = xyz[:,0]**2 + xyz[:,1]**2
#     ptsnew[:,3] = np.sqrt(xy + xyz[:,2]**2)
#     ptsnew[:,4] = np.arctan2(np.sqrt(xy), xyz[:,2]) # for elevation angle defined from Z-axis down
#     # ptsnew[:,4] = np.arctan2(xyz[:,2], np.sqrt(xy)) # for elevation angle defined from XY-plane up
#     ptsnew[:,5] = np.arctan2(xyz[:,1], xyz[:,0])
#     return ptsnew

# ------------------------------------------------------------
# Reconstruct particle surface from SH coefficients
# ------------------------------------------------------------
def reconstruct_surface(coeffs, level):

    # theta = np.linspace(0, np.pi, n_theta)
    # phi = np.linspace(0, 2*np.pi, n_phi)

    # theta_grid, phi_grid = np.meshgrid(theta, phi)

    # x = np.zeros_like(theta_grid)
    # y = np.zeros_like(theta_grid)
    # z = np.zeros_like(theta_grid)

    # Create isosahedron surface
    vertices, faces = icosahedron()
    for i in range(level):
        vertices, faces = subdivsurf(faces, vertices)
        vertices, faces = cleanmesh(faces, vertices)

    # mesh = tri.creation.icosphere(subdivisions=level, radius=0.5)
    # vertices = mesh.vertices
    # faces = mesh.faces

    # Convert to spherical coordinates
    sph_cor = car2sph(vertices)

    x = np.zeros_like(sph_cor[:,4])
    y = np.zeros_like(sph_cor[:,4])
    z = np.zeros_like(sph_cor[:,4])

    for l, Cl in coeffs.items():
        print(f"Processing l={l} with descriptor d={descriptor(Cl):.4f}, length={Cl.shape}")

        for m in range(-l, l+1):

            Y = sph_harm_y(l, m, sph_cor[:,4], np.mod(sph_cor[:,5], 2 * np.pi))
            print(f"  m={m}, Y shape={Y.shape}, coeff shape={Cl.shape}")
            x += np.real(Cl[0, m+l] * Y)
            y += np.real(Cl[1, m+l] * Y)
            z += np.real(Cl[2, m+l] * Y)

    return x, y, z, vertices, faces, sph_cor


def sh2stl(coeff, sph_cor, vertices, faces, stlpath):
    "Evaluate SH coordinates with scipy.special.sph_harm_y and write an STL."

    theta = sph_cor[:,4]
    phi = np.mod(sph_cor[:,5], 2 * np.pi)

    x = np.zeros_like(theta, dtype=float)
    y = np.zeros_like(theta, dtype=float)
    z = np.zeros_like(theta, dtype=float)

    if isinstance(coeff, dict):
        coeff_iter = coeff.items()
    else:
        coeff_iter = []
        index = 1
        lmax = int(np.sqrt(len(coeff))) - 1
        for l in range(1, lmax + 1):
            width = 2 * l + 1
            coeff_iter.append((l, coeff[index:index + width].T))
            index += width

    for l, Cl in coeff_iter:
        for m in range(-l, l + 1):
            Y = sph_harm_y(l, m, theta, phi)
            x += np.real(Cl[0, m + l] * Y)
            y += np.real(Cl[1, m + l] * Y)
            z += np.real(Cl[2, m + l] * Y)

    updated_vertices = vertices.copy()
    updated_vertices[:, 0] = x
    updated_vertices[:, 1] = y
    updated_vertices[:, 2] = z

    stl_mesh = mesh.Mesh(np.zeros(faces.shape[0], dtype=mesh.Mesh.dtype))
    for i, face in enumerate(faces):
        for j in range(3):
            stl_mesh.vectors[i][j] = updated_vertices[face[j], :]

    stl_mesh.save(stlpath)


# ------------------------------------------------------------
# Plot particle
# ------------------------------------------------------------
def plot_particle(x, y, z, faces, ax=None):
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

    ax.plot_trisurf(x, y, z, triangles=faces, linewidth=0.2)

    ax.axis('equal')
    ax.set_axis_off()
    ax.grid(False)
    if ax is None:
        plt.show()


# ------------------------------------------------------------
# Example run
# ------------------------------------------------------------
def example():
    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)

    EI = 0.3
    FI = 0.7
    D2_8 = 0.2
    D9_15 = 0.0

    # null_SH_degree_idx = list(range(4, 7)) + list(range(7, 16)) + list(range(1, 3)) # set C3 to C15 to zero
    # null_SH_degree_idx = list(range(1,6)) + list(range(7, 16)) # set C2 to C15 to zero
    # null_SH_degree_idx = [3,6,8,9,12,15]
    # print(null_SH_degree_idx)
    null_SH_degree_idx = None

    coeffs, d, d1 = generate_SH_coefficients(EI,FI,D2_8,D9_15, null_SH_degree_idx=null_SH_degree_idx)
    print("length of the descriptors: ", len(d)+1)
    print("d1: ", d1)
    print("len of coeffs: ", len(coeffs))
    d2_8_vals = [v for l, v in d.items() if 2 <= l <= 8]
    d9_15_vals = [v for l, v in d.items() if 9 <= l <= 15]
    print("Avg D2_8: ", np.mean(d2_8_vals) if d2_8_vals else np.nan)
    print("Avg D9_15: ", np.mean(d9_15_vals) if d9_15_vals else np.nan)

    x,y,z, vertices, faces, sph_cor = reconstruct_surface(coeffs, level=4)
    print("Mean radius: ", np.mean(np.sqrt(x**2 + y**2 + z**2)))

    stlpath = os.path.join(out_dir, "example_particle.stl")

    # Save the reconstructed surface as STL
    coeffs = flatten_coefficients(coeffs, lmax=15)
    sh2stl(coeffs, sph_cor, vertices, faces, stlpath)
    norm = mpl.colors.Normalize(vmin=-5, vmax=5, clip=True)


    fig = plt.figure(figsize=(12, 5))
    ax = [
        fig.add_subplot(1, 2, 1, projection='3d'),
        fig.add_subplot(1, 2, 2)
    ]

    # plot_particle(x, y, z, faces, ax=ax[0])
    plot_mean_curvature(stlpath, ax=ax[0], norm=norm)

    l_vals = np.array(sorted(d.keys()))
    dl_over_d1 = np.array([d[l] / d1 for l in l_vals])
    ax[1].bar(l_vals, dl_over_d1)
    ax[1].set_xlabel('l')
    ax[1].set_ylabel(r'$d_l/d_1$')
    ax[1].set_title(r'Spherical descriptors: $d_l/d_1$')

    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
if __name__ == "__main__":

    example()
