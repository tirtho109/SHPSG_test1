import os, sys
sys.path.append(os.path.abspath('..'))
from networkx import triangles
from stl import mesh
from funcs import *
from SHPSG import *
# from SHPSG.sph import flatten_coefficients, generate_SH_coefficients, load_mesh, surface_area, volume, sphericity, convexity, mean_curvature, compute_RM
# from GenerateDEM.taichi_dem_generator import stl_generator
import numpy as np
import matplotlib.pyplot as plt
import mpl_toolkits.mplot3d as mplot3d
import matplotlib as mpl
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib import cm, colors
from matplotlib.colors import ListedColormap, BoundaryNorm
import shutil
import pandas as pd
import trimesh as tri
from paraview.simple import *
import vtk.util.numpy_support as vtk_np
np.random.seed(42)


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

def stl_generator(Ei, Fi, D2_8, D9_15, level, output_dir='./data', npar=1, clear=True):
    """
    Generate STL files for particles with given shape parameters.
    
    Args:
        Ei: Elongation index
        Fi: Flattening index
        D2_8: Roundness value
        D9_15: Roughness value
        level: Subdivision level for icosahedron
        output_dir: Output directory for STL files
        npar: Number of particles to generate
    """
    # Prepare output directory
    # if clear:
    #     shutil.rmtree(output_dir, ignore_errors=True)
    # os.makedirs(output_dir, exist_ok=True)

    # mesh = tri.creation.icosphere(subdivisions=level, radius=0.5)
    # vertices = mesh.vertices
    # faces = mesh.faces

    # Create isosahedron surface
    vertices, faces = icosahedron()
    for i in range(level):
        vertices, faces = subdivsurf(faces, vertices)
        vertices, faces = cleanmesh(faces, vertices)
    
    # Convert to spherical coordinates
    sph_cor = car2sph(vertices)
    
    for p in range(npar):
        coeff = SHPSG(Ei, Fi, D2_8, D9_15)
        # coeff, d, d1 = generate_SH_coefficients(Ei, Fi, D2_8, D9_15)
        # coeff = flatten_coefficients(coeff, lmax=15)
        # coeff = SHPSG(Ei, Fi, D2_8, D9_15)
        stlpath = os.path.join(output_dir, f'Ei_{Ei:.2f}_Fi_{Fi:.2f}_D2_8_{D2_8:.2f}_D9_15_{D9_15:.2f}_par{p}_level_{level}.stl')
        
        sh2stl(coeff, sph_cor, vertices, faces, stlpath)


if __name__ == "__main__":
    path_to_stls = './AR_D2_8_stls'
    shutil.rmtree(path_to_stls, ignore_errors=True)
    os.makedirs(path_to_stls, exist_ok=True)

    # Ei_list =[0.3, 0.5, 0.6, 0.7, 0.9]
    # Fi_list = [0.7, 0.7, 0.8, 0.9, 0.9]
    Ei_list =[1]
    Fi_list = [1]
    # Ei_list =[0.9, 0.9, 0.9, 0.9, 0.9]
    # Fi_list = [0.9, 0.9, 0.9, 0.9, 0.9]
    AR_FDE = (np.array(Ei_list) + np.array(Fi_list)) / 2

    # D2_8_list = [0.2, 0.4, 0.6, 0.8]
    # D9_15_list = [0.0, 0.0, 0.0, 0.0]
    # D2_8_list = [0.0, 0.0, 0.0]
    D2_8_list = [0.2]
    D9_15_list = [0.0]
    # D2_8_list = [0.02, 0.04, 0.06, 0.08]
    # D9_15_list = [0.0, 0.0, 0.0, 0.0]

    level = 4
    npar = 1 # number of particles

    row = "AR_FDE"
    col = "D2_8"

    fig = plt.figure(figsize=(12, 12), dpi=150)
    axes = np.empty((len(Ei_list), len(D2_8_list)), dtype=object)
    for i in range(len(Ei_list)):
        for j in range(len(D2_8_list)):
            axes[i, j] = fig.add_subplot(len(Ei_list), len(D2_8_list), i * len(D2_8_list) + j + 1, projection='3d')
    norm = mpl.colors.Normalize(vmin=-5, vmax=5, clip=True)

    k = 0
    for i, (Ei, Fi) in enumerate(zip(Ei_list, Fi_list)):
        for j, (D2_8, D9_15) in enumerate(zip(D2_8_list, D9_15_list)):

            stl_generator(Ei, Fi, D2_8, D9_15, level, path_to_stls, npar, clear=False)

            particle_name = f'Ei_{Ei:.2f}_Fi_{Fi:.2f}_D2_8_{D2_8:.2f}_D9_15_{D9_15:.2f}_par0_level_{level}.stl'
            stl_path = os.path.join(path_to_stls, particle_name)

            # H, Hs, RM = compute_RM(stl_path, avg_edge_length_factor=1)
            # #properties
            # vertices, faces = load_mesh(stl_path)
            # area = surface_area(vertices, faces)
            # vol = volume(vertices, faces)
            # sph = sphericity(vol, area)
            # conv = convexity(vertices, faces)
            # mean_curv = mean_curvature(stl_path)
            # RM = compute_RM(stl_path)
            # print(len(vertices), len(faces), len(mean_curv))
            # print(
            #         f"Area: {area:.4f}, Volume: {vol:.4f}, "
            #         f"Sphericity: {sph:.4f}, Convexity: {conv:.4f}, "
            #         f"avg mean curvature: {mean_curv.mean():.4f}, RM: {RM:.4f}"
            #         )
            ax = axes[i, j]
            # --- ParaView Integration ---
            plot_mean_curvature(stl_path, ax=ax)
            
            k += 1     

    plt.tight_layout()
    plt.show()






    