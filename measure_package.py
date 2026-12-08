import open3d as o3d
import numpy as np

def generate_noisy_package_scene():
    """
    Simulates a messy .ply file captured from a stereo camera:
    A floor plane + a tilted box + random stereo matching noise.
    (Replace this function with o3d.io.read_point_cloud("your_file.ply") later)
    """
    # 1. Create a floor (2m x 2m)
    floor = o3d.geometry.TriangleMesh.create_box(width=2.0, height=2.0, depth=0.01)
    floor.translate([-1.0, -1.0, -0.01])
    pcd_floor = floor.sample_points_uniformly(number_of_points=15000)

    # 2. Create a package (0.4m x 0.3m x 0.25m) sitting on the floor, rotated 30 deg
    box = o3d.geometry.TriangleMesh.create_box(width=0.40, height=0.30, depth=0.25)
    R = box.get_rotation_matrix_from_xyz((0, 0, np.pi / 6))
    box.rotate(R, center=(0, 0, 0))
    box.translate([0.1, 0.1, 0.0])
    pcd_box = box.sample_points_uniformly(number_of_points=10000)

    # Combine them
    pcd = pcd_floor + pcd_box

    # 3. Add realistic stereo sensor noise (jitter + random outlier "flying pixels")
    points = np.asarray(pcd.points)
    points += np.random.normal(0, 0.003, points.shape)  # 3mm surface noise
    outliers = np.random.uniform(-1.0, 1.0, (500, 3))    # 500 flying pixels
    pcd.points = o3d.utility.Vector3dVector(np.vstack((points, outliers)))
    
    return pcd

def main():
    # --- STEP 1: Load Point Cloud ---
    # When you are ready to test your own scan, comment out the line below
    # and uncomment: pcd = o3d.io.read_point_cloud("path/to/your_scan.ply")
    pcd = generate_noisy_package_scene()
    print(f"Raw points: {len(pcd.points)}")

    # --- STEP 2: Downsample (Voxel Grid Filter) ---
    # Makes processing fast and uniform (5mm voxel size)
    pcd_down = pcd.voxel_down_sample(voxel_size=0.005)

    # --- STEP 3: Remove Stereo Outliers ("Flying Pixels") ---
    pcd_clean, _ = pcd_down.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    print(f"Cleaned points: {len(pcd_clean.points)}")

    # --- STEP 4: Segment the Floor/Table using RANSAC ---
    plane_model, inliers = pcd_clean.segment_plane(
        distance_threshold=0.01,  # 1cm tolerance for flat floor
        ransac_n=3,
        num_iterations=1000
    )
    floor_cloud = pcd_clean.select_by_index(inliers)
    floor_cloud.paint_uniform_color([0.5, 0.5, 0.5])  # Grey floor

    # Everything NOT on the floor is our object(s)
    object_cloud = pcd_clean.select_by_index(inliers, invert=True)

    # --- STEP 5: Cluster Objects (DBSCAN) ---
    # Separates the package from any stray background walls/clutter
    labels = np.array(object_cloud.cluster_dbscan(eps=0.03, min_points=50))
    if len(labels) == 0 or labels.max() < 0:
        print("No distinct object found!")
        return

    # Grab the largest cluster (assumed to be our target package)
    largest_cluster_idx = np.bincount(labels[labels >= 0]).argmax()
    package_pcd = object_cloud.select_by_index(np.where(labels == largest_cluster_idx)[0])
    package_pcd.paint_uniform_color([0.1, 0.7, 0.2])  # Green package

    # --- STEP 6: Compute Oriented Bounding Box (Dimensions) ---
    obb = package_pcd.get_oriented_bounding_box()
    obb.color = (1, 0, 0)  # Red bounding box

    # Sort dimensions from largest to smallest (Length, Width, Height)
    dims = sorted(obb.extent, reverse=True)
    print("\n--- MEASURED PACKAGE DIMENSIONS ---")
    print(f"Length: {dims[0]*100:.2f} cm (Expected: 40.00 cm)")
    print(f"Width:  {dims[1]*100:.2f} cm (Expected: 30.00 cm)")
    print(f"Height: {dims[2]*100:.2f} cm (Expected: 25.00 cm)")

    # --- STEP 7: Visualize ---
    o3d.visualization.draw_geometries([floor_cloud, package_pcd, obb])

if __name__ == "__main__":
    main()
