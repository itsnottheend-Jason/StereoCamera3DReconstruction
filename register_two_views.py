import open3d as o3d
import numpy as np
import copy

def simulate_two_camera_views():
    """
    Simulates taking two partial stereo scans of a package from different angles.
    Only surfaces facing each virtual camera are captured (hidden back-faces).
    """
    # Create a full box (0.4m x 0.3m x 0.25m)
    mesh = o3d.geometry.TriangleMesh.create_box(width=0.4, height=0.3, depth=0.25)
    mesh.translate([-0.2, -0.15, 0.0])
    full_pcd = mesh.sample_points_uniformly(number_of_points=30000)
    full_pcd.estimate_normals()

    # View 1: Camera at (-1, -1, 0.8) looking at the box (sees Front + Left)
    cam1 = np.array([-1.0, -1.0, 0.8])
    _, pt_map1 = full_pcd.hidden_point_removal(cam1, radius=100)
    view1 = full_pcd.select_by_index(pt_map1)
    view1.paint_uniform_color([1.0, 0.7, 0.0])  # Orange

    # View 2: Camera moved to (1, -1, 0.8) (sees Front + Right)
    cam2 = np.array([1.0, -1.0, 0.8])
    _, pt_map2 = full_pcd.hidden_point_removal(cam2, radius=100)
    view2 = full_pcd.select_by_index(pt_map2)
    view2.paint_uniform_color([0.0, 0.65, 1.0])  # Blue

    # Scramble View 2's position/rotation to simulate moving the camera without knowing RT
    unknown_RT = np.eye(4)
    unknown_RT[:3, :3] = view2.get_rotation_matrix_from_xyz((0.2, -0.3, 0.8))
    unknown_RT[:3, 3] = [0.6, 0.4, -0.2]
    view2.transform(unknown_RT)

    return view1, view2

def preprocess_point_cloud(pcd, voxel_size):
    """Downsamples, estimates normals, and extracts FPFH geometric features."""
    pcd_down = pcd.voxel_down_sample(voxel_size)
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100))
    return pcd_down, fpfh

def main():
    voxel_size = 0.01  # 1cm voxels
    source, target = simulate_two_camera_views()

    # Show them misaligned first (close the window to run registration)
    print("Showing unaligned views (Close window to compute RT)...")
    o3d.visualization.draw_geometries([source, target], window_name="1. Before Alignment")

    # 1. Extract features
    source_down, source_fpfh = preprocess_point_cloud(source, voxel_size)
    target_down, target_fpfh = preprocess_point_cloud(target, voxel_size)

    # 2. Global Registration (Finds rough RT without knowing camera movement)
    distance_threshold = voxel_size * 1.5
    ransac_result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source_down, target_down, source_fpfh, target_fpfh, True,
        distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        3, [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)
        ], o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999)
    )

    # 3. Local Refinement (ICP snaps the surfaces tightly together)
    source.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30))
    target.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30))
    
    icp_result = o3d.pipelines.registration.registration_icp(
        source, target, voxel_size * 0.5, ransac_result.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane()
    )

    print("\nRecovered Camera RT Matrix:")
    print(np.round(icp_result.transformation, 3))

    # Apply the recovered RT to stitch the views together
    source_aligned = copy.deepcopy(source)
    source_aligned.transform(icp_result.transformation)
    
    o3d.visualization.draw_geometries([source_aligned, target], window_name="2. Stitched 3D Model")

if __name__ == "__main__":
    main()

