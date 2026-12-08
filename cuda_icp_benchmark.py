import time
import numpy as np
import open3d as o3d

def run_icp_benchmark(device_name, points_np, init_transform):
    device = o3d.core.Device(device_name)
    
    # Move point cloud data directly into GPU VRAM (or keep on CPU)
    t0 = time.perf_counter()
    source = o3d.t.geometry.PointCloud(o3d.core.Tensor(points_np, o3d.core.float32, device))
    target = source.clone()
    
    # Apply an initial misalignment to source
    source.transform(o3d.core.Tensor(init_transform, o3d.core.float64, device))
    
    # Compute normals on the target device (heavily parallelized on RTX 5070)
    target.estimate_normals(max_nn=30, radius=0.05)
    t_prep = time.perf_counter() - t0

    # Run Point-to-Plane ICP registration on the device
    t1 = time.perf_counter()
    reg_result = o3d.t.pipelines.registration.icp(
        source, target,
        max_correspondence_distance=0.05,
        init_source_to_target=o3d.core.Tensor(np.eye(4), o3d.core.float64, device),
        estimation_method=o3d.t.pipelines.registration.TransformationEstimationPointToPlane(),
        criteria=o3d.t.pipelines.registration.ICPConvergenceCriteria(max_iteration=50)
    )
    
    # Synchronize CUDA stream so timing is accurate
    if "CUDA" in device_name:
        o3d.core.cuda.synchronize()
    t_icp = time.perf_counter() - t1

    print(f"[{device_name}] Prep & Normals: {t_prep*1000:.1f} ms | 50-Iter ICP: {t_icp*1000:.1f} ms | Fitness: {reg_result.fitness:.4f}")

def main():
    print(f"Open3D Version: {o3d.__version__}")
    print(f"CUDA Available: {o3d.core.cuda.is_available()}")

    # Generate a dense 500,000-point synthetic scan (simulating high-res stereo or room scan)
    num_points = 500_000
    theta = np.random.uniform(0, 2 * np.pi, num_points)
    z = np.random.uniform(-1.0, 1.0, num_points)
    r = 1.0 + 0.1 * np.sin(5 * theta) * np.cos(3 * z)
    points = np.column_stack((r * np.cos(theta), r * np.sin(theta), z)).astype(np.float32)

    # Known misalignment (15 deg rotation + 3cm shift)
    init_T = np.eye(4)
    angle = np.deg2rad(15)
    init_T[:3, :3] = [[np.cos(angle), -np.sin(angle), 0],
                      [np.sin(angle),  np.cos(angle), 0],
                      [0,              0,             1]]
    init_T[:3, 3] = [0.03, -0.02, 0.01]

    # 1. Benchmark CPU
    run_icp_benchmark("CPU:0", points, init_T)

    # 2. Benchmark RTX 5070
    if o3d.core.cuda.is_available():
        run_icp_benchmark("CUDA:0", points, init_T)
    else:
        print("CUDA not detected—make sure 'open3d-cuda' is installed and NVIDIA drivers are up to date.")

if __name__ == "__main__":
    main()

