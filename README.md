How to run:

'''for power shell
py -3.14 -m venv .venv
.\.venv\Scripts\activate

'''bash
bash
# 1. Create a virtual environment using Python 3.14
py -3.14 -m venv .venv

# 2. Activate it in Git Bash
source .venv/Scripts/activate

# 3. Verify it says Python 3.14.x
python --version

# 4. Install Open3D
pip install open3d
# for cuda run this instead:
pip uninstall open3d open3d-cuda -y
pip install --no-cache-dir -f https://www.open3d.org/docs/latest/dev_wheels.html open3d-cuda
it takes some time downloading.
python -c "import open3d as o3d; print('CUDA:', o3d.core.cuda.is_available(), '| Devices:', o3d.core.cuda.device_count())"
CUDA: True | Devices: 1


## Try open3d
bash
open3d example visualization/draw