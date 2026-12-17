set -eu
E=$(cd "$(dirname "$0")" && pwd)
cmake -G "Unix Makefiles" -S v1.5/source -B "$E/build" -DCMAKE_BUILD_TYPE=Release -Duav_nav_DIR="$1" -DSGBM_V14_SHARE_WORKSPACE=ON -DSGBM_V14_REUSE_BT_SCRATCH=OFF -DSGBM_V15_REUSE_HORIZONTAL_S=ON -DSGBM_V15_REUSE_GPU_FEATURES=ON -DSGBM_V15_SHARE_CONTEXT=ON
cmake --build "$E/build" -j6 --target custom_benchmark
