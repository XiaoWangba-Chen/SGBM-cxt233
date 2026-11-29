cmake_minimum_required(VERSION 3.16)
project(v24_ai2_acceptance_tools LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

find_package(Threads REQUIRED)
find_package(uav_nav CONFIG REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs calib3d)
find_package(OpenCL REQUIRED)

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

# Match canonical V2.3/V2.4 production build configuration exactly.
set(SGBM_V14_SHARE_WORKSPACE ON CACHE BOOL "Share serial left/right OpenCL SGM workspace" FORCE)
set(SGBM_V14_REUSE_BT_SCRATCH OFF CACHE BOOL "Reuse completed BT scratch as SGM rolling state" FORCE)
set(SGBM_V15_REUSE_HORIZONTAL_S ON CACHE BOOL "Reuse Horizontal storage for SGM rolling state" FORCE)
set(SGBM_V15_REUSE_GPU_FEATURES ON CACHE BOOL "Reuse resident GPU features across serial stereo calls" FORCE)
set(SGBM_V15_SHARE_CONTEXT ON CACHE BOOL "Share OpenCL context/program across independent matchers" FORCE)

add_subdirectory("${REPO_ROOT}/v1.5/source" "${CMAKE_BINARY_DIR}/v15_sub" EXCLUDE_FROM_ALL)

set(ADAPTER_SOURCES
    "${REPO_ROOT}/v1.5/source/stereo_depth_adapter.cpp"
    "${REPO_ROOT}/vendor/vio/src/data_contracts.cpp"
)

set(ADAPTER_INCLUDES
    "${REPO_ROOT}/v1.5/source"
    "${REPO_ROOT}/v1.5/source/include"
    "${REPO_ROOT}/vendor/vio/include"
    "${REPO_ROOT}/vendor/eigen3"
    "${REPO_ROOT}"
)

add_executable(ai2_fixed_rate_benchmark
    fixed_rate_benchmark.cpp
    ${ADAPTER_SOURCES}
)
target_compile_options(ai2_fixed_rate_benchmark PRIVATE -g)
target_include_directories(ai2_fixed_rate_benchmark PRIVATE ${ADAPTER_INCLUDES})
target_link_libraries(ai2_fixed_rate_benchmark PRIVATE custom_sgbm uav_nav::framework Threads::Threads)

add_executable(ai2_producer_contract_test
    producer_contract_test.cpp
    ${ADAPTER_SOURCES}
)
target_compile_options(ai2_producer_contract_test PRIVATE -g)
target_include_directories(ai2_producer_contract_test PRIVATE ${ADAPTER_INCLUDES})
target_link_libraries(ai2_producer_contract_test PRIVATE custom_sgbm uav_nav::framework Threads::Threads)

enable_testing()
add_test(NAME ai2_producer_contract_test COMMAND ai2_producer_contract_test)
