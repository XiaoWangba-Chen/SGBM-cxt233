if(NOT DEFINED CONSUMER_SOURCE_DIR OR NOT DEFINED CONSUMER_BINARY_DIR)
    message(FATAL_ERROR "Consumer source and binary directories are required")
endif()
if(NOT DEFINED INSTALL_PREFIX OR NOT DEFINED PROJECT_BINARY_DIR)
    message(FATAL_ERROR "Install prefix and project binary directory are required")
endif()

if(NOT DEFINED BUILD_TYPE OR BUILD_TYPE STREQUAL "")
    set(BUILD_TYPE "Debug")
endif()
if(NOT DEFINED PROJECT_SOURCE_DIR)
    set(PROJECT_SOURCE_DIR "")
endif()
if(NOT DEFINED CONFIG_PREFIX)
    set(CONFIG_PREFIX "")
endif()

# 配置文件加载是可选能力：默认只用主包的安装前缀，给出 CONFIG_PREFIX 时才把配置包
# 一并交给 Consumer，用于验收 --config 这条路径。
set(consumer_prefix_path "${INSTALL_PREFIX}")
if(NOT CONFIG_PREFIX STREQUAL "")
    set(consumer_prefix_path "${INSTALL_PREFIX};${CONFIG_PREFIX}")
endif()

set(CONSUMER_SOURCE_COPY_DIR "${CONSUMER_BINARY_DIR}-source")
file(
    REMOVE_RECURSE
    "${INSTALL_PREFIX}"
    "${CONSUMER_BINARY_DIR}"
    "${CONSUMER_SOURCE_COPY_DIR}"
)
file(COPY "${CONSUMER_SOURCE_DIR}/" DESTINATION "${CONSUMER_SOURCE_COPY_DIR}")

execute_process(
    COMMAND
        "${CMAKE_COMMAND}"
        --install "${PROJECT_BINARY_DIR}"
        --prefix "${INSTALL_PREFIX}"
        --config "${BUILD_TYPE}"
    RESULT_VARIABLE install_result
    OUTPUT_VARIABLE install_output
    ERROR_VARIABLE install_error
)
if(NOT install_result EQUAL 0)
    message(
        FATAL_ERROR
        "Consumer prerequisite install failed:\n${install_output}\n${install_error}"
    )
endif()

# 安装后的 Package Config 和 Targets 不得把主仓库源码目录泄漏给 Consumer。
file(GLOB_RECURSE package_files
    "${INSTALL_PREFIX}/lib*/cmake/uav_nav/*"
)
foreach(package_file IN LISTS package_files)
    file(READ "${package_file}" package_content)
    if(NOT PROJECT_SOURCE_DIR STREQUAL "")
        string(FIND "${package_content}" "${PROJECT_SOURCE_DIR}" source_path_index)
        if(NOT source_path_index EQUAL -1)
            message(
                FATAL_ERROR
                "Installed package leaks source path: ${package_file}"
            )
        endif()
    endif()
endforeach()

execute_process(
    COMMAND
        "${CMAKE_COMMAND}"
        -S "${CONSUMER_SOURCE_COPY_DIR}"
        -B "${CONSUMER_BINARY_DIR}"
        "-DCMAKE_PREFIX_PATH=${consumer_prefix_path}"
        -DCMAKE_BUILD_TYPE=${BUILD_TYPE}
    RESULT_VARIABLE configure_result
    OUTPUT_VARIABLE configure_output
    ERROR_VARIABLE configure_error
)
if(NOT configure_result EQUAL 0)
    message(
        FATAL_ERROR
        "External consumer configure failed:\n${configure_output}\n${configure_error}"
    )
endif()

execute_process(
    COMMAND
        "${CMAKE_COMMAND}"
        --build "${CONSUMER_BINARY_DIR}"
        --parallel
    RESULT_VARIABLE build_result
    OUTPUT_VARIABLE build_output
    ERROR_VARIABLE build_error
)
if(NOT build_result EQUAL 0)
    message(
        FATAL_ERROR
        "External consumer build failed:\n${build_output}\n${build_error}"
    )
endif()

execute_process(
    COMMAND
        "${CMAKE_CTEST_COMMAND}"
        --test-dir "${CONSUMER_BINARY_DIR}"
        --output-on-failure
    RESULT_VARIABLE test_result
    OUTPUT_VARIABLE test_output
    ERROR_VARIABLE test_error
)
if(NOT test_result EQUAL 0)
    message(
        FATAL_ERROR
        "External consumer tests failed:\n${test_output}\n${test_error}"
    )
endif()

execute_process(
    COMMAND "${CONSUMER_BINARY_DIR}/uav_nav_consumer_demo"
    RESULT_VARIABLE demo_result
    OUTPUT_VARIABLE demo_output
    ERROR_VARIABLE demo_error
)
if(NOT demo_result EQUAL 0)
    message(
        FATAL_ERROR
        "External consumer demo failed:\n${demo_output}\n${demo_error}"
    )
endif()

string(FIND "${demo_output}" "pipeline_complete=1" pipeline_index)
string(FIND "${demo_output}" "clean_shutdown=1" shutdown_index)
if(pipeline_index EQUAL -1 OR shutdown_index EQUAL -1)
    message(
        FATAL_ERROR
        "External consumer demo did not produce a complete clean Trace:\n${demo_output}"
    )
endif()

if(CONFIG_PREFIX STREQUAL "")
    message("External consumer verification passed:\n${demo_output}")
    return()
endif()

# 以下两条用例只在给出配置包前缀时运行。样例配置由配置包自己安装，因此这里只引用
# 安装产物，不回退到主仓库源码树。
file(GLOB config_examples "${CONFIG_PREFIX}/*/uav_nav_config_yaml/examples/uav.yaml"
     "${CONFIG_PREFIX}/share/uav_nav_config_yaml/examples/uav.yaml")
list(LENGTH config_examples config_example_count)
if(config_example_count LESS 1)
    message(FATAL_ERROR "配置包前缀里没有已安装的样例配置: ${CONFIG_PREFIX}")
endif()
list(GET config_examples 0 config_example)

execute_process(
    COMMAND "${CONSUMER_BINARY_DIR}/uav_nav_consumer_demo" --config "${config_example}"
    RESULT_VARIABLE config_result
    OUTPUT_VARIABLE config_output
    ERROR_VARIABLE config_error
)
if(NOT config_result EQUAL 0)
    message(
        FATAL_ERROR
        "External consumer demo with --config failed:\n${config_output}\n${config_error}"
    )
endif()
# 样例把 normal/background 覆盖成 2，因此这里能直接看出文件值确实进入了 Scheduler。
foreach(required_marker IN ITEMS "config_source=" "config_override_count=3"
                                 "config_scheduler_workers realtime=1 normal=2 background=2"
                                 "config_acceptance=pass" "pipeline_complete=1"
                                 "clean_shutdown=1")
    string(FIND "${config_output}" "${required_marker}" marker_index)
    if(marker_index EQUAL -1)
        message(
            FATAL_ERROR
            "Demo with --config is missing ${required_marker}:\n${config_output}"
        )
    endif()
endforeach()
string(FIND "${demo_output}" "config_source=none" default_marker_index)
if(default_marker_index EQUAL -1)
    message(
        FATAL_ERROR
        "不带配置的 Consumer 运行没有报告 config_source=none:\n${demo_output}"
    )
endif()

# 坏配置必须以专属退出码失败，并且不得走到 pipeline_complete。
set(config_bad "${CONSUMER_BINARY_DIR}/bad-startup-config.yaml")
file(WRITE "${config_bad}" "runtime:\n  scheduler:\n    normal_workers: \"2\"\n")
execute_process(
    COMMAND "${CONSUMER_BINARY_DIR}/uav_nav_consumer_demo" --config "${config_bad}"
    RESULT_VARIABLE bad_result
    OUTPUT_VARIABLE bad_output
    ERROR_VARIABLE bad_error
)
if(NOT bad_result EQUAL 3)
    message(
        FATAL_ERROR
        "坏配置应以退出码 3 失败，实际 ${bad_result}:\n${bad_output}\n${bad_error}"
    )
endif()
string(FIND "${bad_output}" "config_error=" bad_marker_index)
if(bad_marker_index EQUAL -1)
    message(FATAL_ERROR "坏配置没有报告 config_error:\n${bad_output}")
endif()
string(FIND "${bad_output}" "pipeline_complete" leaked_index)
if(NOT leaked_index EQUAL -1)
    message(
        FATAL_ERROR
        "坏配置却走到了业务流水线，说明启动没有被拦住:\n${bad_output}"
    )
endif()

# 缺失文件同样必须失败，且不能悄悄按默认值继续启动。
execute_process(
    COMMAND
        "${CONSUMER_BINARY_DIR}/uav_nav_consumer_demo" --config
        "${CONSUMER_BINARY_DIR}/no-such-startup-config.yaml"
    RESULT_VARIABLE missing_result
    OUTPUT_VARIABLE missing_output
    ERROR_VARIABLE missing_error
)
if(NOT missing_result EQUAL 3)
    message(
        FATAL_ERROR
        "缺失配置应以退出码 3 失败，实际 ${missing_result}:\n${missing_output}"
    )
endif()
string(FIND "${missing_output}" "配置文件不可读" missing_marker_index)
if(missing_marker_index EQUAL -1)
    message(FATAL_ERROR "缺失配置没有给出可读原因:\n${missing_output}")
endif()

message(
    "External consumer verification passed (with config package):\n${config_output}"
)
