cmake_minimum_required(VERSION 3.16)

project(
    uav_nav
    VERSION 0.1.0
    DESCRIPTION "Middleware-independent micro UAV navigation framework"
    LANGUAGES CXX
)

# Keep the compilation database available for clangd and other tooling.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)
include(CMakePackageConfigHelpers)
include(GNUInstallDirs)
find_package(Threads REQUIRED)

# 给出已安装的 uav_nav_config_yaml 前缀时，外部 Consumer 流程会额外验收 --config 路径；
# 默认留空，主包的验收链不依赖 YAML。
set(UAV_NAV_CONFIG_YAML_PREFIX ""
    CACHE PATH "Prefix of an installed uav_nav_config_yaml package, for the --config consumer case")

set(uav_nav_install_cmake_dir
    "${CMAKE_INSTALL_LIBDIR}/cmake/uav_nav")

add_custom_target(uav_nav_core_dependency_check ALL
    COMMAND
        ${CMAKE_COMMAND}
        -DCORE_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include/uav_nav/core
        -DCORE_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/src/core
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_core_dependencies.cmake
    VERBATIM
)

function(uav_nav_enable_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(
            ${target_name}
            PRIVATE
                -Wall
                -Wextra
                -Wpedantic
        )
    endif()
endfunction()

add_library(uav_nav_core
    src/core/core.cpp
    src/core/scheduler.cpp
    src/core/steady_clock.cpp
)
add_library(uav_nav::core ALIAS uav_nav_core)
set_target_properties(uav_nav_core PROPERTIES EXPORT_NAME core)
add_dependencies(uav_nav_core uav_nav_core_dependency_check)
target_link_libraries(uav_nav_core PUBLIC Threads::Threads)

target_include_directories(
    uav_nav_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
uav_nav_enable_warnings(uav_nav_core)

# 框架契约层只提供领域类型、Channel 和领域事件；实现依赖核心层。
add_library(uav_nav_framework
    src/framework/uav_application.cpp
)
add_library(uav_nav::framework ALIAS uav_nav_framework)
set_target_properties(uav_nav_framework PROPERTIES EXPORT_NAME framework)
target_link_libraries(uav_nav_framework PUBLIC uav_nav::core)
target_include_directories(
    uav_nav_framework
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
uav_nav_enable_warnings(uav_nav_framework)

# 只导出系统核心层和框架契约层。Fake 用户层位于独立 Consumer fixture，
# 不成为主仓库目标或 SDK 的稳定安装接口。
install(
    TARGETS uav_nav_core uav_nav_framework
    EXPORT uav_navTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(
    DIRECTORY include/uav_nav/core include/uav_nav/framework
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/uav_nav
    FILES_MATCHING
        PATTERN "*.hpp"
)

install(
    FILES
        include/uav_nav/core.hpp
        include/uav_nav/framework.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/uav_nav
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/uav_navConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/uav_navConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/uav_navConfig.cmake"
    INSTALL_DESTINATION ${uav_nav_install_cmake_dir}
    NO_CHECK_REQUIRED_COMPONENTS_MACRO
)

install(
    EXPORT uav_navTargets
    FILE uav_navTargets.cmake
    NAMESPACE uav_nav::
    DESTINATION ${uav_nav_install_cmake_dir}
)

install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/uav_navConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/uav_navConfigVersion.cmake"
    DESTINATION ${uav_nav_install_cmake_dir}
)

if(BUILD_TESTING)
    add_test(
        NAME uav_nav.core_dependency_direction
        COMMAND
            ${CMAKE_COMMAND}
            -DCORE_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include/uav_nav/core
            -DCORE_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/src/core
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_core_dependencies.cmake
    )

    add_test(
        NAME uav_nav.external_consumer
        COMMAND
            ${CMAKE_COMMAND}
            -DCONSUMER_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/tests/consumer
            -DCONSUMER_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}/consumer-build
            -DINSTALL_PREFIX=${CMAKE_CURRENT_BINARY_DIR}/consumer-install
            -DPROJECT_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}
            -DPROJECT_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
            -DBUILD_TYPE=${CMAKE_BUILD_TYPE}
            -DCONFIG_PREFIX=${UAV_NAV_CONFIG_YAML_PREFIX}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/run_external_consumer.cmake
    )

    add_executable(uav_nav_framework_contract_test
        tests/framework_contract_test.cpp
    )
    target_link_libraries(uav_nav_framework_contract_test PRIVATE uav_nav::framework)
    uav_nav_enable_warnings(uav_nav_framework_contract_test)

    add_test(
        NAME uav_nav.framework_contract
        COMMAND uav_nav_framework_contract_test
    )

    add_executable(uav_nav_component_contract_test
        tests/component_contract_test.cpp
    )
    target_link_libraries(uav_nav_component_contract_test PRIVATE uav_nav::framework)
    uav_nav_enable_warnings(uav_nav_component_contract_test)

    add_test(
        NAME uav_nav.component_contract
        COMMAND uav_nav_component_contract_test
    )

    add_executable(uav_nav_navigation_map_contract_test
        tests/navigation_map_contract_test.cpp
    )
    target_link_libraries(uav_nav_navigation_map_contract_test
        PRIVATE uav_nav::framework)
    uav_nav_enable_warnings(uav_nav_navigation_map_contract_test)

    add_test(
        NAME uav_nav.navigation_map_contract
        COMMAND uav_nav_navigation_map_contract_test
    )

    add_executable(uav_nav_smoke_test
        tests/smoke_test.cpp
    )
    target_link_libraries(uav_nav_smoke_test PRIVATE uav_nav::core)
    uav_nav_enable_warnings(uav_nav_smoke_test)

    add_test(
        NAME uav_nav.smoke
        COMMAND uav_nav_smoke_test
    )

    add_executable(uav_nav_time_test
        tests/time_test.cpp
    )
    target_link_libraries(uav_nav_time_test PRIVATE uav_nav::core)
    uav_nav_enable_warnings(uav_nav_time_test)

    add_test(
        NAME uav_nav.time
        COMMAND uav_nav_time_test
    )

    add_executable(uav_nav_types_test
        tests/types_test.cpp
    )
    target_link_libraries(uav_nav_types_test PRIVATE uav_nav::framework)
    uav_nav_enable_warnings(uav_nav_types_test)

    add_test(
        NAME uav_nav.types
        COMMAND uav_nav_types_test
    )

    add_executable(uav_nav_latest_value_test
        tests/latest_value_test.cpp
    )
    target_link_libraries(uav_nav_latest_value_test PRIVATE uav_nav::core)
    uav_nav_enable_warnings(uav_nav_latest_value_test)

    add_test(
        NAME uav_nav.latest_value
        COMMAND uav_nav_latest_value_test
    )

    add_executable(uav_nav_ring_buffer_test
        tests/ring_buffer_test.cpp
    )
    target_link_libraries(uav_nav_ring_buffer_test PRIVATE uav_nav::core)
    uav_nav_enable_warnings(uav_nav_ring_buffer_test)

    add_test(
        NAME uav_nav.ring_buffer
        COMMAND uav_nav_ring_buffer_test
    )

    add_executable(uav_nav_request_mailbox_test
        tests/request_mailbox_test.cpp
    )
    target_link_libraries(uav_nav_request_mailbox_test PRIVATE uav_nav::core)
    uav_nav_enable_warnings(uav_nav_request_mailbox_test)

    add_test(
        NAME uav_nav.request_mailbox
        COMMAND uav_nav_request_mailbox_test
    )

    add_executable(uav_nav_current_object_test
        tests/current_object_test.cpp
    )
    target_link_libraries(uav_nav_current_object_test PRIVATE uav_nav::core)
    uav_nav_enable_warnings(uav_nav_current_object_test)

    add_test(
        NAME uav_nav.current_object
        COMMAND uav_nav_current_object_test
    )

    add_executable(uav_nav_scheduler_test
        tests/scheduler_test.cpp
    )
    target_link_libraries(uav_nav_scheduler_test PRIVATE uav_nav::core)
    uav_nav_enable_warnings(uav_nav_scheduler_test)

    add_test(
        NAME uav_nav.scheduler
        COMMAND uav_nav_scheduler_test
    )

endif()
