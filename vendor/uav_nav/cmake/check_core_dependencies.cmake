if(NOT DEFINED CORE_INCLUDE_DIR OR NOT DEFINED CORE_SOURCE_DIR)
    message(FATAL_ERROR
        "CORE_INCLUDE_DIR and CORE_SOURCE_DIR must be provided"
    )
endif()

set(core_files)
file(GLOB_RECURSE include_files
    "${CORE_INCLUDE_DIR}/*.h"
    "${CORE_INCLUDE_DIR}/*.hpp"
)
file(GLOB_RECURSE source_files
    "${CORE_SOURCE_DIR}/*.c"
    "${CORE_SOURCE_DIR}/*.cc"
    "${CORE_SOURCE_DIR}/*.cpp"
    "${CORE_SOURCE_DIR}/*.h"
    "${CORE_SOURCE_DIR}/*.hpp"
)
list(APPEND core_files ${include_files} ${source_files})

set(forbidden_core_references
    "uav_nav/framework/"
    "uav_nav/common/types.hpp"
    "uav_nav/data/stores.hpp"
    "uav_nav/data/current_object.hpp"
    "uav_nav/runtime/event.hpp"
)

foreach(core_file IN LISTS core_files)
    file(READ "${core_file}" core_content)
    foreach(forbidden_reference IN LISTS forbidden_core_references)
        string(FIND "${core_content}" "${forbidden_reference}" reference_position)
        if(NOT reference_position EQUAL -1)
            message(FATAL_ERROR
                "core layer must not reference ${forbidden_reference}: ${core_file}"
            )
        endif()
    endforeach()
endforeach()
