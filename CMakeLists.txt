cmake_minimum_required(VERSION 4.0)
project(qwen VERSION 0.0.1 LANGUAGES C)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
	set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build Type" FORCE)
	set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release
		RelWithDebInfo MinSizeRel)
endif()
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
option(QWEN_NATIVE    "optimize for the host CPU (-march=native)" OFF)
option(QWEN25		  "Building Qwen2.5-0.5B" ON)

set(QWEN_SOURCES 
	src/qwen.c 
	src/qwen_utils.c
	src/qwen_math.c
)

add_library(qwen STATIC ${QWEN_SOURCES})
target_include_directories(qwen PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(QWEN_NATIVE)
	target_compile_options(qwen PRIVATE -march=native)
	message(STATUS "Building with -march=native")
endif()

if(QWEN25)
	target_compile_definitions(qwen PRIVATE QWEN25=1)
	message(STATUS "Building Qwen2.5-0.5B")
endif()



#	FINDING AND INCLUDING BLAS. BLIS IS ALSO SUPPORTED
if(BLA_VENDOR STREQUAL "FLAME")
	set(CBLAS_SUFFIXES blis)
elseif(BLA_VENDOR STREQUAL "OpenBLAS")
	set(CBLAS_SUFFIXES openblas openblas-pthread)
else()
	set(CBLAS_SUFFIXES openblas openblas-pthread blis)
endif()

find_package(BLAS)
find_path(CBLAS_INCLUDE_DIR cblas.h PATH_SUFFIXES ${CBLAS_SUFFIXES})
if(NOT BLAS_FOUND)
	message(FATAL_ERROR "BLAS not found; OpenBLAS / BLIS needed for qwen")
endif()
if(NOT CBLAS_INCLUDE_DIR)
	message(FATAL_ERROR "cblas.h not found; install OpenBLAS / BLIS development headers")
endif()

include(CheckSymbolExists)
set(CMAKE_REQUIRED_INCLUDES ${CBLAS_INCLUDE_DIR})
set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
check_symbol_exists(cblas_sgemm cblas.h QWEN_HAS_CBLAS)
unset(CMAKE_REQUIRED_INCLUDES)
unset(CMAKE_REQUIRED_LIBRARIES)
if(NOT QWEN_HAS_CBLAS)
	message(FATAL_ERROR "BLAS found but it lacks the CBLAS interface")
endif()

message(STATUS "Using BLAS: ${BLAS_LIBRARIES}")
message(STATUS "Using cblas.h: ${CBLAS_INCLUDE_DIR}")

target_compile_definitions(qwen PRIVATE QWEN_USE_BLAS)
target_include_directories(qwen PUBLIC ${CBLAS_INCLUDE_DIR})
if(UNIX AND NOT APPLE)
	target_link_libraries(qwen PRIVATE m)
endif()
target_link_libraries(qwen PRIVATE BLAS::BLAS)



#	BUILDING THE FINAL EXECUTABLE
add_executable(main main.c)
target_link_libraries(main PRIVATE qwen)



#	TODO
# option(QWEN_PROFILING "Keep the frame pointers + debug info so profilers can unwind" OFF)
# option(QWEN_SANITIZE  "Build with ASan + UBSan for tests only. Never to be used while benchmarking" OFF)
