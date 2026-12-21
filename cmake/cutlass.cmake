include(FetchContent)

set(ROBOVERSE_CUTLASS_URL
    https://github.com/NVIDIA/cutlass/archive/refs/tags/v4.9.0.tar.gz
    CACHE STRING "CUTLASS 4.9.0 source archive; a local file:// copy also works")
FetchContent_Declare(
  cutlass
  URL ${ROBOVERSE_CUTLASS_URL}
  URL_HASH SHA256=9d64fe4f29d02b040ee43907b20710e2951c75a9e42c0353fff3428d160ed3a5
  DOWNLOAD_EXTRACT_TIMESTAMP ON
  # No CMakeLists.txt there, so only the headers are fetched and nothing is configured.
  SOURCE_SUBDIR include)
FetchContent_MakeAvailable(cutlass)

add_library(cutlass_headers INTERFACE)
target_include_directories(cutlass_headers SYSTEM INTERFACE ${cutlass_SOURCE_DIR}/include)
