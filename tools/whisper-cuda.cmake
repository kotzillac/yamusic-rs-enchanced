# whisper-rs-sys 0.15.0 builds a private copy of whisper.cpp in OUT_DIR.
# CUDA 13.3 on Windows can reject the softmax opt-in shared-memory limit
# (CUDA_ERROR_INVALID_VALUE). ggml aborts instead of returning an error.
# Keep normal kernels within the default limit and let ggml select its
# existing low-memory kernel for larger rows. Never edit registry sources.
if(NOT WIN32 OR NOT DEFINED ENV{OUT_DIR})
    return()
endif()
file(TO_CMAKE_PATH "$ENV{OUT_DIR}/whisper.cpp" copy_root)
if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL copy_root)
    message(FATAL_ERROR "Unexpected whisper.cpp source directory")
endif()
if(NOT GGML_CUDA)
    include("${CMAKE_CURRENT_LIST_DIR}/whisper-directml.cmake")
    return()
endif()
set(kernel "${copy_root}/ggml/src/ggml-cuda/softmax.cu")
file(READ "${kernel}" source)
if(source MATCHES "YAMUSIC_DEFAULT_SMEM")
    return()
endif()
if(NOT source MATCHES "if [(]nbytes_shared <= smpbo[)]" OR NOT source MATCHES "CUDA_SET_SHARED_MEMORY_LIMIT")
    message(FATAL_ERROR "Review the softmax workaround for this version of ggml")
endif()
string(REPLACE "if (nbytes_shared <= smpbo)" "if (nbytes_shared <= ggml_cuda_info().devices[id].smpb)" source "${source}")
string(REGEX REPLACE "CUDA_SET_SHARED_MEMORY_LIMIT[(][^;]+;" "/* YAMUSIC_DEFAULT_SMEM */" source "${source}")
file(WRITE "${kernel}" "${source}")
