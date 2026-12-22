list (APPEND vmecpp_sources
  ${CMAKE_CURRENT_SOURCE_DIR}/nestor.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/nestor.h
)
if(VMECPP_USE_CUDA)
  list (APPEND vmecpp_sources
    ${CMAKE_CURRENT_SOURCE_DIR}/nestor_cuda.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/nestor_cuda.h
  )
endif()
set (vmecpp_sources "${vmecpp_sources}" PARENT_SCOPE)
