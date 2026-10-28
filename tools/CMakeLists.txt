add_subdirectory(meld-opt)
add_subdirectory(meld-run)

if(MELD_ENABLE_NVPTX)
  add_subdirectory(meld-codec)
endif()
