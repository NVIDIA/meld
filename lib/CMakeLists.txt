add_subdirectory(Conversion)
add_subdirectory(Dialect)
add_subdirectory(Execution)
add_subdirectory(Runtime)

if(MELD_ENABLE_NVPTX)
  add_subdirectory(Target)
  add_subdirectory(Codec)
endif()
