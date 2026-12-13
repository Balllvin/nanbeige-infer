cmake_minimum_required(VERSION 3.20)
project(nanbeige_vk LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Python3 REQUIRED)
find_package(Threads REQUIRED)

file(GLOB SHADER_SRCS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp")
set(SHADERS_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/shaders_embedded.h")

add_custom_command(
    OUTPUT "${SHADERS_HEADER}"
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/shaders/compile_shaders.py"
        --shader-dir "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        --build-dir "${CMAKE_CURRENT_BINARY_DIR}/spv"
        --out-header "${SHADERS_HEADER}"
    DEPENDS ${SHADER_SRCS} "${CMAKE_CURRENT_SOURCE_DIR}/shaders/compile_shaders.py"
    COMMENT "Compiling GLSL compute shaders to SPIR-V"
)

add_custom_target(compile_shaders DEPENDS "${SHADERS_HEADER}")

add_executable(nanbeige-vk
    main.cpp
    vk_ctx.cpp
    gguf.cpp
    tokenizer.cpp
    chat_template.cpp
    model.cpp
    dflash2.cpp
    server.cpp
)

add_dependencies(nanbeige-vk compile_shaders)
target_include_directories(nanbeige-vk PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
target_compile_options(nanbeige-vk PRIVATE -O3 -march=native -Wall -Wextra -Wno-missing-field-initializers)
target_link_libraries(nanbeige-vk PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)
