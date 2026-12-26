cmake_minimum_required(VERSION 3.20)

project(Ember VERSION 0.1.0 LANGUAGES CXX)

include(CTest)
find_package(ICU REQUIRED COMPONENTS uc)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED IMPORTED_TARGET libpcre2-8)

add_library(ember_engine STATIC
    engine/src/activation.cpp
    engine/src/attention.cpp
    engine/src/elementwise.cpp
    engine/src/embedding.cpp
    engine/src/linear.cpp
    engine/src/graph.cpp
    engine/src/gguf.cpp
    engine/src/matmul.cpp
    engine/src/normalization.cpp
    engine/src/reduction.cpp
    engine/src/qwen2_mlp.cpp
    engine/src/qwen2_decoder_layer.cpp
    engine/src/qwen2_lm_head.cpp
    engine/src/qwen2_model.cpp
    engine/src/qwen2_gguf_loader.cpp
    engine/src/greedy.cpp
    engine/src/sampler.cpp
    engine/src/chat.cpp
    engine/src/qwen2_generation.cpp
    engine/src/qwen2_checkpoint.cpp
    engine/src/rope.cpp
    engine/src/softmax.cpp
    engine/src/tensor.cpp
    engine/src/tokenizer.cpp
)
add_library(Ember::Engine ALIAS ember_engine)

add_executable(ember
    tools/ember.cpp
)
target_link_libraries(ember PRIVATE Ember::Engine)
target_compile_features(ember PRIVATE cxx_std_20)
set_target_properties(ember PROPERTIES CXX_EXTENSIONS OFF)

target_include_directories(ember_engine
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/engine/include>
)
target_compile_features(ember_engine PUBLIC cxx_std_20)
set_target_properties(ember_engine PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(ember_engine PRIVATE ICU::uc PkgConfig::PCRE2)

function(ember_enable_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

ember_enable_warnings(ember_engine)
ember_enable_warnings(ember)

if(BUILD_TESTING)
    add_executable(ember_engine_tests
        tests/engine/test_tensor.cpp
    )
    target_link_libraries(ember_engine_tests PRIVATE Ember::Engine)
    target_compile_features(ember_engine_tests PRIVATE cxx_std_20)
    set_target_properties(ember_engine_tests PROPERTIES CXX_EXTENSIONS OFF)
    ember_enable_warnings(ember_engine_tests)
    add_test(NAME ember_engine_tests COMMAND ember_engine_tests)

    add_executable(ember_tokenizer_tests
        tests/tokenizer/test_qwen2_bpe.cpp
    )
    target_link_libraries(ember_tokenizer_tests PRIVATE Ember::Engine)
    target_compile_features(ember_tokenizer_tests PRIVATE cxx_std_20)
    set_target_properties(ember_tokenizer_tests PROPERTIES CXX_EXTENSIONS OFF)
    ember_enable_warnings(ember_tokenizer_tests)
    add_test(NAME ember_tokenizer_tests COMMAND ember_tokenizer_tests)

    add_executable(ember_qwen2_loader_tests
        tests/engine/test_qwen2_gguf_loader.cpp
    )
    target_link_libraries(ember_qwen2_loader_tests PRIVATE Ember::Engine)
    target_compile_features(ember_qwen2_loader_tests PRIVATE cxx_std_20)
    set_target_properties(ember_qwen2_loader_tests PROPERTIES CXX_EXTENSIONS OFF)
    ember_enable_warnings(ember_qwen2_loader_tests)
    add_test(NAME ember_qwen2_loader_tests COMMAND ember_qwen2_loader_tests)

    add_executable(ember_qwen2_generation_tests
        tests/engine/test_qwen2_generation.cpp
    )
    target_link_libraries(ember_qwen2_generation_tests PRIVATE Ember::Engine)
    target_compile_features(ember_qwen2_generation_tests PRIVATE cxx_std_20)
    set_target_properties(ember_qwen2_generation_tests PROPERTIES CXX_EXTENSIONS OFF)
    ember_enable_warnings(ember_qwen2_generation_tests)
    add_test(NAME ember_qwen2_generation_tests COMMAND ember_qwen2_generation_tests)

    add_executable(ember_runtime_tests
        tests/engine/test_runtime.cpp
    )
    target_link_libraries(ember_runtime_tests PRIVATE Ember::Engine)
    set_target_properties(ember_runtime_tests PROPERTIES CXX_EXTENSIONS OFF)
    ember_enable_warnings(ember_runtime_tests)
    add_test(NAME ember_runtime_tests COMMAND ember_runtime_tests)
endif()
