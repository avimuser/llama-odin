# llama-odin

Bindings for `llama.cpp` in `odin` using `runic`

## TODO
  - [ ] Fix generation on windows
  - [ ] Other backend support?

## Usage

Copy everything in `out/` into your source tree

## How the bundled libraries were built

llama.cpp version v1.1.0

```sh
cmake -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_VULKAN=ON \
    -DLLAMA_BUILD_MTMD=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF \
    -DLLAMA_CONNECT=OFF

cmake --build build --config Release --parallel
cmake --install build --prefix install
```

On windows `--preset x64-windows-llvm-release` was added to optimize file size
