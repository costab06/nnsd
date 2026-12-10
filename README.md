# NNSD — Neural Network Server

Originally written by Brian Costa in C in 1989 as a Novell NetWare 386 NLM, NNSD is now a native Linux C/CUDA neural network engine. Version 1.0.0 is the modernized source release.

Features include CPU and CUDA training, persisted continuation, fixed-weight testing, batched inference, automatic inference backend selection and parallel CSV processing. Applications should use the companion [nnsd_client](https://github.com/costab06/nnsd_client/tree/v1.0.0) service rather than managing engine network IDs directly.

## Build and run

The current build targets Linux x86-64, C11, CMake 3.20+, a compatible NVIDIA CUDA toolkit and driver, and NVIDIA management library development files. CUDA architecture 89 is hardcoded; CPU execution is supported but configuring this build still requires CUDA. Native compiler optimization targets the build host. Other platforms and GPU architectures are not certified.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j$(nproc)
ctest --test-dir build-release --output-on-failure
mkdir -p "$HOME/nnsd-data"
NNSD_MOUNT_POINT="$HOME/nnsd-data" ./start.sh
```

The engine TCP port is 2122 and the default REST port is 9090. Keep engine interfaces on a trusted network. The optional configuration defaults to `/opt/neural/conf/nnsd.conf`; the startup script accepts `NNSD_CONFIG`, `NNSD_INTERFACE`, `NNSD_REST_PORT` and `NNSD_BUILD_DIR`. Use the same data mount in the client.

## License

Original project code: Apache License 2.0. Bundled third-party code retains its own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). This is a source release, not a portable binary distribution.
