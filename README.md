# NemoArch

Radiance 2.10.1 architecture overlay for `mistralai/NemoChonk-Nano-95B-A7B-Preview`. This is a standalone decoder target inside the Radiance build, not a server plugin. It includes a CPU reference, ROCm TP2 AQL decode, native speculative decoding, and regression tests. No weights or compiled binaries are included.

## Build

Use a clean Radiance checkout at `fb0b4a3cfdf4f810592f1bdb3d02dd1f10fa8949`, CMake, Ninja, and ROCm Clang with gfx1201 support. From this repository:

```bash
export RAD=/absolute/path/to/clean/radiance
bash install.sh "$RAD"
cd "$RAD"
C=/opt/rocm/llvm/bin/clang++
cmake -S . -B build-nemo -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER="$C" \
  -DCMAKE_HIP_COMPILER="$C" -DNEMO_HIPCC="$C" -DRAD_WITH_HIP=ON \
  -DRAD_WITH_FFMPEG=OFF -DRAD_BUILD_TESTS=ON -DRAD_NEMOCHONK=ON \
  -DRAD_NEMO_GPU=ON -DRAD_NEMO_NORMAL_SCALES=ON -DRAD_NEMO_PIPELINE=ON \
  -DRAD_NEMO_FAST_SELECT=ON -DRAD_NEMO_STREAM_WEIGHTS=OFF
cmake --build build-nemo --target rad-nemochonk-aql nemo_test_{coupled,draft_policy,ffn,dsa,gdp,residual,int8_head} -j8
ctest --test-dir build-nemo -R '^nemo_' --output-on-failure
```

The installer copies the architecture and enables CTest discovery before architecture registration. The GPU kernels are compiled directly with ROCm Clang.

## Run

With a separately obtained checkpoint and two free peer-accessible 32 GiB R9700 GPUs:

```bash
export MODEL=/absolute/path/to/NemoChonk-Nano-95B-A7B-Preview
export HIP_VISIBLE_DEVICES=0,1 NEMO_PEER_BLOCKS=3 NEMO_OVERLAP=1 NEMO_GEMV=24x8
export NEMO_MTP=3 NEMO_DRAFT_VOCAB=65536 NEMO_DRAFT_DEPTH=adaptive
export NEMO_DRAFT_HYBRID=1 NEMO_DRAFT_STOP=0.90 NEMO_BUDGET_MS=0
python3 arch/nemochonk/text.py build-nemo/arch/nemochonk/rad-nemochonk-aql "$MODEL" 128 'The capital of Germany is'
```

The reduced vocabulary applies only to greedy draft proposals. Target verification retains the full BF16 head. Context limit: 8192 tokens. Radiance license and notices are included; model licensing is separate.
