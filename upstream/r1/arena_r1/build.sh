#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ARENA"
gcc -O3 -ffast-math -march=native -shared -fPIC nr.c -o "$RT/nr_ldpc.so.new"
mv "$RT/nr_ldpc.so.new" "$RT/nr_ldpc.so"
if [[ ! -x "$RT/pytools/bin/cmake" ]]; then
    "$PY" -m pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org --target "$RT/pytools" cmake==3.31.10
fi
cd "$RT/vvenc"
if [[ ! -f vv.tar.gz ]]; then
    curl -kfLsS --retry 3 https://codeload.github.com/fraunhoferhhi/vvenc/tar.gz/refs/tags/v1.14.0 -o vv.tar.gz
fi
echo 'dd43d061d59dbc0d9b9ae5b99cb40672877dd811646228938f065798939ee174  vv.tar.gz' | sha256sum -c -
if [[ ! -f CMakeLists.txt ]]; then tar xzf vv.tar.gz --strip-components 1; fi
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"${BUILD_JOBS:-16}" --target vvencFFapp vvencapp
mkdir -p "$TORCH_HOME/hub/checkpoints"
cd "$TORCH_HOME/hub/checkpoints"
model=alexnet-owt-7be5be79.pth
if [[ ! -f $model ]]; then
    curl -kfLsS --retry 3 "https://download.pytorch.org/models/$model" -o "$model"
fi
echo "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02  $model" | sha256sum -c -
