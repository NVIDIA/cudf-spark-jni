#!/bin/bash
#
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

set -ex

nvidia-smi

git submodule update --init --recursive

CUDA_VER=${CUDA_VER:-cuda`nvcc --version | sed -n 's/^.*release \([0-9]\+\)\..*$/\1/p'`}
USE_GDS=${USE_GDS:-ON}
BUILD_FAULTINJ=${BUILD_FAULTINJ:-ON}
BUILD_PROFILER=${BUILD_PROFILER:-ON}

# GDS cuFile RDMA libraries and libcupti_static.a are unavailable in the arm64 CUDA toolkit.
if [ "$(uname -m)" == "aarch64" ]; then
  USE_GDS="OFF"
  BUILD_FAULTINJ="OFF"
  BUILD_PROFILER="OFF"
fi

# disable the profiler and cufaultinj, since there are issues linking
# against libcupti_static.a in CUDA 13
if [ "${CUDA_VER}" == "cuda13" ]; then
  BUILD_FAULTINJ="OFF"
  BUILD_PROFILER="OFF"
fi

MVN_SETTINGS=${MVN_SETTINGS:-"ci/settings.xml"}
MVN="mvn -Dmaven.wagon.http.retryHandler.count=3 -B -s $MVN_SETTINGS"
PARALLEL_LEVEL=${PARALLEL_LEVEL:-4}
${MVN} verify ${MVN_MIRROR} \
  -DCPP_PARALLEL_LEVEL=${PARALLEL_LEVEL} \
  -Dlibcudf.build.configure=true \
  -DUSE_GDS=${USE_GDS} \
  -Dnative.chunks.require=true \
  -Dtest=*,!CuFileTest,!CudaFatalTest,!ColumnViewNonEmptyNullsTest,!NativeDepsLoaderTest,!PackagedJarOriginCheck \
  -DBUILD_TESTS=ON -DBUILD_BENCHMARKS=ON \
  -DBUILD_FAULTINJ=${BUILD_FAULTINJ} \
  -DBUILD_PROFILER=${BUILD_PROFILER}

build_name=$(${MVN} help:evaluate -Dexpression=project.build.finalName -q -DforceStdout)
jni_classifier=$(${MVN} help:evaluate -Dexpression=jni.classifier -q -DforceStdout)
. ci/check-cuda-dependencies.sh "target/${build_name}-${jni_classifier}.jar"
