#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Reuse the Jenkins workload with public dependencies and an immutable local image.
set -euo pipefail
# This script receives the job token only while preparing its private netrc.
set +x
[[ "${CLASSIFIER:?CUDA classifier required}" == cuda12 || "$CLASSIFIER" == cuda13 ]]
[[ "${JNI_IMAGE:?Verified toolchain image required}" =~ ^sha256:[0-9a-f]{64}$ ]]
mode=${JNI_MODE:-test}
[[ "$mode" == test || "$mode" == cpp-standalone || "$mode" == cache ]]
gpu_args=()
if [[ "$mode" == test || "$mode" == cpp-standalone ]]; then gpu_args=(--gpus all); fi
home_dir=${RUNNER_TEMP:?}/jni-home
mkdir -p "$home_dir/.m2/repository" "$home_dir/.ccache" "$home_dir/.cache/cpm" target
echo "JNI $CLASSIFIER (${JNI_ARCH:-$(uname -m)}): mode=$mode; Maven, ccache and CPM caches enabled"
auth_dir=
container_started=false

finish() {
  status=$?
  set +e
  printf '%s\n' "$status" > target/gha-exit-code.txt || :
  # A timed-out Docker client can leave the container running on the GPU.
  stopped=true
  if [[ -s target/gha-container.cid ]]; then
    container_id=$(< target/gha-container.cid)
    if ! timeout -k 5s 20s docker rm -f "$container_id" > target/gha-cleanup.log 2>&1; then
      # --rm normally already removed it. A daemon error is not proof of removal.
      if ! containers=$(timeout -k 5s 10s docker ps -aq --no-trunc --filter "id=$container_id") ||
          [[ -n "$containers" ]]; then
        stopped=false
      fi
    fi
  elif [[ "$container_started" == true ]]; then
    stopped=false
  fi
  if [[ "$stopped" == true && -n "$auth_dir" ]] &&
      python3 .github/scripts/gpu-ci/download-auth.py "$auth_dir/netrc" --stage target/gha-evidence; then
    [[ -z "${GITHUB_OUTPUT:-}" ]] || echo 'publish-safe=true' >> "$GITHUB_OUTPUT"
  else
    echo '::warning::Could not safely collect diagnostics; evidence and cache uploads are disabled.'
  fi
  [[ -z "$auth_dir" ]] || rm -rf -- "$auth_dir"
  exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Only approved PR workers receive this read-only, short-lived token. The file is
# outside caches/workspace and mounted read-only; approved build code can read it.
# No PAT, publishing credential or token environment variable enters the container.
auth_dir=$(mktemp -d "$RUNNER_TEMP/jni-download-auth.XXXXXXXX")
(umask 077; : > "$auth_dir/netrc")
if [[ -n "${GITHUB_DOWNLOAD_TOKEN:-}" ]]; then
  printf 'machine github.com login x-access-token password %s\n' \
    "$GITHUB_DOWNLOAD_TOKEN" > "$auth_dir/netrc"
  encoded=$(printf 'x-access-token:%s' "$GITHUB_DOWNLOAD_TOKEN" | base64 | tr -d '\n')
  printf '::add-mask::%s\n' "$encoded"
  unset encoded
fi
unset GITHUB_DOWNLOAD_TOKEN

# The Docker daemon can have a different group database from the runner.
runner_gid=$(id -g)
awk -F: -v gid="$runner_gid" '
  { print }
  $3 == gid { found = 1 }
  END { if (!found) print "jni-runner-" gid ":x:" gid ":" }
' /etc/group > "$auth_dir/group"

printf 'starting container\n' > target/gha-phase.txt || :
[[ "${JNI_WORKLOAD_DEADLINE:?Worker deadline required}" =~ ^[0-9]+$ ]]
remaining=$((JNI_WORKLOAD_DEADLINE - $(date +%s)))
if (( remaining <= 0 )); then
  echo "Workload budget exhausted during setup; collecting available evidence."
  exit 124
fi
echo "Workload budget remaining: $remaining seconds"

container_started=true
set +e
# Reserve 3x the larger clean CUDA build's ~750 MB footprint, rounded up to 3 GB.
# Variables in the command below are expanded inside the workload container.
# shellcheck disable=SC2016
timeout -k 30s "${remaining}s" docker run --rm --init "${gpu_args[@]}" \
  --cidfile "$PWD/target/gha-container.cid" --user "$(id -u):$runner_gid" \
  -v "$PWD:/workspace" -v "$home_dir:/home/ci" -v /etc/passwd:/etc/passwd:ro \
  -v "$auth_dir/group:/etc/group:ro" \
  -v "$auth_dir/netrc:/run/secrets/github.netrc:ro" \
  -w /workspace -e HOME=/home/ci -e WORKSPACE=/workspace \
  -e "CMAKE_NETRC=${CMAKE_NETRC:-OPTIONAL}" -e CMAKE_NETRC_FILE=/run/secrets/github.netrc \
  -e "CUDA_VER=$CLASSIFIER" \
  -e "JNI_MODE=$mode" \
  -e MAVEN_OPTS='-Duser.home=/home/ci -Dmaven.repo.local=/home/ci/.m2/repository' \
  -e "MVN_SETTINGS=/workspace/.github/scripts/gpu-ci/${MVN_SETTINGS_FILE:-settings.xml}" \
  -e "PARALLEL_LEVEL=${PARALLEL_LEVEL:-}" \
  -e CCACHE_DIR=/home/ci/.ccache -e CCACHE_BASEDIR=/workspace -e CCACHE_MAXSIZE=3G -e CCACHE_STATSLOG \
  -e CPM_SOURCE_CACHE=/home/ci/.cache/cpm \
  -e CMAKE_C_COMPILER_LAUNCHER=ccache -e CMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -e CMAKE_CUDA_COMPILER_LAUNCHER=ccache \
  --entrypoint /bin/bash "$JNI_IMAGE" -c '
    set -eo pipefail
    source build/env.sh
    # Preserve the ARM build policy across cache preparation and premerge builds.
    # GDS cuFile RDMA libraries and libcupti_static.a are unavailable on ARM64.
    if [[ "$(uname -m)" == aarch64 ]]; then
      export USE_GDS=OFF
      export BUILD_FAULTINJ=OFF
      export BUILD_PROFILER=OFF
    fi
    # Size compilation where it runs, not from the Docker client cgroup.
    # Keep 4 GiB per compiler and honor visible cgroup v2/v1 limits.
    cpu_limit=$(nproc)
    memory_kb=$(awk "/MemAvailable:/ {print \$2}" /proc/meminfo)
    [[ "$cpu_limit" =~ ^[1-9][0-9]*$ && "$memory_kb" =~ ^[0-9]+$ ]]
    if [[ -r /sys/fs/cgroup/cpu.max ]]; then
      read -r quota period < /sys/fs/cgroup/cpu.max
    elif [[ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]]; then
      quota=$(< /sys/fs/cgroup/cpu/cpu.cfs_quota_us)
      period=$(< /sys/fs/cgroup/cpu/cpu.cfs_period_us)
    fi
    if [[ "${quota:-}" =~ ^[0-9]+$ && "${period:-}" =~ ^[1-9][0-9]*$ ]]; then
      quota_cpus=$(( (quota + period - 1) / period ))
      if (( quota_cpus > 0 && quota_cpus < cpu_limit )); then cpu_limit=$quota_cpus; fi
    fi
    if [[ -r /sys/fs/cgroup/memory.max && -r /sys/fs/cgroup/memory.current ]]; then
      memory_limit=$(< /sys/fs/cgroup/memory.max)
      memory_used=$(< /sys/fs/cgroup/memory.current)
    elif [[ -r /sys/fs/cgroup/memory/memory.limit_in_bytes &&
            -r /sys/fs/cgroup/memory/memory.usage_in_bytes ]]; then
      memory_limit=$(< /sys/fs/cgroup/memory/memory.limit_in_bytes)
      memory_used=$(< /sys/fs/cgroup/memory/memory.usage_in_bytes)
    fi
    if [[ "${memory_limit:-}" =~ ^[0-9]+$ && "${memory_used:-}" =~ ^[0-9]+$ ]]; then
      remaining_kb=$(( memory_limit / 1024 - memory_used / 1024 ))
      if (( remaining_kb < memory_kb )); then memory_kb=$remaining_kb; fi
    fi
    memory_jobs=$(( memory_kb / 4194304 ))
    if (( memory_jobs < 1 )); then memory_jobs=1; fi
    parallel_level=${PARALLEL_LEVEL:-$cpu_limit}
    [[ "$parallel_level" =~ ^[1-9][0-9]*$ ]]
    if (( parallel_level > cpu_limit )); then parallel_level=$cpu_limit; fi
    if (( parallel_level > memory_jobs )); then parallel_level=$memory_jobs; fi
    echo "Build resources: requested=${PARALLEL_LEVEL:-auto} cpus=$cpu_limit available_memory_kib=$memory_kb parallel_level=$parallel_level"
    export PARALLEL_LEVEL=$parallel_level

    # Maven user properties must reach verify and every help:evaluate invocation.
    # MAVEN_OPTS system properties do not consistently override POM interpolation.
    mkdir -p .mvn
    printf "\n-Dcuda.version=%s\n" "$CUDA_VER" >> .mvn/maven.config
    if ! timeout -k 5s 10s ccache --zero-stats; then
      echo "::warning::Could not reset ccache statistics; continuing with existing counters."
    fi
    finish_container() {
      status=$?
      printf "total_seconds=%s\n" "$SECONDS" >> target/gha-timing.txt || :
      timeout -k 5s 10s ccache --show-stats > target/gha-ccache.log 2>&1 || :
      exit "$status"
    }
    trap finish_container EXIT

    # Best-effort identity/version diagnostics, not a new readiness gate.
    if [[ "$JNI_MODE" != cache ]]; then
      timeout -k 5s 10s nvidia-smi --query-gpu=name,uuid,driver_version --format=csv \
        > target/gha-gpu.txt 2>&1 || :
      cat target/gha-gpu.txt || :
    fi
    timeout -k 5s 10s nvcc --version || :
    if [[ "$JNI_MODE" != cpp-standalone ]]; then
      timeout -k 5s 10s java -version || :

      printf "Maven plugin warm-up\n" > target/gha-phase.txt || :
      echo "=== Warm Maven plugins ==="
      timeout -k 10s 5m ${sclCMD} "mvn -B -s $MVN_SETTINGS -Dmaven.wagon.http.retryHandler.count=3 \
        help:evaluate -Dexpression=project.build.finalName surefire:help jar:help" || {
        status=$?
        if [[ "$JNI_MODE" == cache ]]; then
          exit "$status"
        fi
        echo "::warning::Maven plugin warm-up failed (exit $status). The PR build will resolve missing dependencies."
      }
    fi

    if [[ "$JNI_MODE" == cache ]]; then
      printf "build-only cache preparation\n" > target/gha-phase.txt || :
      echo "=== JNI cache preparation (no tests) ==="
      git submodule update --init --recursive
      USE_GDS=${USE_GDS:-ON}
      BUILD_FAULTINJ=${BUILD_FAULTINJ:-ON}
      BUILD_PROFILER=${BUILD_PROFILER:-ON}
      if [[ "$CUDA_VER" == cuda13 ]]; then
        BUILD_FAULTINJ=OFF
        BUILD_PROFILER=OFF
      fi
      # Match premerge native/Java targets, but stop before process-test-classes
      # and test: those phases execute code that requires a GPU.
      ${sclCMD} "mvn -B -s $MVN_SETTINGS -Dmaven.wagon.http.retryHandler.count=3 test-compile \
        -DCPP_PARALLEL_LEVEL=$PARALLEL_LEVEL -Dlibcudf.build.configure=true \
        -DUSE_GDS=$USE_GDS -DBUILD_TESTS=ON -DBUILD_BENCHMARKS=ON \
        -DBUILD_FAULTINJ=$BUILD_FAULTINJ -DBUILD_PROFILER=$BUILD_PROFILER"
      printf "build_only_seconds=%s\n" "$SECONDS" > target/gha-timing.txt || :
    elif [[ "$JNI_MODE" == cpp-standalone ]]; then
      printf "standalone cpp/lib build and consumer tests\n" > target/gha-phase.txt || :
      echo "=== Standalone cpp/lib build and external consumer tests (JDK-masked) ==="
      ${sclCMD} "bash ci/test-standalone-cpp-lib.sh"
      printf "cpp_standalone_seconds=%s\n" "$SECONDS" > target/gha-timing.txt || :
    else
      printf "build and Java/native tests\n" > target/gha-phase.txt || :
      echo "=== JNI build and tests ==="
      ${sclCMD} "ci/premerge-build.sh"
      printf "build_and_tests_seconds=%s\n" "$SECONDS" > target/gha-timing.txt || :
      fuzz_start=$SECONDS
      printf "fuzz test\n" > target/gha-phase.txt || :
      echo "=== JNI fuzz test ==="
      bash ci/fuzz-test.sh
      printf "fuzz_seconds=%s\n" "$((SECONDS - fuzz_start))" >> target/gha-timing.txt || :
    fi
    printf "complete\n" > target/gha-phase.txt || :
  ' 2>&1 | python3 .github/scripts/gpu-ci/download-auth.py "$auth_dir/netrc" | tee target/gha-premerge.log
results=("${PIPESTATUS[@]}")
# Keep the real workload failure even if filtering or tee also failed.
if (( results[0] != 0 )); then exit "${results[0]}"; fi
if (( results[1] != 0 || results[2] != 0 )); then exit 1; fi
