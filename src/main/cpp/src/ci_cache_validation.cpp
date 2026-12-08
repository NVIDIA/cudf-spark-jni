/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifdef CI_EXPECT_COMPILE_FAILURE
#error "Intentional cache validation: compilation failed after one cacheable object"
#endif

int jni_pr_native_cache_validation_5621() { return 5621; }
