/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.nvidia.spark.rapids.jni;

import ai.rapids.cudf.ColumnVector;
import ai.rapids.cudf.ColumnView;
import ai.rapids.cudf.DType;
import ai.rapids.cudf.NativeDepsLoader;
import ai.rapids.cudf.Scalar;

/**
 * JNI entry points delegating directly to the standalone C++ native expression
 * interface ({@code spark_rapids_jni::expr::*}).
 */
public class NativeExpressions {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  public static ColumnVector multiply(ColumnView left, ColumnView right, boolean isAnsiMode,
      boolean isTryMode) {
    return new ColumnVector(multiply(
        left.getNativeView(), true, right.getNativeView(), true, isAnsiMode, isTryMode));
  }

  public static ColumnVector multiply(ColumnView left, Scalar right, boolean isAnsiMode,
      boolean isTryMode) {
    return new ColumnVector(multiply(
        left.getNativeView(), true, right.getScalarHandle(), false, isAnsiMode, isTryMode));
  }

  public static ColumnVector multiply(Scalar left, ColumnView right, boolean isAnsiMode,
      boolean isTryMode) {
    return new ColumnVector(multiply(
        left.getScalarHandle(), false, right.getNativeView(), true, isAnsiMode, isTryMode));
  }

  public static ColumnVector decimalMultiply(ColumnView lhs, int lhsPrecision,
      ColumnView rhs, int rhsPrecision, int outputPrecision, int outputScale,
      boolean failOnError, boolean castInterimResult) {
    return new ColumnVector(decimalMultiply(
        lhs.getNativeView(), lhsPrecision,
        rhs.getNativeView(), rhsPrecision,
        outputPrecision, outputScale, failOnError, castInterimResult));
  }

  public static ColumnVector round(ColumnView input, int decimalPlaces, RoundMode mode,
      DType outputType, boolean isAnsiMode) {
    return new ColumnVector(round(
        input.getNativeView(), decimalPlaces, mode.nativeId,
        outputType.getTypeId().getNativeId(), outputType.getScale(), isAnsiMode));
  }

  private static native long multiply(long leftHandle, boolean isLeftCv, long rightHandle,
      boolean isRightCv, boolean isAnsiMode, boolean isTryMode);

  private static native long decimalMultiply(long lhsHandle, int lhsPrecision,
      long rhsHandle, int rhsPrecision, int outputPrecision, int outputScale,
      boolean failOnError, boolean castInterimResult);

  private static native long round(long inputHandle, int decimalPlaces, int roundingMethod,
      int outDTypeId, int outScale, boolean isAnsiMode);
}
