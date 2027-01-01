/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import java.nio.charset.StandardCharsets;

/**
 * CastException is an exception thrown by the JNI in the event of a casting error.
 */
public class CastException extends RuntimeException {
  private final int rowWithError;
  private final String stringWithError;
  private final boolean timeParserPolicyDisagreement;

  CastException(byte[] utf8StringWithError, int rowWithError,
      boolean timeParserPolicyDisagreement) {
    this(new String(utf8StringWithError, StandardCharsets.UTF_8), rowWithError,
        timeParserPolicyDisagreement);
  }

  CastException(String stringWithError, int rowWithError,
      boolean timeParserPolicyDisagreement) {
    super("Error casting data on row " + String.valueOf(rowWithError) + ": " + stringWithError);

    this.rowWithError = rowWithError;
    this.stringWithError = stringWithError;
    this.timeParserPolicyDisagreement = timeParserPolicyDisagreement;
  }

  public int getRowWithError() {
    return rowWithError;
  }

  public String getStringWithError() {
    return stringWithError;
  }

  /**
   * Whether the cast failed because CORRECTED rejected the input while LEGACY accepted it.
   * False does not rule out a disagreement for a row with a multi-byte character, which the
   * timestamp parser leaves to the caller.
   */
  public boolean isTimeParserPolicyDisagreement() {
    return timeParserPolicyDisagreement;
  }
}
