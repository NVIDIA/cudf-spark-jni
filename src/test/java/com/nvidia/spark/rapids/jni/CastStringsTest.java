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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import org.junit.jupiter.api.Assertions;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.time.Instant;
import java.time.ZoneId;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeFormatterBuilder;
import java.time.format.ResolverStyle;
import java.time.temporal.ChronoField;
import java.time.DateTimeException;
import java.util.Locale;
import java.util.function.Function;

import org.junit.jupiter.api.Test;

import ai.rapids.cudf.AssertUtils;
import ai.rapids.cudf.CloseableArray;
import ai.rapids.cudf.ColumnVector;
import ai.rapids.cudf.ColumnView;
import ai.rapids.cudf.CudfException;
import ai.rapids.cudf.DType;
import ai.rapids.cudf.HostColumnVector;
import ai.rapids.cudf.Table;

public class CastStringsTest {
  private static String repeat(char value, int count) {
    char[] chars = new char[count];
    Arrays.fill(chars, value);
    return new String(chars);
  }

  @Test
  void castToIntegerTest() {
    Table.TestBuilder tb = new Table.TestBuilder();
    tb.column(3l, 9l, 4l, 2l, 20l, null, null, 1l);
    tb.column(5, 1, 0, 2, 7, null, null, 1);
    tb.column(new Byte[]{2, 3, 4, 5, 9, null, null, 1});
    try (Table expected = tb.build()) {
      Table.TestBuilder tb2 = new Table.TestBuilder();
      tb2.column(" 3", "9", "4", "2", "20.5", null, "7.6asd", "\u0000 \u001f1\u0014");
      tb2.column("5", "1  ", "0", "2", "7.1", null, "asdf", "\u0000 \u001f1\u0014");
      tb2.column("2", "3", " 4 ", "5", " 9.2 ", null, "7.8.3", "\u0000 \u001f1\u0014");

      List<ColumnVector> result = new ArrayList<>();
      try (Table origTable = tb2.build()) {
        for (int i = 0; i < origTable.getNumberOfColumns(); i++) {
          ColumnVector string_col = origTable.getColumn(i);
          result.add(CastStrings.toInteger(string_col, false,
              expected.getColumn(i).getType()));
        }
        try (Table result_tbl = new Table(
            result.toArray(new ColumnVector[result.size()]))) {
          AssertUtils.assertTablesAreEqual(expected, result_tbl);
        }
      } finally {
        result.forEach(ColumnVector::close);
      }
    }
  }

  @Test
  void castToIntegerNoStripTest() {
    Table.TestBuilder tb = new Table.TestBuilder();
    tb.column(null, 9l, 4l, 2l, 20l, null, null);
    tb.column(5, null, 0, 2, 7, null, null);
    tb.column(new Byte[]{2, 3, null, 5, null, null, null});
    try (Table expected = tb.build()) {
      Table.TestBuilder tb2 = new Table.TestBuilder();
      tb2.column(" 3", "9", "4", "2", "20.5", null, "7.6asd");
      tb2.column("5", "1 ", "0", "2", "7.1", null, "asdf");
      tb2.column("2", "3", " 4 ", "5.6", " 9.2 ", null, "7.8.3");

      List<ColumnVector> result = new ArrayList<>();
      try (Table origTable = tb2.build()) {
        for (int i = 0; i < origTable.getNumberOfColumns(); i++) {
          ColumnVector string_col = origTable.getColumn(i);
          result.add(CastStrings.toInteger(string_col, false, false,
              expected.getColumn(i).getType()));
        }
        try (Table result_tbl = new Table(
            result.toArray(new ColumnVector[result.size()]))) {
          AssertUtils.assertTablesAreEqual(expected, result_tbl);
        }
      } finally {
        result.forEach(ColumnVector::close);
      }
    }
  }

  @Test
  void castToIntegerAnsiTest() {
    Table.TestBuilder tb = new Table.TestBuilder();
    tb.column(3l, 9l, 4l, 2l, 20l);
    tb.column(5, 1, 0, 2, 7);
    tb.column(new Byte[]{2, 3, 4, 5, 9});
    try (Table expected = tb.build()) {
      Table.TestBuilder tb2 = new Table.TestBuilder();
      tb2.column("3", "9", "4", "2", "20");
      tb2.column("5", "1", "0", "2", "7");
      tb2.column("2", "3", "4", "5", "9");

      List<ColumnVector> result = new ArrayList<>();
      try (Table origTable = tb2.build()) {
        for (int i = 0; i < origTable.getNumberOfColumns(); i++) {
          ColumnVector string_col = origTable.getColumn(i);
          result.add(CastStrings.toInteger(string_col, true,
              expected.getColumn(i).getType()));
        }
        try (Table result_tbl = new Table(
            result.toArray(new ColumnVector[result.size()]))) {
          AssertUtils.assertTablesAreEqual(expected, result_tbl);
        }
      } finally {
        result.forEach(ColumnVector::close);
      }
      Table.TestBuilder fail = new Table.TestBuilder();
      fail.column("asdf", "9.0.2", "- 4e", "b2", "20-fe");

      try (Table failTable = fail.build();
           ColumnVector cv =
               CastStrings.toInteger(failTable.getColumn(0), true,
                   expected.getColumn(0).getType());) {
        fail("Should have thrown");
      } catch (CastException e) {
        assertEquals("asdf", e.getStringWithError());
        assertEquals(0, e.getRowWithError());
        assertFalse(e.isTimeParserPolicyDisagreement());
      }
    }
  }

  @Test
  void castToFloatsTrimTest() {
    Table.TestBuilder tb = new Table.TestBuilder();
    tb.column(1.1f, 1.2f, 1.3f, 1.4f, 1.5f, null, null);
    tb.column(1.1d, 1.2d, 1.3d, 1.4d, 1.5d, null, null);
    try (Table expected = tb.build()) {
      Table.TestBuilder tb2 = new Table.TestBuilder();
      tb2.column("1.1\u0000", "1.2\u0014", "1.3\u001f", 
          "\u0000\u00001.4\u0000", "1.5\u0000\u0020\u0000", "1.6\u009f", "1.7\u0021");
      tb2.column("1.1\u0000", "1.2\u0014", "1.3\u001f", 
          "\u0000\u00001.4\u0000", "1.5\u0000\u0020\u0000", "1.6\u009f", "1.7\u0021");

      List<ColumnVector> result = new ArrayList<>();
      try (Table origTable = tb2.build()) {
        for (int i = 0; i < origTable.getNumberOfColumns(); i++) {
          ColumnVector string_col = origTable.getColumn(i);
          result.add(CastStrings.toFloat(string_col, false, 
              expected.getColumn(i).getType()));
        }
        try (Table result_tbl = new Table(
            result.toArray(new ColumnVector[result.size()]))) {
          AssertUtils.assertTablesAreEqual(expected, result_tbl);
        }
      } finally {
        result.forEach(ColumnVector::close);
      }
    }
  }

  @Test
  void castToFloatNanTest(){
    Table.TestBuilder tb2 = new Table.TestBuilder();
    tb2.column("nan", "nan ", " nan ", "NAN", "nAn ", " NAn ", "Nan 0", "+naN", "-nAn");

    Table.TestBuilder tb = new Table.TestBuilder();
    tb.column(Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN, null, null, null);

    try (Table expected = tb.build()) {
      List<ColumnVector> result = new ArrayList<>();
      try (Table origTable = tb2.build()) {
        for (int i = 0; i < origTable.getNumberOfColumns(); i++) {
          ColumnVector string_col = origTable.getColumn(i);
          result.add(CastStrings.toFloat(string_col, false, expected.getColumn(i).getType()));
        }
        try (Table result_tbl = new Table(result.toArray(new ColumnVector[result.size()]))) {
          AssertUtils.assertTablesAreEqual(expected, result_tbl);
        }
      } finally {
        result.forEach(ColumnVector::close);
      }
    }
  }

  // Regression tests for https://github.com/NVIDIA/cudf-spark-jni/issues/5535.
  @Test
  void castSignedNaNMatchesSpark() {
    List<String> inputs = new ArrayList<>();
    for (String token : new String[] {"NaN", "+NaN", "-NaN", "nan", "naN", "nAn",
        "nAN", "Nan", "NAn", "NAN"}) {
      for (String prefix : new String[] {"", " ", "\t\r\n", "\u0000\u001f"}) {
        for (String suffix : new String[] {"", " ", "\t\r\n", "\u001f\u0000"}) {
          inputs.add(prefix + token + suffix);
        }
      }
      // Split the sign/token and trailing whitespace across 32-byte windows.
      for (int prefixLength : new int[] {27, 28, 29, 30, 31, 32, 33, 63, 64, 65}) {
        for (int suffixLength : new int[] {0, 1, 29, 30, 31, 32, 33, 64}) {
          inputs.add(repeat(' ', prefixLength) + token + repeat(' ', suffixLength));
        }
      }
      inputs.add(token + repeat(' ', 29));
      inputs.add(token + repeat(' ', 64));
    }
    inputs.add(null);
    for (boolean ansiMode : new boolean[] {false, true}) {
      for (DType outputType : new DType[] {DType.FLOAT32, DType.FLOAT64}) {
        try (ColumnVector in = ColumnVector.fromStrings(inputs.toArray(new String[0]));
             ColumnVector got = CastStrings.toFloat(in, ansiMode, outputType);
             HostColumnVector hostGot = got.copyToHost()) {
          for (int i = 0; i < inputs.size(); i++) {
            String input = inputs.get(i);
            if (input == null) {
              assertTrue(hostGot.isNull(i));
            } else {
              assertFalse(hostGot.isNull(i), "input=" + input + " type=" + outputType);
              // Spark first uses the JVM parser, then falls back to unsigned,
              // case-insensitive NaN. A NaN's sign/payload is not part of this contract.
              if (outputType == DType.FLOAT32) {
                assertTrue(Float.isNaN(hostGot.getFloat(i)), "input=" + input);
              } else {
                assertTrue(Double.isNaN(hostGot.getDouble(i)), "input=" + input);
              }
            }
          }
        }
      }
    }
  }

  @Test
  void castSignedNaNRejectsInvalidSpellings() {
    List<String> inputs = new ArrayList<>();
    for (String sign : new String[] {"+", "-"}) {
      for (String token : new String[] {"nan", "naN", "nAn", "nAN", "Nan", "NAn", "NAN",
          " NaN", "+NaN", "-NaN", "NaNf", "NaNF", "NaNd", "NaND", "NaNx"}) {
        inputs.add(sign + token);
        inputs.add(" \t" + sign + token + "\r\n");
        for (int prefixLength : new int[] {28, 29, 30, 31, 32, 33, 64}) {
          inputs.add(repeat(' ', prefixLength) + sign + token + repeat(' ', 33));
        }
      }
    }
    for (String input : inputs) {
      Assertions.assertThrows(NumberFormatException.class, () -> Double.parseDouble(input));
      Assertions.assertThrows(NumberFormatException.class, () -> Float.parseFloat(input));
      for (DType outputType : new DType[] {DType.FLOAT32, DType.FLOAT64}) {
        try (ColumnVector in = ColumnVector.fromStrings(input);
             ColumnVector got = CastStrings.toFloat(in, false, outputType);
             HostColumnVector hostGot = got.copyToHost()) {
          assertTrue(hostGot.isNull(0), "input=" + input + " type=" + outputType);
        }
        try (ColumnVector in = ColumnVector.fromStrings(input)) {
          Assertions.assertThrows(CastException.class, () -> {
            try (ColumnVector ignored = CastStrings.toFloat(in, true, outputType)) {
              // ANSI casts must reject signed noncanonical NaN and trailing garbage.
            }
          }, "input=" + input + " type=" + outputType);
        }
      }
    }
  }

  // Regression tests for https://github.com/NVIDIA/cudf-spark-jni/issues/5333.
  @Test
  void castInfAcrossParserWindowsMatchesSpark() {
    List<String> inputs = new ArrayList<>();
    List<Boolean> expectedPositive = new ArrayList<>();
    String[] tokens = new String[] {
      "inf", "Inf", "INF", "iNf", "+inf", "+Inf", "+INF",
      "infinity", "Infinity", "INFINITY", "InFiNiTy", "+infinity", "+Infinity", "+INFINITY",
      "-inf", "-Inf", "-INF", "-infinity", "-Infinity", "-INFINITY"
    };
    for (String token : tokens) {
      boolean isPositive = !token.startsWith("-");
      for (String prefix : new String[] {"", " ", "\t\r\n", "\u0000\u001f"}) {
        for (String suffix : new String[] {"", " ", "\t\r\n", "\u001f\u0000"}) {
          inputs.add(prefix + token + suffix);
          expectedPositive.add(isPositive);
        }
      }
      // Split sign, "inf", "inity", and trailing whitespace across 32-byte windows.
      for (int prefixLength : new int[] {23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 40, 63, 64, 65}) {
        for (int suffixLength : new int[] {0, 1, 29, 30, 31, 32, 33, 64}) {
          inputs.add(repeat(' ', prefixLength) + token + repeat(' ', suffixLength));
          expectedPositive.add(isPositive);
        }
      }
      inputs.add(token + repeat(' ', 29));
      expectedPositive.add(isPositive);
      inputs.add(token + repeat(' ', 64));
      expectedPositive.add(isPositive);
    }
    inputs.add(null);
    expectedPositive.add(null);

    for (boolean ansiMode : new boolean[] {false, true}) {
      for (DType outputType : new DType[] {DType.FLOAT32, DType.FLOAT64}) {
        try (ColumnVector in = ColumnVector.fromStrings(inputs.toArray(new String[0]));
             ColumnVector got = CastStrings.toFloat(in, ansiMode, outputType);
             HostColumnVector hostGot = got.copyToHost()) {
          for (int i = 0; i < inputs.size(); i++) {
            String input = inputs.get(i);
            if (input == null) {
              assertTrue(hostGot.isNull(i));
            } else {
              assertFalse(hostGot.isNull(i),
                  "input len=" + input.length() + " ansi=" + ansiMode + " type=" + outputType);
              boolean expectPos = expectedPositive.get(i);
              if (outputType == DType.FLOAT32) {
                float expected = expectPos ? Float.POSITIVE_INFINITY : Float.NEGATIVE_INFINITY;
                assertEquals(expected, hostGot.getFloat(i), "input=" + input);
              } else {
                double expected = expectPos ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY;
                assertEquals(expected, hostGot.getDouble(i), "input=" + input);
              }
            }
          }
        }
      }
    }
  }

  @Test
  void castInfAndLongNoDigitInputsRejectInvalidValues() {
    List<String> inputs = new ArrayList<>();
    String[] badInfTokens = new String[] {
      "infx", "infinityx", "INFINITY AND BEYOND", "+infy", "-infinityz",
      "inff", "infF", "infd", "infD", "infinityf", "infinityF", "infinityd", "infinityD",
      "infi", "infin", "infini", "infinit", "infinityy",
      "+ inf", "- infinity", "++inf", "--infinity", "naninf", "nan 123"
    };
    for (String bad : badInfTokens) {
      inputs.add(bad);
      inputs.add(" \t" + bad + "\r\n");
      for (int prefixLength : new int[] {24, 28, 29, 30, 31, 32, 40, 64}) {
        inputs.add(repeat(' ', prefixLength) + bad + repeat(' ', 33));
      }
    }
    // Long whitespace-only and no-digit strings spanning multiple 32-byte windows.
    for (int prefixLength : new int[] {0, 31, 32, 33, 40, 64}) {
      String pad = repeat(' ', prefixLength);
      inputs.add(pad);
      inputs.add(pad + "+");
      inputs.add(pad + "-");
      inputs.add(pad + "+ ");
      inputs.add(pad + ".");
      inputs.add(pad + "f");
      inputs.add(pad + "d");
      inputs.add(pad + "e5");
    }

    for (DType outputType : new DType[] {DType.FLOAT32, DType.FLOAT64}) {
      try (ColumnVector in = ColumnVector.fromStrings(inputs.toArray(new String[0]));
           ColumnVector got = CastStrings.toFloat(in, false, outputType);
           HostColumnVector hostGot = got.copyToHost()) {
        for (int i = 0; i < inputs.size(); i++) {
          assertTrue(hostGot.isNull(i),
              "expected null for len=" + inputs.get(i).length() + " input=[" + inputs.get(i) +
                  "] type=" + outputType);
        }
      }
      for (String input : inputs) {
        try (ColumnVector in = ColumnVector.fromStrings(input)) {
          CastException ex = Assertions.assertThrows(CastException.class, () -> {
            try (ColumnVector ignored = CastStrings.toFloat(in, true, outputType)) {
              // ANSI casts must reject invalid inf/no-digit strings.
            }
          }, "input=[" + input + "] type=" + outputType);
          assertEquals(0, ex.getRowWithError(), "input=[" + input + "]");
          assertEquals(input, ex.getStringWithError());
        }
      }
    }
  }

  @Test
  void castToFloatsInfTest(){
    // The test data: Table.TestBuilder object with a column containing the string "inf"
    Table.TestBuilder tb2 = new Table.TestBuilder();
    tb2.column("INFINITY ", "inf", "+inf ", " -INF  ", "INFINITY AND BEYOND", "INF");

    Table.TestBuilder tb = new Table.TestBuilder();
    tb.column(Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, null, Float.POSITIVE_INFINITY);

    try (Table expected = tb.build()) {
      List<ColumnVector> result = new ArrayList<>();
      try (Table origTable = tb2.build()) {
        for (int i = 0; i < origTable.getNumberOfColumns(); i++) {
          ColumnVector string_col = origTable.getColumn(i);
          result.add(CastStrings.toFloat(string_col, false, expected.getColumn(i).getType()));
        }
        System.out.println(result);
        try (Table result_tbl = new Table(result.toArray(new ColumnVector[result.size()]))) {
          AssertUtils.assertTablesAreEqual(expected, result_tbl);
        }
      } finally {
        result.forEach(ColumnVector::close);
      }
    }
  }

  // Regression test for https://github.com/NVIDIA/cudf-spark/issues/16892.
  @Test
  void castToFloatAnsiThrowsForEveryWarpRowAndReportsEarliest() {
    int numRows = 24; // 3 blocks of 8 warps (rows) per block
    for (DType outputType : new DType[] {DType.FLOAT32, DType.FLOAT64}) {
      for (int badRow = 0; badRow < numRows; badRow++) {
        String[] rows = new String[numRows];
        for (int i = 0; i < numRows; i++) {
          rows[i] = (i == badRow) ? "bad_" + i : i + ".5";
        }
        try (ColumnVector in = ColumnVector.fromStrings(rows)) {
          CastException ex = Assertions.assertThrows(CastException.class, () -> {
            try (ColumnVector ignored = CastStrings.toFloat(in, true, outputType)) {
              // ANSI cast must fail regardless of warp/block position.
            }
          }, "badRow=" + badRow + " type=" + outputType);
          assertEquals(badRow, ex.getRowWithError(), "type=" + outputType);
          assertEquals("bad_" + badRow, ex.getStringWithError());
        }
      }

      // Multiple invalid rows across warps/blocks must report the earliest failing row.
      String[] multiBad = new String[numRows];
      for (int i = 0; i < numRows; i++) {
        multiBad[i] = i + ".25";
      }
      multiBad[1] = "bad_1";
      multiBad[7] = "+nAn";
      multiBad[8] = "abc";
      multiBad[15] = ".";
      try (ColumnVector in = ColumnVector.fromStrings(multiBad)) {
        CastException ex = Assertions.assertThrows(CastException.class, () -> {
          try (ColumnVector ignored = CastStrings.toFloat(in, true, outputType)) {
            // Expected to throw on row 1, not row 8.
          }
        }, "multiBad type=" + outputType);
        assertEquals(1, ex.getRowWithError());
        assertEquals("bad_1", ex.getStringWithError());
      }

      // Zero-copy sliced input with non-zero offset must report the slice-relative failing row.
      try (ColumnVector full = ColumnVector.fromStrings(
               "outside_bad", "1.0", "bad_slice", "2.0", "outside_after");
           CloseableArray<ColumnView> views = CloseableArray.wrap(full.splitAsViews(1, 4))) {
        ColumnView sliced = views.get(1);
        assertEquals(3, sliced.getRowCount());
        CastException ex = Assertions.assertThrows(CastException.class, () -> {
          try (ColumnVector ignored = CastStrings.toFloat(sliced, true, outputType)) {
            // Expected to throw on slice-relative row 1.
          }
        }, "sliced type=" + outputType);
        assertEquals(1, ex.getRowWithError());
        assertEquals("bad_slice", ex.getStringWithError());
      }
    }
  }

  // Regression test for https://github.com/NVIDIA/cudf-spark/issues/10773.
  // Inputs whose decimal mantissa exceeds 2^53 used to lose 1 ULP because the
  // kernel cast the uint64 digits to double *before* applying the exp10 factor.
  // After the correctly-rounded fallback was added, the GPU result must match
  // Java's Double.parseDouble (which falls back to BigDecimal for these).
  //
  // Coverage groups (helper-triggered unless noted):
  //  - happy path: 17- to 19-digit mantissas across normal magnitudes (q <= 0)
  //  - positive-exponent (q > 0) path with digits > 2^53
  //  - the 2^53 trigger boundary (exactly at, one above)
  //  - mantissa rounding that rolls into the exponent
  //  - overflow to +/-infinity past Double.MAX_VALUE (caller's legacy path)
  //  - subnormal magnitudes (caller's legacy path)
  //  - signs
  //  - |q| > 19 fallback to the legacy path
  @Test
  void castToDoubleHighPrecisionTest() {
    // Helper-window inputs: digits > 2^53 AND |q| <= 19, plus the boundary
    // case where the mantissa rounding rolls into the exponent. These take
    // the new correctly-rounded fallback path and MUST match Double.parseDouble
    // bit-for-bit. A 1-ULP regression here means the helper is broken and
    // NVIDIA/cudf-spark#10773 has regressed.
    String[] helperInputs = new String[] {
        // --- happy path: helper, q <= 0 ---
        "1.7976931348623157",        // the literal that broke RapidsJsonSuite
        "9.9999999999999999",
        "1.0000000000000001",
        "1.0000000000000002",
        "3.1415926535897932",
        "2.7182818284590452",
        "2.2250738585072014",        // Double.MIN_NORMAL mantissa (no e-308 here)
        "1.234567890123456789",      // 19-digit mantissa
        "9.999999999999999999",
        "-1.7976931348623157",
        // --- helper q > 0 path: 17-digit mantissa with explicit positive
        // exponent. digits > 2^53 AND |exp_ten| <= 19, so helper_eligible
        // is true and exp_ten is positive, exercising the
        // `quotient128 = digits * 10^q` branch inside the helper.
        "9007199254740993e10",
        "12345678901234567e7",
        "-9007199254740993e15",
        // --- helper |q| = 19 boundary: exact upper edge of the eligibility
        // window (`cuda::std::abs(exp_ten) <= 19`). Tests both signs so a
        // mutation from `<= 19` to `< 19` in the gate trips this case.
        "9007199254740993e19",
        "9007199254740993e-19",
        // --- 2^53 + 1 trigger boundary: first input the helper handles ---
        "9007199254740993",
        // digits = 2^53 + 1 with q < 0 and >16 sig figs
        "9.007199254740993",
        // --- tie-to-even rounds UP via the (mantissa & 1ULL) arm:
        // round_bit=1, sticky=0, mantissa odd → `mantissa & 1ULL` adds 1.
        // 9007199254740995 (2^53 + 3): shift=1, mantissa=4503599627370497
        // (odd), round_bit=1, sticky=0 → rounds to 9007199254740996.0,
        // matching Double.parseDouble's correctly-rounded result. Without
        // this case the `mantissa & 1ULL` arm of the round-up condition is
        // dead under the existing inputs.
        "9007199254740995",
        // --- mantissa rounding rolls into the exponent ---
        // After rounding, the 53-bit mantissa hits 2^53 and the helper
        // increments unbiased_exp.
        "9999999999999999.5"         // rounds to 1e16
    };
    // Legacy-path inputs: take the pre-existing `static_cast<double>(digits)
    // * exp10(exp_ten)` path. This path is NOT correctly-rounded in general --
    // GPU's exp10 may differ from Java's BigDecimal-based parser by up to a
    // few ULP, and codegen across SM archs is sensitive enough that an input
    // that lands bit-exact on one GPU can be 1-ULP off on another. Examples
    // observed in CI: "9.99e25" returns 4995803332451764961 on Blossom CUDA12
    // /CUDA13 GPUs (vs Java's 4995803332451764962). Assert a 1-ULP tolerance
    // instead of bit-exact so the regression test still trips real breakage
    // (helper window) without false-positiving on the documented legacy
    // imprecision.
    String[] legacyInputs = new String[] {
        // digits = 2^53 exactly: helper NOT triggered (need strictly greater).
        // 2^53 is exactly representable as a double, so the legacy path
        // returns the correct value.
        "9007199254740992",
        // --- overflow to +/-infinity past Double.MAX_VALUE ---
        "1.8e308",                   // > Double.MAX_VALUE
        "-1.8e308",                  // negative infinity
        // --- subnormal magnitudes ---
        "5e-324",                    // Double.MIN_VALUE (smallest subnormal)
        "1.5e-310",                  // mid-subnormal range
        // --- |q| > 19 fallback to legacy ---
        "1e20",
        "1e-100",
        "9.99e25",
        "12345678901234567e21",      // q = +21, large magnitude
        "12345678901234567e-23",     // q = -23, tiny magnitude
        "99999999999999999e30"       // q = +30, near overflow-to-infinity
    };

    // Helper window: bit-exact match required.
    try (ColumnVector in = ColumnVector.fromStrings(helperInputs);
         ColumnVector got = CastStrings.toFloat(in, false, DType.FLOAT64);
         HostColumnVector hostGot = got.copyToHost()) {
      for (int i = 0; i < helperInputs.length; i++) {
        double expected = Double.parseDouble(helperInputs[i]);
        double actual = hostGot.getDouble(i);
        assertEquals(Double.doubleToLongBits(expected),
                     Double.doubleToLongBits(actual),
                     "helper row " + i + " input=" + helperInputs[i] +
                     " expected=" + expected + " actual=" + actual);
      }
    }

    // Legacy path: allow 1-ULP slack. Infinities and zero subnormals are still
    // compared bit-exact via Double.doubleToLongBits since their ULP is
    // ill-defined.
    try (ColumnVector in = ColumnVector.fromStrings(legacyInputs);
         ColumnVector got = CastStrings.toFloat(in, false, DType.FLOAT64);
         HostColumnVector hostGot = got.copyToHost()) {
      for (int i = 0; i < legacyInputs.length; i++) {
        double expected = Double.parseDouble(legacyInputs[i]);
        double actual = hostGot.getDouble(i);
        if (Double.isInfinite(expected) || expected == 0.0) {
          assertEquals(Double.doubleToLongBits(expected),
                       Double.doubleToLongBits(actual),
                       "legacy row " + i + " input=" + legacyInputs[i] +
                       " expected=" + expected + " actual=" + actual);
        } else {
          long expectedBits = Double.doubleToLongBits(expected);
          long actualBits = Double.doubleToLongBits(actual);
          long ulpDiff = Math.abs(expectedBits - actualBits);
          assertTrue(ulpDiff <= 1,
                     "legacy row " + i + " input=" + legacyInputs[i] +
                     " expected=" + expected + " actual=" + actual +
                     " ulpDiff=" + ulpDiff);
        }
      }
    }
  }

  // Regression test for https://github.com/NVIDIA/cudf-spark-jni/issues/5534.
  @Test
  void castZeroWithFloatSuffixMatchesSpark() {
    List<String> inputs = new ArrayList<>();
    for (String sign : new String[] {"", "+", "-"}) {
      for (String zero : new String[] {"0", "0.0", ".0", "0.", "000.000",
          "0e0", "0e+99999", "0e-99999", repeat('0', 31), repeat('0', 32),
          "0e" + repeat('0', 29), "0e" + repeat('0', 30)}) {
        for (String suffix : new String[] {"", "f", "F", "d", "D"}) {
          inputs.add(sign + zero + suffix);
          inputs.add(" \t" + sign + zero + suffix + "\r\n");
        }
      }
    }
    // Controls from the original Spark reproduction and incoming null propagation.
    inputs.add("-1.0D");
    inputs.add(null);
    for (boolean ansiMode : new boolean[] {false, true}) {
      for (DType outputType : new DType[] {DType.FLOAT32, DType.FLOAT64}) {
        try (ColumnVector in = ColumnVector.fromStrings(inputs.toArray(new String[0]));
             ColumnVector got = CastStrings.toFloat(in, ansiMode, outputType);
             HostColumnVector hostGot = got.copyToHost()) {
          for (int i = 0; i < inputs.size(); i++) {
            String input = inputs.get(i);
            if (input == null) {
              assertTrue(hostGot.isNull(i));
              continue;
            }
            assertFalse(hostGot.isNull(i), "input=" + input + " type=" + outputType);
            // Raw bits distinguish positive and negative zero.
            if (outputType == DType.FLOAT32) {
              assertEquals(Float.floatToRawIntBits(Float.parseFloat(input)),
                  Float.floatToRawIntBits(hostGot.getFloat(i)), "input=" + input);
            } else {
              assertEquals(Double.doubleToRawLongBits(Double.parseDouble(input)),
                  Double.doubleToRawLongBits(hostGot.getDouble(i)), "input=" + input);
            }
          }
        }
      }
    }
  }

  @Test
  void castZeroRejectsInvalidFloatSuffix() {
    String[] inputs = {"0DD", "-0.0ff", "0dF", "0fD", "0 D", "0.0 f", "0Dtail",
        "-0e0FX", "0e", "0e+", "0e-D", repeat('0', 31) + "DX",
        repeat('0', 32) + "fX", "0e" + repeat('0', 29) + "dX"};
    for (String input : inputs) {
      Assertions.assertThrows(NumberFormatException.class, () -> Double.parseDouble(input));
      Assertions.assertThrows(NumberFormatException.class, () -> Float.parseFloat(input));
      for (DType outputType : new DType[] {DType.FLOAT32, DType.FLOAT64}) {
        try (ColumnVector in = ColumnVector.fromStrings(input);
             ColumnVector got = CastStrings.toFloat(in, false, outputType);
             HostColumnVector hostGot = got.copyToHost()) {
          assertTrue(hostGot.isNull(0), "input=" + input + " type=" + outputType);
        }
        try (ColumnVector in = ColumnVector.fromStrings(input)) {
          Assertions.assertThrows(CastException.class, () -> {
            try (ColumnVector ignored = CastStrings.toFloat(in, true, outputType)) {
              // ANSI casts must reject invalid suffixes.
            }
          }, "input=" + input + " type=" + outputType);
        }
      }
    }
  }

  // Regression test for https://github.com/NVIDIA/cudf-spark/issues/16466.
  @Test
  void castToFloatsExtremeExponentTest() {
    String cancellingExponent = "1" + repeat('0', 10000) + "e-10000";
    String invalidBoundarySuffix = "1e" + repeat('0', 29) + "fX";
    String invalidNonExponentBoundarySuffix = "1" + repeat('0', 30) + "fX";
    String saturatedExponentWithGarbage = "1e" + repeat('9', 64) + "X";
    // Place E immediately before and at the end of a 32-character parser window.
    String fastBoundaryMantissa = repeat('0', 29) + "1";
    String slowBoundaryMantissa = repeat('0', 30) + "1";
    // Exercise the complete-in-window fast path and arbitrary-length slow path boundary.
    String fastExponent = repeat('0', 17) + "1";
    String slowExponent = repeat('0', 18) + "1";
    String[] inputs = new String[] {
        "-630111.628E-58858",
        "630111.628E58858",
        "-1E5000",
        "1E5000",
        "-1E-5000",
        "1E-5000",
        "1e" + fastExponent,
        "1e" + slowExponent,
        "1e00000000000000000000000000000000000000001",
        "-1e-00000000000000000000000000000000000000001",
        "123456789012345678901234567890E-58858",
        "1234567890123456789012345678901E-58858",
        "1e99999999999999999999999999999999" +
            "999999999999999999999999999999999999",
        "-1e-99999999999999999999999999999999" +
            "999999999999999999999999999999999999",
        "-9007199254740993e-99999999999999999999999999999999" +
            "999999999999999999999999999999999999",
        cancellingExponent,
        fastBoundaryMantissa + "E2",
        slowBoundaryMantissa + "E2",
        fastBoundaryMantissa + "E-2",
        slowBoundaryMantissa + "E-2",
        "1e" + repeat('0', 29) + "f",
        "1e" + repeat('0', 29) + "d ",
        // Check the exact boundary of the early signed-zero shortcut.
        "9999999999999999999e-342",
        "-9999999999999999999e-342",
        "9999999999999999999e-343",
        "-9999999999999999999e-343",
        "0e99999",
        "-0e99999"
    };

    for (boolean ansiMode : new boolean[] {false, true}) {
      try (ColumnVector in = ColumnVector.fromStrings(inputs);
           ColumnVector got = CastStrings.toFloat(in, ansiMode, DType.FLOAT32);
           HostColumnVector hostGot = got.copyToHost()) {
        for (int i = 0; i < inputs.length; i++) {
          assertFalse(hostGot.isNull(i), "float row " + i + " input=" + inputs[i]);
          float expected = Float.parseFloat(inputs[i]);
          float actual = hostGot.getFloat(i);
          assertEquals(Float.floatToRawIntBits(expected),
              Float.floatToRawIntBits(actual), "float row " + i + " input=" + inputs[i]);
        }
      }

      try (ColumnVector in = ColumnVector.fromStrings(inputs);
           ColumnVector got = CastStrings.toFloat(in, ansiMode, DType.FLOAT64);
           HostColumnVector hostGot = got.copyToHost()) {
        for (int i = 0; i < inputs.length; i++) {
          assertFalse(hostGot.isNull(i), "double row " + i + " input=" + inputs[i]);
          double expected = Double.parseDouble(inputs[i]);
          double actual = hostGot.getDouble(i);
          assertEquals(Double.doubleToRawLongBits(expected),
              Double.doubleToRawLongBits(actual), "double row " + i + " input=" + inputs[i]);
        }
      }
    }

    String[] invalidInputs = new String[] {
        invalidBoundarySuffix,
        invalidNonExponentBoundarySuffix,
        "1e",
        "1e+",
        "1e-",
        repeat('0', 30) + "1E",
        repeat('0', 29) + "1E-",
        saturatedExponentWithGarbage
    };
    for (String invalidInput : invalidInputs) {
      for (DType outputType : new DType[] {DType.FLOAT32, DType.FLOAT64}) {
        try (ColumnVector in = ColumnVector.fromStrings(invalidInput);
             ColumnVector got = CastStrings.toFloat(in, false, outputType);
             HostColumnVector hostGot = got.copyToHost()) {
          assertTrue(hostGot.isNull(0),
              "invalid input must be rejected for " + outputType + ": " + invalidInput);
        }
        try (ColumnVector in = ColumnVector.fromStrings(invalidInput)) {
          Assertions.assertThrows(CastException.class, () -> {
            try (ColumnVector ignored = CastStrings.toFloat(in, true, outputType)) {
              // The ANSI cast must throw before returning a column.
            }
          });
        }
      }
    }
  }

  @Test
  void castToDecimalTest() {
    Table.TestBuilder tb = new Table.TestBuilder();
    tb.decimal32Column(0,3, 9, 4, 2, 21, null, null, 1);
    tb.decimal64Column(0, 5l, 1l, 0l, 2l, 7l, null, null, 1l);
    tb.decimal32Column(-1, 20, 30, 40, 51, 92, null, null, 10);
    try (Table expected = tb.build()) {
      int[] desiredPrecision = new int[]{2, 10, 3};
      int[] desiredScale = new int[]{0, 0, -1};

      Table.TestBuilder tb2 = new Table.TestBuilder();
      tb2.column(" 3", "9", "4", "2", "20.5", null, "7.6asd", "\u0000 \u001f1\u0014");
      tb2.column("5", "1 ", "0", "2", "7.1", null, "asdf", "\u0000 \u001f1\u0014");
      tb2.column("2", "3", " 4 ", "5.07", "9.23", null, "7.8.3", "\u0000 \u001f1\u0014");

      List<ColumnVector> result = new ArrayList<>();
      try (Table origTable = tb2.build()) {
        for (int i = 0; i < origTable.getNumberOfColumns(); i++) {
          ColumnVector string_col = origTable.getColumn(i);
          result.add(CastStrings.toDecimal(string_col, false,
              desiredPrecision[i], desiredScale[i]));
        }
        try (Table result_tbl = new Table(
            result.toArray(new ColumnVector[result.size()]))) {
          AssertUtils.assertTablesAreEqual(expected, result_tbl);
        }
      } finally {
        result.forEach(ColumnVector::close);
      }
    }
  }

  @Test
  void castDecimalRejectsInvalidExtremeExponentAndDigitlessMantissa() {
    try (ColumnVector input = ColumnVector.fromStrings(
             "0E2147483648", "0E-2147483648", "0.0E-2147483647",
             "0E ", "0E+ ", "0E- ", ".", "e", "E2");
         ColumnVector actual = CastStrings.toDecimal(input, false, 10, 0)) {
      assertEquals(input.getRowCount(), actual.getNullCount());
    }
  }

  @Test
  void castZeroWithExtremeExponentMatchesSpark() {
    try (ColumnVector input = ColumnVector.fromStrings(
             "0.0E57", "0E2147483646", "0E2147483647");
         ColumnVector actual = CastStrings.toDecimal(input, false, 10, 0);
         ColumnVector expected = ColumnVector.decimalFromBoxedLongs(0, 0L, 0L, 0L)) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }
  }

  @Test
  void castToDecimalNoStripTest() {
    Table.TestBuilder tb = new Table.TestBuilder();
    tb.decimal32Column(0, null, 9, 4, 2, 21, null, null);
    tb.decimal64Column(0, 5l, null, 0l, 2l, 7l, null, null);
    tb.decimal32Column(-1, 20, 30, null, 51, 92, null, null);
    try (Table expected = tb.build()) {
      int[] desiredPrecision = new int[]{2, 10, 3};
      int[] desiredScale = new int[]{0, 0, -1};

      Table.TestBuilder tb2 = new Table.TestBuilder();
      tb2.column(" 3", "9", "4", "2", "20.5", null, "7.6asd");
      tb2.column("5", "1 ", "0", "2", "7.1", null, "asdf");
      tb2.column("2", "3", " 4 ", "5.07", "9.23", null, "7.8.3");

      List<ColumnVector> result = new ArrayList<>();
      try (Table origTable = tb2.build()) {
        for (int i = 0; i < origTable.getNumberOfColumns(); i++) {
          ColumnVector string_col = origTable.getColumn(i);
          result.add(CastStrings.toDecimal(string_col, false, false,
              desiredPrecision[i], desiredScale[i]));
        }
        try (Table result_tbl = new Table(
            result.toArray(new ColumnVector[result.size()]))) {
          AssertUtils.assertTablesAreEqual(expected, result_tbl);
        }
      } finally {
        result.forEach(ColumnVector::close);
      }
    }
  }

  @Test
  void castFromLongToBinaryStringTest() {
    try (ColumnVector v0 = ColumnVector.fromBoxedLongs(null, 0L, 1L, 10L, -1L, Long.MAX_VALUE, Long.MIN_VALUE);
         ColumnVector result = CastStrings.fromLongToBinary(v0);
         ColumnVector expected = ColumnVector.fromStrings(null, "0", "1", "1010",
         "1111111111111111111111111111111111111111111111111111111111111111",
         "111111111111111111111111111111111111111111111111111111111111111",
         "1000000000000000000000000000000000000000000000000000000000000000")) {
          AssertUtils.assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void castFromFloatToJsonStringTest() {
    try (ColumnVector input = ColumnVector.fromBoxedFloats(100.0f, -4.0f, Float.NaN,
             Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, -0.0f, null);
         ColumnVector result = CastStrings.fromFloat(input, true);
         ColumnVector expected = ColumnVector.fromStrings("100.0", "-4.0", "\"NaN\"",
             "\"Infinity\"", "\"-Infinity\"", "-0.0", null)) {
      AssertUtils.assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void castFromDoubleToJsonStringTest() {
    try (ColumnVector input = ColumnVector.fromBoxedDoubles(100.0, -4.0, Double.NaN,
             Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, -0.0, null);
         ColumnVector result = CastStrings.fromFloat(input, true);
         ColumnVector expected = ColumnVector.fromStrings("100.0", "-4.0", "\"NaN\"",
             "\"Infinity\"", "\"-Infinity\"", "-0.0", null)) {
      AssertUtils.assertColumnsAreEqual(expected, result);
    }
  }

  private void convTestInternal(Table input, Table expected, int fromBase) {
    try(
      ColumnVector intCol = CastStrings.toIntegersWithBase(input.getColumn(0), fromBase, false,
        DType.UINT64);
      ColumnVector decStrCol = CastStrings.fromIntegersWithBase(intCol, 10);
      ColumnVector hexStrCol = CastStrings.fromIntegersWithBase(intCol, 16);
    ) {
      AssertUtils.assertColumnsAreEqual(expected.getColumn(0), decStrCol, "decStrCol");
      AssertUtils.assertColumnsAreEqual(expected.getColumn(1), hexStrCol, "hexStrCol");
    }
  }

  @Test
  void  baseDec2HexTestNoNulls() {
    try (
      Table input = new Table.TestBuilder().column(
        "510",
        "00510",
        "00-510"
      ).build();

      Table expected = new Table.TestBuilder().column(
        "510",
        "510",
        "0"
      ).column(
        "1FE",
        "1FE",
        "0"
      ).build()
    )
    {
      convTestInternal(input, expected, 10);
    }
  }

  @Test
  void  baseDec2HexTestMixed() {
    try (
      Table input = new Table.TestBuilder().column(
        null,
        " ",
        "junk-510junk510",
        "--510",
        "   -510junk510",
        "  510junk510",
        "510",
        "00510",
        "00-510"
      ).build();

      Table expected = new Table.TestBuilder().column(
        null,
        null,
        "0",
        "0",
        "18446744073709551106",
        "510",
        "510",
        "510",
        "0"
      ).column(
        null,
        null,
        "0",
        "0",
        "FFFFFFFFFFFFFE02",
        "1FE",
        "1FE",
        "1FE",
        "0"
      ).build()
    )
    {
      convTestInternal(input, expected, 10);
    }
  }

  @Test
  void baseHex2DecTest() {
    try(
      Table input = new Table.TestBuilder().column(
        null,
        "junk",
        "0",
        "f",
        "junk-5Ajunk5A",
        "--5A",
        "   -5Ajunk5A",
        "  5Ajunk5A",
        "5a",
        "05a",
        "005a",
        "00-5a",
        "NzGGImWNRh"
      ).build();

      Table expected = new Table.TestBuilder().column(
        null,
        "0",
        "0",
        "15",
        "0",
        "0",
        "18446744073709551526",
        "90",
        "90",
        "90",
        "90",
        "0",
        "0"
      ).column(
        null,
        "0",
        "0",
        "F",
        "0",
        "0",
        "FFFFFFFFFFFFFFA6",
        "5A",
        "5A",
        "5A",
        "5A",
        "0",
        "0"
      ).build();
    )
    {
      convTestInternal(input, expected, 16);
    }
  }

  @Test
  void bytesToHexStringTest() {
    try (
      ColumnVector input = ColumnVector.fromStrings("AB", "", "Spark", null, "\0\1\u00FF");
      ColumnVector expected = ColumnVector.fromStrings("4142", "", "537061726B", null, "0001C3BF");
      ColumnVector result = CastStrings.bytesToHex(input)
    ) {
      AssertUtils.assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void bytesToHexBinaryTest() {
    try (
      ColumnVector input = ColumnVector.fromLists(
        new HostColumnVector.ListType(true, new HostColumnVector.BasicType(true, DType.UINT8)),
        Arrays.asList((byte)0x41, (byte)0x42),
        Arrays.asList((byte)0x00, (byte)0xFF),
        null,
        Arrays.asList()
      );
      ColumnVector expected = ColumnVector.fromStrings("4142", "00FF", null, "");
      ColumnVector result = CastStrings.bytesToHex(input)
    ) {
      AssertUtils.assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void hexToBytesTest() {
    try (
      ColumnVector input = ColumnVector.fromStrings("4142", "aF", "F", "ABC", "", "GG",
          "0xFF", null, "00FF", "001122334455667788");
      ColumnVector expected = ColumnVector.fromLists(
        new HostColumnVector.ListType(true, new HostColumnVector.BasicType(true, DType.UINT8)),
        Arrays.asList((byte) 0x41, (byte) 0x42),
        Arrays.asList((byte) 0xAF),
        Arrays.asList((byte) 0x0F),
        Arrays.asList((byte) 0x0A, (byte) 0xBC),
        Arrays.asList(),
        null,
        null,
        null,
        Arrays.asList((byte) 0x00, (byte) 0xFF),
        Arrays.asList((byte) 0x00, (byte) 0x11, (byte) 0x22, (byte) 0x33,
            (byte) 0x44, (byte) 0x55, (byte) 0x66, (byte) 0x77, (byte) 0x88));
      ColumnVector result = CastStrings.hexToBytes(input)
    ) {
      AssertUtils.assertColumnsAreEqual(expected, result);
    }
  }

  /**
   * Mock timezone info for testing.
   */
  private ColumnVector getTimezoneInfoMock() {
    HostColumnVector.DataType type = new HostColumnVector.StructType(false,
        new HostColumnVector.BasicType(false, DType.STRING),
        new HostColumnVector.BasicType(false, DType.INT32),
        new HostColumnVector.BasicType(false, DType.BOOL8));
    ArrayList<HostColumnVector.StructData> data = new ArrayList<>();
    // Only test 3 timezones: CTT, JST, PST
    data.add(new HostColumnVector.StructData("CTT", 0, false));
    data.add(new HostColumnVector.StructData("JST", 1, false));
    data.add(new HostColumnVector.StructData("PST", 2, true));
    try(HostColumnVector hcv = HostColumnVector.fromStructs(type, data)) {
      return hcv.copyToDevice();
    }
  }

  private static final Version SPARK_320_VERSION =
      new Version(SparkPlatformType.VANILLA_SPARK, 3, 2, 0);
  private static final Version SPARK_330_VERSION =
      new Version(SparkPlatformType.VANILLA_SPARK, 3, 3, 0);

  @Test
  void castStringToTimestampFirstPhaseJustTimeTest() {
    GpuTimeZoneDB.cacheDatabase();
    long defaultEpochDay = 1;
    long secondsOfEpochDay = defaultEpochDay * 24 * 60 * 60;
    List<List<Object>> list = new ArrayList<>();
    // Row is: input, return type, UTC seconds, UTC microseconds, tz type, offset, is DST, tz
    // index
    // Intermediate result:
    // - Return type: 0 success, 1 invalid, 2 unsupported
    // - UTC timestamp: seconds
    // - UTC timestamp: microseconds
    // - TZ type: 0 not specified 1 fixed, 2 other, 3 invalid
    // - TZ offset: record offset in seconds when tz type is fixed
    // - TZ is DST: 0 no, 1 yes
    // - TZ index: 0 CTT, 1 JST, 2 PST

    // valid time
    list.add(Arrays.asList("T00", 0, 0L + secondsOfEpochDay, 0, 2, 0, 1));
    list.add(Arrays.asList(" T1:2", 0, 3720L + secondsOfEpochDay, 0, 2, 0, 1));
    list.add(Arrays.asList("T01:2", 0, 3720L + secondsOfEpochDay, 0, 2, 0, 1));
    list.add(Arrays.asList("T1:02", 0, 3720L + secondsOfEpochDay, 0, 2, 0, 1));
    list.add(Arrays.asList(" T01:02", 0, 3720L + secondsOfEpochDay, 0, 2, 0, 1));
    list.add(Arrays.asList("T01:02:03", 0, 3723L + secondsOfEpochDay, 0, 2, 0, 1));
    list.add(Arrays.asList(" T1:2:3", 0, 3723L + secondsOfEpochDay, 0, 2, 0, 1));
    list.add(Arrays.asList("T01:02:03", 0, 3723L + secondsOfEpochDay, 0, 2, 0, 1));
    list.add(Arrays.asList(" \r\n\tT23:17:50 \r\n\t", 0, 83870L + secondsOfEpochDay, 0, 2, 0, 1));

    // valid time: begin with not T
    list.add(Arrays.asList("01:2", 0, 3720L + secondsOfEpochDay, 0, 2, 0, 1));
    list.add(Arrays.asList("1:2", 0, 3720L + secondsOfEpochDay, 0, 2, 0, 1));
    list.add(Arrays.asList("01:2:3", 0, 3723L + secondsOfEpochDay, 0, 2, 0, 1));
    list.add(Arrays.asList("1:2:3", 0, 3723L + secondsOfEpochDay, 0, 2, 0, 1));

    // invalid time
    list.add(Arrays.asList("Tx", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("T00x", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("T00:", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("T00:x", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("T000:00", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("T00:022", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("T00:02:", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("T00:02:x", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("T00:02:003", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("T123", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("T12345", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("T00:02:003", 1, 0L, 0, 0, 0, -1));

    // invalid time: time leading by sign
    list.add(Arrays.asList("+00:00:00", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("-00:00:00", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("+T00:00:00", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("-T00:00:00", 1, 0L, 0, 0, 0, -1));

    List<String> input = new ArrayList<>(list.size());
    List<Byte> expected_return_type = new ArrayList<>(list.size());
    List<Long> expected_utc_seconds = new ArrayList<>(list.size());
    List<Integer> expected_utc_microseconds = new ArrayList<>(list.size());
    List<Byte> expected_tz_type = new ArrayList<>(list.size());
    List<Integer> expected_tz_offset = new ArrayList<>(list.size());
    List<Integer> expected_tz_index = new ArrayList<>(list.size());

    for (List<Object> row : list) {
      input.add(row.get(0).toString());
      expected_return_type.add(Byte.parseByte(row.get(1).toString()));
      expected_utc_seconds.add(Long.parseLong(row.get(2).toString()));
      expected_utc_microseconds.add(Integer.parseInt(row.get(3).toString()));
      expected_tz_type.add(Byte.parseByte(row.get(4).toString()));
      expected_tz_offset.add(Integer.parseInt(row.get(5).toString()));
      expected_tz_index.add(Integer.parseInt(row.get(6).toString()));
    }

    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        ColumnVector tzInfo = getTimezoneInfoMock(); // mock timezone info
        Table transitions = GpuTimeZoneDB.getTimezoneInfo();
        ColumnVector result = CastStrings.parseTimestampStrings(
            inputCv,
            1,
            defaultEpochDay,
            tzInfo,
            transitions,
            SPARK_330_VERSION);
        ColumnVector expectedReturnType = ColumnVector
            .fromBoxedUnsignedBytes(expected_return_type.toArray(new Byte[0]));
        ColumnVector expectedUtcTs = ColumnVector.fromBoxedLongs(expected_utc_seconds.toArray(new Long[0]));
        ColumnVector expectedUtcTsMicro = ColumnVector.fromBoxedInts(expected_utc_microseconds.toArray(new Integer[0]));
        ColumnVector expectedTzType = ColumnVector.fromBoxedUnsignedBytes(expected_tz_type.toArray(new Byte[0]));
        ColumnVector expectedTzOffset = ColumnVector.fromBoxedInts(expected_tz_offset.toArray(new Integer[0]));
        ColumnVector expectedTzIndex = ColumnVector.fromBoxedInts(expected_tz_index.toArray(new Integer[0]))) {
      AssertUtils.assertColumnsAreEqual(expectedReturnType, result.getChildColumnView(0));
      AssertUtils.assertColumnsAreEqual(expectedUtcTs, result.getChildColumnView(1));
      AssertUtils.assertColumnsAreEqual(expectedUtcTsMicro, result.getChildColumnView(2));
      AssertUtils.assertColumnsAreEqual(expectedTzType, result.getChildColumnView(3));
      AssertUtils.assertColumnsAreEqual(expectedTzOffset, result.getChildColumnView(4));
      AssertUtils.assertColumnsAreEqual(expectedTzIndex, result.getChildColumnView(5));
    }
  }

  /**
   * Test just time, specify fixed timezone.
   * Note: this test case is sensitive to the execution time,
   * because the current date at the execution time in the specified timezone may
   * be today,
   * tomorrow or yesterday compared to the UTC date.
   */
  @Test
  void castStringToTimestampJustTimeWithFixedTzTest() {
    GpuTimeZoneDB.cacheDatabase();
    GpuTimeZoneDB.verifyDatabaseCached();

    ZoneId eightHours = ZoneId.of("+08:00");
    Instant now = Instant.now();
    long expectedSeconds1 = now.getEpochSecond() - now.getEpochSecond() % (24 * 60 * 60);
    long expectedTs1 = expectedSeconds1 * 1000000L;

    LocalDateTime ldt = now.atZone(eightHours).toLocalDateTime();
    // 5 minutes later, assume the execution time is within 5 minutes
    LocalDateTime fiveMinutesLater = now.plusSeconds(5 * 60).atZone(eightHours).toLocalDateTime();
    if (ldt.getDayOfMonth() != fiveMinutesLater.getDayOfMonth()) {
      // 5 minutes later is another day, skip this test case
      // the expected ts is from Java code, the actual ts is from Kernel code
      // both are based on the current date, so the current dates may be different
      return;
    }

    // calcute the expected UTC seconds
    LocalDateTime ldtAtMidNight = LocalDateTime.of(ldt.getYear(), ldt.getMonth(),
        ldt.getDayOfMonth(), 0, 0, 0);
    Instant ins = Instant.from(ldtAtMidNight.atZone(eightHours));
    long expectedTs2 = ins.getEpochSecond() * 1000000L + ins.getNano() / 1000L;

    List<List<Object>> list = new ArrayList<>();
    List<String> input = new ArrayList<>(list.size());
    List<Long> expectedTS = new ArrayList<>(list.size());

    list.add(Arrays.asList("T00:00:00", expectedTs1, true));
    list.add(Arrays.asList("T00:00:00 +08:00", expectedTs2, true));
    for (List<Object> row : list) {
      input.add(row.get(0).toString());
      if ((Boolean) row.get(2)) {
        expectedTS.add(Long.parseLong(row.get(1).toString()));
      } else {
        expectedTS.add(null);
      }
    }
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */ false, SPARK_330_VERSION);
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(
            expectedTS.toArray(new Long[0]))) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test just time, specify fixed timezone.
   * Note: this test case is sensitive to the execution time,
   * because the current date in the specified timezone may be today, tomorrow or
   * yesterday compared
   * to the UTC date.
   */
  @Test
  void castStringToTimestampJustTimeWithOtherTzTest() {
    GpuTimeZoneDB.cacheDatabase();
    GpuTimeZoneDB.verifyDatabaseCached();

    ZoneId pstTZ = ZoneId.of("America/Los_Angeles");
    Instant now = Instant.now();
    long expectedSeconds1 = now.getEpochSecond() - now.getEpochSecond() % (24 * 60 * 60);
    long expectedTs1 = expectedSeconds1 * 1000000L;

    LocalDateTime ldt = now.atZone(pstTZ).toLocalDateTime();
    // 5 minutes later, assume the execution time is within 5 minutes
    LocalDateTime fiveMinutesLater = now.plusSeconds(5 * 60).atZone(pstTZ).toLocalDateTime();
    if (ldt.getDayOfMonth() != fiveMinutesLater.getDayOfMonth()) {
      // 5 minutes later is another day, skip this test case
      // the expected ts is from Java code, the actual ts is from Kernel code
      // both are based on the current date, so the current dates may be different
      return;
    }

    // calcute the expected UTC seconds
    LocalDateTime ldtAtMidNight = LocalDateTime.of(ldt.getYear(), ldt.getMonth(),
        ldt.getDayOfMonth(), 0, 0, 0);
    Instant ins = Instant.from(ldtAtMidNight.atZone(pstTZ));
    long expectedTs2 = ins.getEpochSecond() * 1000000L + ins.getNano() / 1000L;

    List<List<Object>> list = new ArrayList<>();
    List<String> input = new ArrayList<>(list.size());
    List<Long> expectedTS = new ArrayList<>(list.size());

    list.add(Arrays.asList("T00:00:00", expectedTs1, true));
    list.add(Arrays.asList("T00:00:00 America/Los_Angeles", expectedTs2, true));
    for (List<Object> row : list) {
      input.add(row.get(0).toString());
      if ((Boolean) row.get(2)) {
        expectedTS.add(Long.parseLong(row.get(1).toString()));
      } else {
        expectedTS.add(null);
      }
    }
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */ false, SPARK_330_VERSION);
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(
            expectedTS.toArray(new Long[0]))) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }
  }

  @Test
  void castStringToTimestampFirstPhaseTest() {
    GpuTimeZoneDB.cacheDatabase();
    List<List<Object>> list = new ArrayList<>();
    // make a dummy epoch day, this test case does not test just time.
    long defaultEpochDay = 1;

    // Row is: input, return type, UTC seconds, UTC microseconds, tz type, offset, is DST, tz index
    // Intermediate result:
    // - Parse Result type: 0 Success, 1 invalid e.g. year is 7 digits 1234567
    // - seconds part of parsed UTC timestamp
    // - microseconds part of parsed UTC timestamp
    // - Timezone type: 0 unspecified, 1 fixed type, 2 other type, 3 invalid
    // - Timezone offset for fixed type, only applies to fixed type
    // - Timezone is DST, only applies to other type
    // - Timezone index to `GpuTimeZoneDB.transitions` table
    list.add(Arrays.asList("2023-11-05T03:04:55 +00:00", 0, 1699153495L, 0, 1, 0, -1)); // row 0
    list.add(Arrays.asList("2023-11-05 03:04:55 +01:02", 0, 1699153495L, 0, 1, 3600 * 1 + 60 * 2, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 +1:02", 0, 1699153495L, 0, 1, 3600 * 1 + 60 * 2, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 -01:2", 0, 1699153495L, 0, 1, -(3600 * 1 + 60 * 2), -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 +1:2", 0, 1699153495L, 0, 1, 3600 * 1 + 60 * 2, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 +10:59", 0, 1699153495L, 0, 1, 3600 * 10 + 60 * 59, -1));
    list.add(
        Arrays.asList("2023-11-05 03:04:55 +10:59:03", 0, 1699153495L, 0, 1, 3600 * 10 + 60 * 59 + 3, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 +105903", 0, 1699153495L, 0, 1, 3600 * 10 + 60 * 59 + 3, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 +1059", 0, 1699153495L, 0, 1, 3600 * 10 + 60 * 59, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 +10", 0, 1699153495L, 0, 1, 3600 * 10, -1));

    list.add(Arrays.asList("2023-11-05T03:04:55 UT+00:00", 0, 1699153495L, 0, 1, 0, -1)); // rwo 10
    list.add(Arrays.asList("2023-11-05 03:04:55 UT+01:02", 0, 1699153495L, 0, 1, 3600 * 1 + 60 * 2, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UT+1:02", 0, 1699153495L, 0, 1, 3600 * 1 + 60 * 2, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UT+01:2", 0, 1699153495L, 0, 1, 3600 * 1 + 60 * 2, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UT+1:2", 0, 1699153495L, 0, 1, 3600 * 1 + 60 * 2, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UT+10:59", 0, 1699153495L, 0, 1, 3600 * 10 + 60 * 59, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UT-10:59:03", 0, 1699153495L, 0, 1, -(3600 * 10 + 60 * 59 + 3), -1));
    list.add(
        Arrays.asList("2023-11-05 03:04:55 UT+105903", 0, 1699153495L, 0, 1, 3600 * 10 + 60 * 59 + 3, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UT+1059", 0, 1699153495L, 0, 1, 3600 * 10 + 60 * 59, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UT+10", 0, 1699153495L, 0, 1, 3600 * 10, -1));

    list.add(Arrays.asList("2023-11-05T03:04:55 UTC+00:00", 0, 1699153495L, 0, 1, 0, -1)); // row 20
    list.add(Arrays.asList("2023-11-05 03:04:55 UTC+01:02", 0, 1699153495L, 0, 1, 3600 * 1 + 60 * 2, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UTC+1:02", 0, 1699153495L, 0, 1, 3600 * 1 + 60 * 2, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UTC+01:2", 0, 1699153495L, 0, 1, 3600 * 1 + 60 * 2, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UTC+1:2", 0, 1699153495L, 0, 1, 3600 * 1 + 60 * 2, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UTC+10:59", 0, 1699153495L, 0, 1, 3600 * 10 + 60 * 59, -1));
    list.add(
        Arrays.asList("2023-11-05 03:04:55 UTC+10:59:03", 0, 1699153495L, 0, 1, 3600 * 10 + 60 * 59 + 3, -1));
    list.add(
        Arrays.asList("2023-11-05 03:04:55 UTC+105903", 0, 1699153495L, 0, 1, 3600 * 10 + 60 * 59 + 3, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UTC+1059", 0, 1699153495L, 0, 1, 3600 * 10 + 60 * 59, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UTC-10", 0, 1699153495L, 0, 1, -(3600 * 10), -1));

    list.add(Arrays.asList("2023-11-05T03:04:55 GMT+00:00", 0, 1699153495L, 0, 1, 0, -1)); // row 30
    list.add(Arrays.asList("2023-11-05 03:04:55 GMT+01:02", 0, 1699153495L, 0, 1, 3600 * 1 + 60 * 2, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 GMT+1:02", 0, 1699153495L, 0, 1, 3600 * 1 + 60 * 2, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 GMT-01:2", 0, 1699153495L, 0, 1, -(3600 * 1 + 60 * 2), -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 GMT+1:2", 0, 1699153495L, 0, 1, 3600 * 1 + 60 * 2, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 GMT+10:59", 0, 1699153495L, 0, 1, 3600 * 10 + 60 * 59, -1));
    list.add(
        Arrays.asList("2023-11-05 03:04:55 GMT+10:59:03", 0, 1699153495L, 0, 1, 3600 * 10 + 60 * 59 + 3, -1));
    list.add(
        Arrays.asList("2023-11-05 03:04:55 GMT+105903", 0, 1699153495L, 0, 1, 3600 * 10 + 60 * 59 + 3, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 GMT+1059", 0, 1699153495L, 0, 1, 3600 * 10 + 60 * 59, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 GMT+10", 0, 1699153495L, 0, 1, 3600 * 10, -1));

    list.add(Arrays.asList("2023-11-05T03:04:55.123456789 PST", 0, 1699153495L, 123456L, 2, 0, 2)); // row 40
    list.add(Arrays.asList("2023-11-05 03:04:55.123456 PST", 0, 1699153495L, 123456L, 2, 0, 2));
    list.add(Arrays.asList("2023-11-05T03:04:55 CTT", 0, 1699153495L, 0, 2, 0, 0));
    list.add(Arrays.asList("2023-11-05 03:04:55 JST", 0, 1699153495L, 0, 2, 0, 1));
    list.add(Arrays.asList("2023-11-05 03:04:55 PST", 0, 1699153495L, 0, 2, 0, 2));

    // use default timezone: index is 1
    list.add(Arrays.asList("2023-11-05 03:04:55", 0, 1699153495L, 0, 2, 0, 1));
    list.add(Arrays.asList("2023-11-05", 0, 1699142400L, 0, 2, 0, 1));
    list.add(Arrays.asList("2023-11", 0, 1698796800L, 0, 2, 0, 1));
    list.add(Arrays.asList("2023", 0, 1672531200L, 0, 2, 0, 1));

    list.add(Arrays.asList("12345", 0, 327403382400L, 0, 2, 0, 1));
    list.add(Arrays.asList("2023-1-1", 0, 1672531200L, 0, 2, 0, 1)); // row 50
    list.add(Arrays.asList("2023-1-01", 0, 1672531200L, 0, 2, 0, 1));
    list.add(Arrays.asList("2023-01-1", 0, 1672531200L, 0, 2, 0, 1));
    list.add(Arrays.asList("2023-01-01", 0, 1672531200L, 0, 2, 0, 1));

    // test leap year
    list.add(Arrays.asList("2028-02-29", 0, 1835395200L, 0, 2, 0, 1));
    list.add(Arrays.asList("2023-01-01 00:00:00Z", 0, 1672531200L, 0, 1, 0, -1));
    list.add(Arrays.asList("2023-01-01 00:00:00 Z", 0, 1672531200L, 0, 1, 0, -1));
    // special case GMT0
    list.add(Arrays.asList("2023-01-01 00:00:00 GMT0", 0, 1672531200L, 0, 1, 0, -1));

    // ################################################
    // ############ Below is invalid cases ############
    // ################################################
    // empty
    list.add(Arrays.asList("", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("  ", 1, 0L, 0, 0, 0, -1));

    // test non leap year and day is 29
    list.add(Arrays.asList(" -2025-2-29 ", 1, 0L, 0, 0, 0, -1)); // row 60
    // non-existence tz, result is invalid, but keeps tz type is other
    list.add(Arrays.asList(" 2023-11-05 03:04:55 non-existence-tz ", 1, 1699153495L, 0, 2, 0, -1));

    // invalid month
    list.add(Arrays.asList("-2025-13-1", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("-2025-99-1", 1, 0L, 0, 0, 0, -1));

    // invalid day
    list.add(Arrays.asList("-2025-01-32", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("-2025-01-99", 1, 0L, 0, 0, 0, -1));

    // invalid hour
    list.add(Arrays.asList("2000-01-01 24:00:00", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("2000-01-01 99:00:00", 1, 0L, 0, 0, 0, -1));

    // invalid minute
    list.add(Arrays.asList("2000-01-01 00:60:00", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("2000-01-01 00:61:00", 1, 0L, 0, 0, 0, -1));

    // invalid second
    list.add(Arrays.asList("2000-01-01 00:00:60", 1, 0L, 0, 0, 0, -1)); // row 70
    list.add(Arrays.asList("2000-01-01 00:00:61", 1, 0L, 0, 0, 0, -1));

    // invalid date
    list.add(Arrays.asList("x2025", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("12", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("123", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("1234567", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("2200x", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("2200-", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("2200-x", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("2200-123", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("2200-12x", 1, 0L, 0, 0, 0, -1)); // row 80
    list.add(Arrays.asList("2200-01-", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("2200-01-x", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("2200-01-11x", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("2200-01-113", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("2200-03-25T", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("2200-03-25 x", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("2200-03-25Tx", 1, 0L, 0, 0, 0, -1));

    // invalid TZs
    list.add(Arrays.asList("2000-01-01 00:00:00 +", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2000-01-01 00:00:00 -X", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2000-01-01 00:00:00 +07:", 1, 0L, 0, 3, 0, -1)); // row 90
    list.add(Arrays.asList("2000-01-01 00:00:00 +09:x", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2000-01-01 00:00:00 +15:07x", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2000-01-01 00:00:00 +15:07:", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2000-01-01 00:00:00 +15:07:x", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2000-01-01 00:00:00 +15:07:1", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2000-01-01 00:00:00 +15:07:12x", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2000-01-01 00:00:00 +01x", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2000-01-01 00:00:00 +0102x", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2000-01-01 00:00:00 +010203x", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2000-01-01 00:00:00 +111", 1, 0L, 0, 3, 0, -1)); // row 100
    list.add(Arrays.asList("2000-01-01 00:00:00 +11111", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2000-01-01 00:00:00 +1x", 1, 0L, 0, 3, 0, -1));
    // exceeds the max value 18 hours
    list.add(Arrays.asList("2000-01-01 00:00:00 +180001", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2000-01-01 00:00:00 -180001", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2000-01-01 00:00:00 -08:1:08", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2000-01-01 00:00:00 -8:1:08", 1, 0L, 0, 3, 0, -1));
    // U is invalid tz
    list.add(Arrays.asList("2000-01-01 00:00:00 U", 1, 0L, 0, 3, 0, -1));
    // Result is invalid, although ts is not zero
    list.add(Arrays.asList("2023-11-05 03:04:55 Ux", 1, 1699153495L, 0, 2, 0, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UTx", 1, 1699153495L, 0, 2, 0, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UTCx", 1, 1699153495L, 0, 2, 0, -1)); // row 110
    list.add(Arrays.asList("2023-11-05 03:04:55 UT+", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UT-08:1:08", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 UT-8:1:08", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 Gx", 1, 1699153495L, 0, 2, 0, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 GMTx", 1, 1699153495L, 0, 2, 0, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 GMT+", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 GMT-08:1:08", 1, 0L, 0, 3, 0, -1));
    list.add(Arrays.asList("2023-11-05 03:04:55 GMT-8:1:08", 1, 0L, 0, 3, 0, -1));

    // invalid year: e.g. abs(year) > 30,000
    list.add(Arrays.asList("300001-01-01", 1, 0L, 0, 0, 0, -1));
    list.add(Arrays.asList("-300001-01-01", 1, 0L, 0, 0, 0, -1)); // row 120

    // ################################################
    // ############ Below is valid case ############
    // ################################################
    // although input exceeds max Spark year, but the intermidiate can hold it.
    // only years not in range [-300000, 300000] are invalid
    list.add(Arrays.asList("296271-05-22", 0, 9287254713600L, 0, 2, 0, 1));

    List<String> input = new ArrayList<>(list.size());
    List<Byte> expected_return_type = new ArrayList<>(list.size());
    List<Long> expected_utc_seconds = new ArrayList<>(list.size());
    List<Integer> expected_utc_microseconds = new ArrayList<>(list.size());
    List<Byte> expected_tz_type = new ArrayList<>(list.size());
    List<Integer> expected_tz_offset = new ArrayList<>(list.size());
    List<Integer> expected_tz_index = new ArrayList<>(list.size());

    for (List<Object> row : list) {
      input.add(row.get(0).toString());
      expected_return_type.add(Byte.parseByte(row.get(1).toString()));
      expected_utc_seconds.add(Long.parseLong(row.get(2).toString()));
      expected_utc_microseconds.add(Integer.parseInt(row.get(3).toString()));
      expected_tz_type.add(Byte.parseByte(row.get(4).toString()));
      expected_tz_offset.add(Integer.parseInt(row.get(5).toString()));
      expected_tz_index.add(Integer.parseInt(row.get(6).toString()));
    }

    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        ColumnVector tzInfo = getTimezoneInfoMock(); // mock timezone info
        Table transitions = GpuTimeZoneDB.getTimezoneInfo();
        ColumnVector result = CastStrings.parseTimestampStrings(
            inputCv,
            1,
            defaultEpochDay,
            tzInfo,
            transitions,
            SPARK_330_VERSION);
        ColumnVector expectedReturnType = ColumnVector
            .fromBoxedUnsignedBytes(expected_return_type.toArray(new Byte[0]));
        ColumnVector expectedUtcTs = ColumnVector.fromBoxedLongs(expected_utc_seconds.toArray(new Long[0]));
        ColumnVector expectedUtcTsMicro = ColumnVector.fromBoxedInts(expected_utc_microseconds.toArray(new Integer[0]));
        ColumnVector expectedTzType = ColumnVector.fromBoxedUnsignedBytes(expected_tz_type.toArray(new Byte[0]));
        ColumnVector expectedTzOffset = ColumnVector.fromBoxedInts(expected_tz_offset.toArray(new Integer[0]));
        ColumnVector expectedTzIndex = ColumnVector.fromBoxedInts(expected_tz_index.toArray(new Integer[0]))) {
      AssertUtils.assertColumnsAreEqual(expectedReturnType, result.getChildColumnView(0));
      AssertUtils.assertColumnsAreEqual(expectedUtcTs, result.getChildColumnView(1));
      AssertUtils.assertColumnsAreEqual(expectedUtcTsMicro, result.getChildColumnView(2));
      AssertUtils.assertColumnsAreEqual(expectedTzType, result.getChildColumnView(3));
      AssertUtils.assertColumnsAreEqual(expectedTzOffset, result.getChildColumnView(4));
      AssertUtils.assertColumnsAreEqual(expectedTzIndex, result.getChildColumnView(5));
    }
  }

  @Test
  void castStringToTimestampHasYearAfter2200() {
    GpuTimeZoneDB.cacheDatabase();
    GpuTimeZoneDB.verifyDatabaseCached();

    Instant ins1 = Instant.parse("2023-11-05T03:04:55Z");
    Instant ins2 = Instant.parse("2023-11-01T03:04:55Z");
    Instant ins3 = Instant.parse("2500-01-01T00:00:00Z"); // exceeds the max year 2200
    long base_ts1 = ins1.getEpochSecond() * 1000000L + ins1.getNano() / 1000L;
    long base_ts2 = ins2.getEpochSecond() * 1000000L + ins2.getNano() / 1000L;
    long base_ts3 = ins3.getEpochSecond() * 1000000L + ins2.getNano() / 1000L;

    // offset +01:02
    long offset = -(3600L * 1 + 60L * 2) * 1000000L;
    long cttOffset = -8 * 3600L * 1000000L;
    long pstOffset1 = +(8 * 3600L * 1000000L);
    long pstOffset2 = +(7 * 3600L * 1000000L);

    List<List<Object>> list = new ArrayList<>();
    List<String> input = new ArrayList<>(list.size());
    List<Long> expectedTS = new ArrayList<>(list.size());

    // 1. test fallback to cpu, has large year and has DST
    // Row is: input, expected ts, is null mask
    // CTT = Asia/Shanghai
    // PST = America/Los_Angeles
    list.add(Arrays.asList("2500-01-01", base_ts3, true)); // this value contributes to fallback
    list.add(Arrays.asList("2023-11-05T03:04:55 +00:00", base_ts1, true));
    list.add(Arrays.asList("2023-11-05 03:04:55 +01:02", base_ts1 + offset, true));
    list.add(Arrays.asList("2023-11-05 03:04:55 CTT", base_ts1 + cttOffset, true));
    list.add(Arrays.asList("2023-11-05 03:04:55 Asia/Shanghai", base_ts1 + cttOffset, true));
    list.add(Arrays.asList("2023-11-05 03:04:55 PST", base_ts1 + pstOffset1, true)); // PST contributes to fallback
    list.add(Arrays.asList("2023-11-05 03:04:55 America/Los_Angeles", base_ts1 + pstOffset1, true));
    list.add(Arrays.asList("2023-11-01 03:04:55 PST", base_ts2 + pstOffset2, true));
    list.add(Arrays.asList("2023-11-01 03:04:55 America/Los_Angeles", base_ts2 + pstOffset2, true));
    list.add(Arrays.asList("invalid", 0, false)); // ansi mode will cause exception
    for (List<Object> row : list) {
      input.add(row.get(0).toString());
      if ((Boolean) row.get(2)) {
        expectedTS.add(Long.parseLong(row.get(1).toString()));
      } else {
        expectedTS.add(null);
      }
    }
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */ false, SPARK_330_VERSION);
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(expectedTS.toArray(new Long[0]))) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }

    // 2. test ansi mode true, has large year and has DST
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */ true, SPARK_330_VERSION)) {
      Assertions.assertNull(actual);
    }

    // 3. test ansi mode true, but without invalid input
    list.clear();
    input.clear();
    expectedTS.clear();
    list.add(Arrays.asList("2023-11-05 03:04:55 PST", base_ts1 + pstOffset1, true)); // PST contributes to fallback
    list.add(Arrays.asList("2500-01-01", base_ts3, true)); // this value contributes to fallback
    list.add(Arrays.asList("2023-11-05T03:04:55 +00:00", base_ts1, true));
    list.add(Arrays.asList("2023-11-05 03:04:55 Z", base_ts1, true));
    list.add(Arrays.asList("2023-11-05 03:04:55 +01:02", base_ts1 + offset, true));
    input.clear();
    expectedTS.clear();
    for (List<Object> row : list) {
      input.add(row.get(0).toString());
      expectedTS.add(Long.parseLong(row.get(1).toString()));
    }
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */ true, SPARK_330_VERSION);
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(expectedTS.toArray(new Long[0]))) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }

    // 4. test just time
    input.clear();
    list.clear();
    list.add(Arrays.asList("T00:00:01 +00:00", base_ts1, true));
    list.add(Arrays.asList("2500-01-01", base_ts3, true)); // this value contributes to fallback
    list.add(Arrays.asList("2023-11-05 03:04:55 PST", base_ts1 + pstOffset1, true)); // PST contributes to fallback

    for (List<Object> row : list) {
      input.add(row.get(0).toString());
    }
    long days = LocalDate.now().toEpochDay();
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */false, SPARK_330_VERSION);
        HostColumnVector hcv = actual.copyToHost();) {
      // this test may happen at mid-night, so the date may be different    
      long expectedTs1 = (days * 24 * 3600 + 1) * 1000000L;
      long expectedTs2 = ((days + 1) * 24 * 3600 + 1) * 1000000L;
      long actualTs = hcv.getLong(0);
      Assertions.assertTrue(actualTs == expectedTs1 || actualTs == expectedTs2);
    }

    // 5. test overflow after convert timezone for other timezone
    input.clear();
    list.clear();
    list.add(Arrays.asList("+294247-01-10T04:00:54.775807 PST", base_ts1, false)); // Spark max year
    list.add(Arrays.asList("2500-01-01", base_ts3, true)); // this value contributes to fallback
    list.add(Arrays.asList("2023-11-05 03:04:55 PST", base_ts1 + pstOffset1, true)); // PST contributes to fallback
    for (List<Object> row : list) {
      input.add(row.get(0).toString());
    }
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */true, SPARK_330_VERSION)) {
      Assertions.assertNull(actual);
    }

    // 6 test overflow after convert timezone for fixed timezone
    input.clear();
    list.clear();
    list.add(Arrays.asList("+294247-01-10T04:00:54.775807 -00:00:01", base_ts1, false)); // Spark max year
    list.add(Arrays.asList("2500-01-01", base_ts3, true)); // this value contributes to fallback
    list.add(Arrays.asList("2023-11-05 03:04:55 PST", base_ts1 + pstOffset1, true)); // PST contributes to fallback
    for (List<Object> row : list) {
      input.add(row.get(0).toString());
    }
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */true, SPARK_330_VERSION)) {
      Assertions.assertNull(actual);
    }
  }

  @Test
  void castStringToTimestamp() {
    GpuTimeZoneDB.cacheDatabase();
    GpuTimeZoneDB.verifyDatabaseCached();

    Instant ins1 = Instant.parse("2023-11-05T03:04:55Z");
    Instant ins2 = Instant.parse("2023-11-01T03:04:55Z");
    long base_ts1 = ins1.getEpochSecond() * 1000000L + ins1.getNano() / 1000L;
    long base_ts2 = ins2.getEpochSecond() * 1000000L + ins2.getNano() / 1000L;

    // offset +01:02
    long offset = -(3600L * 1 + 60L * 2) * 1000000L;
    long cttOffset = -8 * 3600L * 1000000L;
    long pstOffset1 = +(8 * 3600L * 1000000L);
    long pstOffset2 = +(7 * 3600L * 1000000L);

    List<List<Object>> list = new ArrayList<>();
    List<String> input = new ArrayList<>(list.size());
    List<Long> expectedTS = new ArrayList<>(list.size());

    // 1. test fallback to cpu, has large year and has DST
    // Row is: input, expected ts, is null
    // CTT = Asia/Shanghai
    // PST = America/Los_Angeles
    list.add(Arrays.asList("2023-11-05T03:04:55 +00:00", base_ts1, true));
    list.add(Arrays.asList("2023-11-05T03:04:55.101", base_ts1 + 101000L, true));
    list.add(Arrays.asList("2023-11-05T03:04:55.123456", base_ts1 + 123456L, true));
    list.add(Arrays.asList("2023-11-05T03:04:55.9909", base_ts1 + 990900L, true));
    list.add(Arrays.asList("2023-11-05 03:04:55 +01:02", base_ts1 + offset, true));
    list.add(Arrays.asList("2023-11-05 03:04:55 CTT", base_ts1 + cttOffset, true));
    list.add(Arrays.asList("2023-11-05 03:04:55 Asia/Shanghai", base_ts1 + cttOffset, true));
    list.add(Arrays.asList("2023-11-05 03:04:55 PST", base_ts1 + pstOffset1, true));
    list.add(Arrays.asList("2023-11-05 03:04:55 America/Los_Angeles", base_ts1 + pstOffset1, true));
    list.add(Arrays.asList("2023-11-01 03:04:55 PST", base_ts2 + pstOffset2, true));
    list.add(Arrays.asList("2023-11-01 03:04:55 America/Los_Angeles", base_ts2 + pstOffset2, true));
    list.add(Arrays.asList("invalid", 0, false)); // ansi mode will cause exception
    for (List<Object> row : list) {
      input.add(row.get(0).toString());
      if ((Boolean) row.get(2)) {
        expectedTS.add(Long.parseLong(row.get(1).toString()));
      } else {
        expectedTS.add(null);
      }
    }
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */ false, SPARK_330_VERSION);
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(
            expectedTS.toArray(new Long[0]))) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }

    // 2. test ansi mode true
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */ true, SPARK_330_VERSION)) {
      Assertions.assertNull(actual);
    }

    // 3. test ansi mode true, but without invalid input
    list.clear();
    input.clear();
    expectedTS.clear();
    list.add(Arrays.asList("2023-11-05 03:04:55 PST", base_ts1 + pstOffset1, true));
    list.add(Arrays.asList("2023-11-05T03:04:55 +00:00", base_ts1, true));
    list.add(Arrays.asList("2023-11-05 03:04:55 Z", base_ts1, true));
    list.add(Arrays.asList("2023-11-05 03:04:55 +01:02", base_ts1 + offset, true));
    input.clear();
    expectedTS.clear();
    for (List<Object> row : list) {
      input.add(row.get(0).toString());
      expectedTS.add(Long.parseLong(row.get(1).toString()));
    }
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */ true, SPARK_330_VERSION);
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(
            expectedTS.toArray(new Long[0]))) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }

    // 4. test just time
    input.clear();
    list.clear();
    list.add(Arrays.asList("T00:00:01 +00:00", base_ts1, true));
    list.add(Arrays.asList("2023-11-05 03:04:55 PST", base_ts1 + pstOffset1, true));

    for (List<Object> row : list) {
      input.add(row.get(0).toString());
    }
    long days = LocalDate.now().toEpochDay();
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */ false, SPARK_330_VERSION);
        HostColumnVector hcv = actual.copyToHost();) {
      long expectedTs1 = (days * 24 * 3600 + 1) * 1000000L;
      long expectedTs2 = ((days + 1) * 24 * 3600 + 1) * 1000000L;
      long actualTs = hcv.getLong(0);
      Assertions.assertTrue(actualTs == expectedTs1 || actualTs == expectedTs2);
    }

    // 5. test overflow after convert timezone for other timezone
    input.clear();
    list.clear();
    // Spark max year
    list.add(Arrays.asList("+294247-01-10T04:00:54.775807 -00:00:01", base_ts1, false));
    for (List<Object> row : list) {
      input.add(row.get(0).toString());
    }
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */ true, SPARK_330_VERSION)) {
      Assertions.assertNull(actual);
    }

    // 6 test overflow after convert timezone for fixed timezone
    input.clear();
    list.clear();
    // Spark max year
    list.add(Arrays.asList("-294247-01-10T04:00:54.224191 +00:00:01", base_ts1, false));
    for (List<Object> row : list) {
      input.add(row.get(0).toString());
    }
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */ true, SPARK_330_VERSION)) {
      Assertions.assertNull(actual);
    }
  }

  @Test
  void parseCsvDateRepeatedFields() {
    try (ColumnVector input = ColumnVector.fromStrings(
            "2020-05-01-05", "2020-05-01-06", null);
        ColumnVector actual = CastStrings.parseCsvDate(input, "yyyy-MM-dd-MM", false, true);
        ColumnVector expected = ColumnVector.timestampDaysFromBoxedInts(18383, null, null)) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }
  }

  @Test
  void parseCsvDateJniOptions() {
    try (ColumnVector input = ColumnVector.fromStrings(
            "2020-05-01", "20GMT20-05-01", "\u007f2020-05-01\u007f", null);
        ColumnVector strict = CastStrings.parseCsvDate(input, "yyyy-MM-dd", false, true);
        ColumnVector strictExpected = ColumnVector.timestampDaysFromBoxedInts(
            18383, null, null, null);
        ColumnVector fallback = CastStrings.parseCsvDate(input, "yyyy/MM/dd", true, false);
        ColumnVector fallbackExpected = ColumnVector.timestampDaysFromBoxedInts(
            18383, 18383, null, null);
        ColumnVector defaultFormat = CastStrings.parseCsvDate(input, null, false, true);
        ColumnVector defaultExpected = ColumnVector.timestampDaysFromBoxedInts(
            18383, null, 18383, null);
        ColumnVector defaultOldTrim = CastStrings.parseCsvDate(input, null, false, false);
        ColumnVector defaultOldTrimExpected = ColumnVector.timestampDaysFromBoxedInts(
            18383, null, null, null);
        ColumnVector defaultFallback = CastStrings.parseCsvDate(input, null, true, true);
        ColumnVector defaultFallbackExpected = ColumnVector.timestampDaysFromBoxedInts(
            18383, 18383, 18383, null)) {
      AssertUtils.assertColumnsAreEqual(strictExpected, strict);
      AssertUtils.assertColumnsAreEqual(fallbackExpected, fallback);
      AssertUtils.assertColumnsAreEqual(defaultExpected, defaultFormat);
      AssertUtils.assertColumnsAreEqual(defaultOldTrimExpected, defaultOldTrim);
      AssertUtils.assertColumnsAreEqual(defaultFallbackExpected, defaultFallback);
    }
  }

  @Test
  void parseCsvDateEpochDayBoundaries() {
    try (ColumnVector input = ColumnVector.fromStrings(
            "+5881580-07-10", "+5881580-07-11", "+5881580-07-12",
            "-5877641-06-24", "-5877641-06-23", "-5877641-06-22", null);
        ColumnVector actual = CastStrings.parseCsvDate(input, "yyyy-MM-dd", false, true);
        ColumnVector expected = ColumnVector.timestampDaysFromBoxedInts(
            Integer.MAX_VALUE - 1, Integer.MAX_VALUE, null,
            Integer.MIN_VALUE + 1, Integer.MIN_VALUE, null, null)) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }
  }

  @Test
  void parseCsvDateEmptyAndAllNull() {
    for (String format : new String[] {null, "yyyy-MM-dd"}) {
      for (boolean fallback : new boolean[] {false, true}) {
        try (ColumnVector empty = ColumnVector.fromStrings();
            ColumnVector emptyResult = CastStrings.parseCsvDate(empty, format, fallback, true);
            ColumnVector emptyExpected = ColumnVector.timestampDaysFromBoxedInts();
            ColumnVector allNull = ColumnVector.fromStrings(null, null, null);
            ColumnVector nullResult = CastStrings.parseCsvDate(allNull, format, fallback, true);
            ColumnVector nullExpected = ColumnVector.timestampDaysFromBoxedInts(null, null, null)) {
          AssertUtils.assertColumnsAreEqual(emptyExpected, emptyResult);
          AssertUtils.assertColumnsAreEqual(nullExpected, nullResult);
        }
      }
    }
  }

  @Test
  void parseCsvDateRejectsUnsupportedFormats() {
    try (ColumnVector input = ColumnVector.fromStrings("2020-05-01")) {
      for (String format : new String[] {"", "yyyy-M-dd", "yyyy-MM-dd HH:mm:SS"}) {
        Assertions.assertThrows(CudfException.class, () -> {
          try (ColumnVector result = CastStrings.parseCsvDate(input, format, false, true)) {
            fail("Unsupported format should be rejected: " + format);
          }
        });
      }
    }
  }

  @Test
  void castStringToDate() {
    int expectedDays = (int) LocalDate.of(2025, 1, 1).toEpochDay();
    int negExpectedDays = (int) LocalDate.of(-2025, 1, 1).toEpochDay();
    int expectedLargeDays = (int) LocalDate.of(1000000, 1, 1).toEpochDay();
    int negExpectedLargeDays = (int) LocalDate.of(-1000000, 1, 1).toEpochDay();
    try (ColumnVector inputCv = ColumnVector.fromStrings(
        null,
        "  2025",
        "2025-01 ",
        "2025-1  ",
        "2025-1-1",
        "2025-1-01",
        "2025-01-1",
        "2025-01-01",
        "2025-01-01T",
        "+2025-01-01Txxx",
        "-2025-01-01 xxx",
        "1000000-01-01", // valid large year
        "-1000000-01-01", // valid large year
        "10000001-01-01", // invalid large year
        "-10000001-01-01" // invalid large year
    );
        ColumnVector actual = CastStrings.toDate(inputCv, /* ansi */ false);
        ColumnVector expected = ColumnVector.timestampDaysFromBoxedInts(
            null,
            expectedDays,
            expectedDays,
            expectedDays,
            expectedDays,
            expectedDays,
            expectedDays,
            expectedDays,
            expectedDays,
            expectedDays,
            negExpectedDays,
            expectedLargeDays,
            negExpectedLargeDays,
            null,
            null)) {

      AssertUtils.assertColumnsAreEqual(expected, actual);
    }
  }

  @Test
  void castStringToDateAnsi() {
    // 2025x is invalid
    try (ColumnVector inputCv = ColumnVector.fromStrings("2025", "2025x");
        ColumnVector actual = CastStrings.toDate(inputCv, /* ansi */true)) {
      Assertions.assertNull(actual);
    }
  }

  /**
   * Test cast string to timestamp with non-UTC default timezone.
   */
  @Test
  void castStringToTimestampUseNonUTCDefaultTimezone() {
    GpuTimeZoneDB.cacheDatabase();
    GpuTimeZoneDB.verifyDatabaseCached();

    // 1. test fallback to cpu: has year > 2200 and has DST
    String ts1 = "6663-09-28T00:00:00";
    // calculated from Spark:
    // spark.conf.set("spark.sql.session.timeZone", "America/Los_Angeles")
    // spark.createDataFrame([('6663-09-28T00:00:00',)], 'a string')
    // .selectExpr("cast(cast(a as timestamp) as long) * 1000000L").show()
    long micors1 = 148120124400000000L;
    try (ColumnVector inputCv = ColumnVector.fromStrings(ts1);
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv,
            "America/Los_Angeles", // non-UTC default timezone
            /* ansi */ false,
            SPARK_330_VERSION);
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(micors1)) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }

    // 2. test run on GPU: has no year > 2200 although has DST
    String ts2 = "2025-09-28T00:00:00";
    // calculated from Spark: refer to the above code
    long micors2 = 1759042800000000L;
    try (ColumnVector inputCv = ColumnVector.fromStrings(ts2);
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv,
            "America/Los_Angeles", // non-UTC default timezone
            /* ansi */ false,
            SPARK_330_VERSION);
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(micors2)) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }
  }

  @Test
  void castStringToTimestampForSpark320() {
    GpuTimeZoneDB.cacheDatabase();
    GpuTimeZoneDB.verifyDatabaseCached();

    Instant ins1 = Instant.parse("2023-11-05T03:04:55Z");
    long base_ts1 = ins1.getEpochSecond() * 1000000L + ins1.getNano() / 1000L;

    List<List<Object>> list = new ArrayList<>();
    List<String> input = new ArrayList<>(list.size());
    List<Long> expectedTS = new ArrayList<>(list.size());

    // minute must be 2 digits for Spark 320
    list.add(Arrays.asList("2023-11-05T03:04:55 +00:00:00", base_ts1, true));
    list.add(Arrays.asList("2023-11-05T03:04:55 +00:1", 0, false));
    list.add(Arrays.asList("2023-11-05T03:04:55 -00:1", 0, false));
    list.add(Arrays.asList("2023-11-05T03:04:55 UT+00:1", 0, false));
    list.add(Arrays.asList("2023-11-05T03:04:55 UT-00:1", 0, false));
    list.add(Arrays.asList("2023-11-05T03:04:55 GMT+00:1", 0, false));
    list.add(Arrays.asList("2023-11-05T03:04:55 GMT-00:1", 0, false));
    // minute must be in ragne: 0-59
    // offsets must be in range: -18:00 to +18:00
    list.add(Arrays.asList("2015-03-18T12:03:17-0:70", 0, false));
    list.add(Arrays.asList("2015-03-18T12:03:17-18:01", 0, false));
    list.add(Arrays.asList("2015-03-18T12:03:17+19:00", 0, false));
    list.add(Arrays.asList("2015-03-18T12:03:17+10:60", 0, false));

    for (List<Object> row : list) {
      input.add(row.get(0).toString());
      if ((Boolean) row.get(2)) {
        expectedTS.add(Long.parseLong(row.get(1).toString()));
      } else {
        expectedTS.add(null);
      }
    }
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        // test spark 320
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */ false, SPARK_320_VERSION);
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(
            expectedTS.toArray(new Long[0]))) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Spark400+ and DB14.3+: do not support pattern: spaces + Thh:mm:ss
   * Refer to https://github.com/NVIDIA/cudf-spark-jni/issues/3401
   */
  @Test
  void castStringToTimestampForSpark400PlusDB14_3Plus() {
    GpuTimeZoneDB.cacheDatabase();
    GpuTimeZoneDB.verifyDatabaseCached();

    List<List<Object>> list = new ArrayList<>();
    List<String> input = new ArrayList<>(list.size());
    List<Long> expectedTS = new ArrayList<>(list.size());

    // invalid value
    list.add(Arrays.asList("    T00:00:00", 0, false));

    for (List<Object> row : list) {
      input.add(row.get(0).toString());
      if ((Boolean) row.get(2)) {
        expectedTS.add(Long.parseLong(row.get(1).toString()));
      } else {
        expectedTS.add(null);
      }
    }
    // test spark 400+
    Version v400 = new Version(SparkPlatformType.VANILLA_SPARK, 4, 0, 0);
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        // test spark 320
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */ false, v400);
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(
            expectedTS.toArray(new Long[0]))) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }

    // test spark DB 14.3+
    Version vDB14_3 = new Version(SparkPlatformType.DATABRICKS, 14, 3, 0);
    try (ColumnVector inputCv = ColumnVector.fromStrings(input.toArray(new String[0]));
        // test spark 320
        ColumnVector actual = CastStrings.toTimestamp(
            inputCv, "Z", /* ansi */ false, vDB14_3);
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(
            expectedTS.toArray(new Long[0]))) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }
  }

  // Returns the wall-clock UTC microseconds for the given local-time components, mirroring
  // the no-timezone semantics of GpuToTimestamp before the per-row timezone rebase.
  private static long expectedUs(int year, int month, int day, int hour, int minute, int second) {
    long days = LocalDate.of(year, month, day).toEpochDay();
    return ((days * 86400L) + hour * 3600L + minute * 60L + second) * 1_000_000L;
  }

  private static void assertParsedTimestamp(String[] inputs, String format, boolean legacy,
                                            Long[] expected) {
    try (ColumnVector in = ColumnVector.fromStrings(inputs);
        ColumnVector actual = CastStrings.parseTimestampWithFormat(in, format, legacy);
        ColumnVector exp = ColumnVector.timestampMicroSecondsFromBoxedLongs(expected)) {
      AssertUtils.assertColumnsAreEqual(exp, actual);
    }
  }

  private static CastException assertExceptionPolicyDisagreement(String input, String format) {
    try (ColumnVector in = ColumnVector.fromStrings(input)) {
      return Assertions.assertThrows(
          CastException.class,
          () -> CastStrings.parseTimestampWithFormat(
              in, format, CastStrings.TIME_PARSER_POLICY_EXCEPTION));
    }
  }

  private static void assertParsedTimestamp(String[] inputs, String format, int timeParserPolicy,
      Long[] expected) {
    try (ColumnVector in = ColumnVector.fromStrings(inputs);
        ColumnVector actual =
            CastStrings.parseTimestampWithFormat(in, format, timeParserPolicy);
        ColumnVector exp = ColumnVector.timestampMicroSecondsFromBoxedLongs(expected)) {
      AssertUtils.assertColumnsAreEqual(exp, actual);
    }
  }

  @Test
  void parseTimestampWithFormat_correctedDateOnlyFormats() {
    long y2024_05_06 = expectedUs(2024, 5, 6, 0, 0, 0);
    long y2024_05_01 = expectedUs(2024, 5, 1, 0, 0, 0);
    long y1970_05_06 = expectedUs(1970, 5, 6, 0, 0, 0);

    // yyyy-MM-dd corrected: strict 2-digit fields.
    assertParsedTimestamp(
        new String[]{"2024-05-06", "2024-5-6", " 2024-05-06", "2024-05-06 ", "", null},
        "yyyy-MM-dd", false,
        new Long[]{y2024_05_06, null, null, null, null, null});

    // yyyy-MM corrected: no day, defaults to 1.
    assertParsedTimestamp(
        new String[]{"2024-05", "2024-5", "2024/05"},
        "yyyy-MM", false,
        new Long[]{y2024_05_01, null, null});

    // yyyy/MM/dd corrected: strict 2-digit fields, like the other separators.
    assertParsedTimestamp(
        new String[]{"2024/05/06", "2024/5/6", "2024/5/06", "2024/05/6", "2024/005/06",
                     "2024/05/006"},
        "yyyy/MM/dd", false,
        new Long[]{y2024_05_06, null, null, null, null, null});

    // MM-dd corrected: no year, defaults to 1970.
    assertParsedTimestamp(
        new String[]{"05-06", "5-06", "05-6", "05/06"},
        "MM-dd", false,
        new Long[]{y1970_05_06, null, null, null});

    // dd-MM / dd/MM corrected: day-first, no year, defaults to 1970.
    assertParsedTimestamp(
        new String[]{"06-05", "6-05", "06-5", "06/05"},
        "dd-MM", false,
        new Long[]{y1970_05_06, null, null, null});
    assertParsedTimestamp(
        new String[]{"06/05", "6/05", "06/5", "06-05"},
        "dd/MM", false,
        new Long[]{y1970_05_06, null, null, null});

    // yyyy/MM, MM/dd, MM/yyyy, MM-yyyy corrected: strict 2-digit fields, missing fields default.
    assertParsedTimestamp(
        new String[]{"2024/05", "2024/5"},
        "yyyy/MM", false,
        new Long[]{y2024_05_01, null});
    assertParsedTimestamp(
        new String[]{"05/06", "5/06"},
        "MM/dd", false,
        new Long[]{y1970_05_06, null});
    assertParsedTimestamp(
        new String[]{"05/2024", "5/2024"},
        "MM/yyyy", false,
        new Long[]{y2024_05_01, null});
    assertParsedTimestamp(
        new String[]{"05-2024", "5-2024"},
        "MM-yyyy", false,
        new Long[]{y2024_05_01, null});
  }

  @Test
  void parseTimestampWithFormat_correctedDateTime() {
    long ts = expectedUs(2024, 12, 31, 23, 59, 58);
    // CORRECTED: one ' ' separator only, so 'T' and double-space are rejected.
    assertParsedTimestamp(
        new String[]{"2024-12-31 23:59:58", "2024-12-31T23:59:58",
                     "2024-12-31 23:59:5", "2024-12-31  23:59:58", "2024-12-31 23:59:60"},
        "yyyy-MM-dd HH:mm:ss", false,
        new Long[]{ts, null, null, null, null});

    // Packed date + time under CORRECTED: 'T' separator rejected, same as LEGACY.
    assertParsedTimestamp(
        new String[]{"20241231 23:59:58", "20241231T23:59:58"},
        "yyyyMMdd HH:mm:ss", false,
        new Long[]{ts, null});
  }

  @Test
  void parseTimestampWithFormat_amPmWithoutHour() {
    long midnight = expectedUs(1970, 1, 1, 0, 0, 0);
    long noon = expectedUs(1970, 1, 1, 12, 0, 0);
    String[] amPmInputs = {
        "AM", "PM", "am", "pM", "XM", "P", " PM", "\tPM", "PM ", "PMx", "PM1", "", null};
    assertParsedTimestamp(amPmInputs, "a", CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{midnight, noon, midnight, noon, null, null, null, null, null, null, null, null,
            null});
    assertParsedTimestamp(amPmInputs, "a", CastStrings.TIME_PARSER_POLICY_LEGACY,
        new Long[]{midnight, noon, midnight, noon, null, null, null, null, noon, noon, noon, null,
            null});
    assertParsedTimestamp(
        new String[]{"AM", "PM", "am", "pM", "XM", "P", " PM", "\tPM", "", null}, "a",
        CastStrings.TIME_PARSER_POLICY_EXCEPTION,
        new Long[]{midnight, noon, midnight, noon, null, null, null, null, null, null});

    long morning = expectedUs(1970, 1, 1, 0, 11, 11);
    long evening = expectedUs(1970, 1, 1, 12, 11, 11);
    long legacyShortMinute = expectedUs(1970, 1, 1, 12, 1, 11);
    String[] minuteSecondInputs = {
        "11:11 AM", "11:11 PM", "11:11 am", "11:11 pM", "1:11 PM", " 11:11 PM",
        "11:11 PM1", "11:11 XM", null};
    Long[] correctedExpected = {
        morning, evening, morning, evening, null, null, null, null, null};
    assertParsedTimestamp(minuteSecondInputs, "mm:ss a",
        CastStrings.TIME_PARSER_POLICY_CORRECTED, correctedExpected);
    assertParsedTimestamp(minuteSecondInputs, "mm:ss a",
        CastStrings.TIME_PARSER_POLICY_LEGACY,
        new Long[]{morning, evening, morning, evening, legacyShortMinute, evening, evening, null,
            null});
    assertParsedTimestamp(
        new String[]{"11:11 AM", "11:11 PM", "11:11 am", "11:11 pM", "11:11 XM", null},
        "mm:ss a", CastStrings.TIME_PARSER_POLICY_EXCEPTION,
        new Long[]{morning, evening, morning, evening, null, null});

    String[] literalEndedInputs = {"PM-", "PM-1", "PM-x", " PM-1", null};
    assertParsedTimestamp(literalEndedInputs, "a-", CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{noon, null, null, null, null});
    assertParsedTimestamp(literalEndedInputs, "a-", CastStrings.TIME_PARSER_POLICY_LEGACY,
        new Long[]{noon, noon, noon, null, null});
    assertParsedTimestamp(new String[]{"PM-", "XM-1", null}, "a-",
        CastStrings.TIME_PARSER_POLICY_EXCEPTION, new Long[]{noon, null, null});

    String[] timeLiteralEndedInputs = {"11:11 PM-", "11:11 PM-1", "11:11 PM-x", null};
    assertParsedTimestamp(timeLiteralEndedInputs, "mm:ss a-",
        CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{evening, null, null, null});
    assertParsedTimestamp(timeLiteralEndedInputs, "mm:ss a-",
        CastStrings.TIME_PARSER_POLICY_LEGACY,
        new Long[]{evening, evening, evening, null});
    assertParsedTimestamp(new String[]{"11:11 PM-", "11:11 XM-1", null}, "mm:ss a-",
        CastStrings.TIME_PARSER_POLICY_EXCEPTION, new Long[]{evening, null, null});

    assertParsedTimestamp(new String[]{"-AM", "-PM", "-PM1", " -PM", null}, "-a",
        CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{midnight, noon, null, null, null});
    assertParsedTimestamp(new String[]{"-AM", "-PM", "-PM1", " -PM", null}, "-a",
        CastStrings.TIME_PARSER_POLICY_LEGACY,
        new Long[]{midnight, noon, noon, null, null});

    try (ColumnVector input = ColumnVector.fromStrings("AM", "PM", "invalid", null);
        ColumnVector actual =
            CastStrings.parseTimestampWithFormatChecked(input, "a", ZoneOffset.UTC);
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(
            midnight, noon, null, null)) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }
    try (ColumnVector input = ColumnVector.fromStrings("AM", "PM", "invalid", null);
        ColumnVector actual =
            CastStrings.parseTimestampWithFormatChecked(input, "a", ZoneOffset.ofHours(-8));
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(
            expectedUs(1970, 1, 1, 8, 0, 0), expectedUs(1970, 1, 1, 20, 0, 0), null, null)) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }
    GpuTimeZoneDB.cacheDatabase();
    try (ColumnVector input = ColumnVector.fromStrings("AM", "PM", "invalid", null);
        ColumnVector actual = CastStrings.parseTimestampWithFormatChecked(
            input, "a", ZoneId.of("America/Los_Angeles"));
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(
            expectedUs(1970, 1, 1, 8, 0, 0), expectedUs(1970, 1, 1, 20, 0, 0), null, null)) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }

    assertParsedTimestamp(new String[]{"PM.123", "AM.000", "PM.12", null}, "a.SSS",
        CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{noon + 123_000, midnight, noon + 120_000, null});
    assertParsedTimestamp(new String[]{"PM +08", "AM -05", null}, "a X",
        CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{expectedUs(1970, 1, 1, 4, 0, 0), expectedUs(1970, 1, 1, 5, 0, 0), null});
    assertParsedTimestamp(new String[]{"1970-01-01TPM", "1970-01-01TAM", null},
        "yyyy-MM-dd'T'a", CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{noon, midnight, null});
  }

  @Test
  void parseTimestampWithFormat_amPmWhitespaceAndDigitLiteralBoundaries() {
    long noon = expectedUs(1970, 1, 1, 12, 0, 0);
    long evening = expectedUs(1970, 1, 1, 12, 11, 11);
    long legacyShortMinute = expectedUs(1970, 1, 1, 12, 1, 11);

    String[] trailingSpaceInputs = {
        "11:11 PM ", " 11:11 PM ", "11:11 PM", "1:11 PM ", null};
    assertParsedTimestamp(trailingSpaceInputs, "mm:ss a ",
        CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{evening, null, null, null, null});
    assertParsedTimestamp(trailingSpaceInputs, "mm:ss a ",
        CastStrings.TIME_PARSER_POLICY_LEGACY,
        new Long[]{evening, evening, null, legacyShortMinute, null});
    assertParsedTimestamp(new String[]{"11:11 PM ", "11:11 PM", null}, "mm:ss a ",
        CastStrings.TIME_PARSER_POLICY_EXCEPTION,
        new Long[]{evening, null, null});
    for (String input : new String[]{" 11:11 PM ", "1:11 PM "}) {
      CastException error = assertExceptionPolicyDisagreement(input, "mm:ss a ");
      Assertions.assertEquals(input, error.getStringWithError());
    }

    String[] spaceLiteralInputs = {" 11:11 PM", "11:11 PM", null};
    Long[] spaceLiteralExpected = {evening, null, null};
    for (int policy : new int[]{CastStrings.TIME_PARSER_POLICY_CORRECTED,
        CastStrings.TIME_PARSER_POLICY_LEGACY, CastStrings.TIME_PARSER_POLICY_EXCEPTION}) {
      assertParsedTimestamp(spaceLiteralInputs, " mm:ss a", policy, spaceLiteralExpected);
    }

    String[] dashLiteralInputs = {" -11:11 PM", "-11:11 PM", null};
    Long[] dashLiteralExpected = {null, evening, null};
    for (int policy : new int[]{CastStrings.TIME_PARSER_POLICY_CORRECTED,
        CastStrings.TIME_PARSER_POLICY_LEGACY, CastStrings.TIME_PARSER_POLICY_EXCEPTION}) {
      assertParsedTimestamp(dashLiteralInputs, "-mm:ss a", policy, dashLiteralExpected);
    }

    String[] numericLiteralInputs = {"111", "1112", null};
    assertParsedTimestamp(numericLiteralInputs, "ss1",
        CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{expectedUs(1970, 1, 1, 0, 0, 11), null, null});
    assertParsedTimestamp(numericLiteralInputs, "ss1",
        CastStrings.TIME_PARSER_POLICY_LEGACY,
        new Long[]{null, null, null});
    assertParsedTimestamp(numericLiteralInputs, "ss1",
        CastStrings.TIME_PARSER_POLICY_EXCEPTION,
        new Long[]{expectedUs(1970, 1, 1, 0, 0, 11), null, null});

    String[] textLiteralInputs = {"PM1", "PM12", null};
    assertParsedTimestamp(textLiteralInputs, "a1", CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{noon, null, null});
    assertParsedTimestamp(textLiteralInputs, "a1", CastStrings.TIME_PARSER_POLICY_LEGACY,
        new Long[]{noon, noon, null});
    assertParsedTimestamp(new String[]{"PM1", null}, "a1",
        CastStrings.TIME_PARSER_POLICY_EXCEPTION, new Long[]{noon, null});
    CastException error = assertExceptionPolicyDisagreement("PM12", "a1");
    Assertions.assertEquals("PM12", error.getStringWithError());

    String[] newlineTextInputs = {"\nPM", "\nPM ", "\nPM1", " \nPM", null};
    assertParsedTimestamp(newlineTextInputs, "\na", CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{noon, null, null, null, null});
    assertParsedTimestamp(newlineTextInputs, "\na", CastStrings.TIME_PARSER_POLICY_LEGACY,
        new Long[]{noon, noon, noon, null, null});
    assertParsedTimestamp(new String[]{"\nPM", " \nPM", null}, "\na",
        CastStrings.TIME_PARSER_POLICY_EXCEPTION, new Long[]{noon, null, null});
    for (String input : new String[]{"\nPM ", "\nPM1"}) {
      error = assertExceptionPolicyDisagreement(input, "\na");
      Assertions.assertEquals(input, error.getStringWithError());
    }

    String[] spaceNewlineInputs = {" \nPM", "\nPM", null};
    Long[] spaceNewlineExpected = {noon, null, null};
    for (int policy : new int[]{CastStrings.TIME_PARSER_POLICY_CORRECTED,
        CastStrings.TIME_PARSER_POLICY_LEGACY, CastStrings.TIME_PARSER_POLICY_EXCEPTION}) {
      assertParsedTimestamp(spaceNewlineInputs, " \na", policy, spaceNewlineExpected);
    }

    String[] newlineTimeInputs = {"\n11:11 PM", "\n1:11 PM", null};
    assertParsedTimestamp(newlineTimeInputs, "\nmm:ss a",
        CastStrings.TIME_PARSER_POLICY_CORRECTED, new Long[]{evening, null, null});
    assertParsedTimestamp(newlineTimeInputs, "\nmm:ss a",
        CastStrings.TIME_PARSER_POLICY_LEGACY,
        new Long[]{evening, legacyShortMinute, null});
    assertParsedTimestamp(new String[]{"\n11:11 PM", null}, "\nmm:ss a",
        CastStrings.TIME_PARSER_POLICY_EXCEPTION, new Long[]{evening, null});
    error = assertExceptionPolicyDisagreement("\n1:11 PM", "\nmm:ss a");
    Assertions.assertEquals("\n1:11 PM", error.getStringWithError());

    String[] numericFirstNewlineInputs = {"\n11:11 PM", " \n11:11 PM", null};
    Long[] allNull = {null, null, null};
    for (int policy : new int[]{CastStrings.TIME_PARSER_POLICY_CORRECTED,
        CastStrings.TIME_PARSER_POLICY_LEGACY, CastStrings.TIME_PARSER_POLICY_EXCEPTION}) {
      assertParsedTimestamp(numericFirstNewlineInputs, "mm:ss a", policy, allNull);
    }

    for (String[] testCase : new String[][]{
        {" mm:ss a", "  11:11 PM"},
        {" mm:ss a", " 11:11 PM "},
        {"-mm:ss a", "- 11:11 PM"}}) {
      error = assertExceptionPolicyDisagreement(testCase[1], testCase[0]);
      Assertions.assertEquals(testCase[1], error.getStringWithError());
    }

    String[] textThenNumericInputs = {
        "PM 11:11", "PM  11:11", " PM 11:11", "PM 11:11 ", "PM 11:111", null};
    assertParsedTimestamp(textThenNumericInputs, "a mm:ss",
        CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{evening, null, null, null, null, null});
    assertParsedTimestamp(textThenNumericInputs, "a mm:ss",
        CastStrings.TIME_PARSER_POLICY_LEGACY,
        new Long[]{evening, evening, null, evening, null, null});
    assertParsedTimestamp(new String[]{"PM 11:11", " PM 11:11", "PM 11:111", null},
        "a mm:ss", CastStrings.TIME_PARSER_POLICY_EXCEPTION,
        new Long[]{evening, null, null, null});
    for (String input : new String[]{"PM  11:11", "PM 11:11 "}) {
      error = assertExceptionPolicyDisagreement(input, "a mm:ss");
      Assertions.assertEquals(input, error.getStringWithError());
    }

    String[] delimitedDigitInputs = {"11-1", "11-12", null};
    long elevenSeconds = expectedUs(1970, 1, 1, 0, 0, 11);
    assertParsedTimestamp(delimitedDigitInputs, "ss-1",
        CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{elevenSeconds, null, null});
    assertParsedTimestamp(delimitedDigitInputs, "ss-1",
        CastStrings.TIME_PARSER_POLICY_LEGACY,
        new Long[]{elevenSeconds, elevenSeconds, null});
    assertParsedTimestamp(new String[]{"11-1", null}, "ss-1",
        CastStrings.TIME_PARSER_POLICY_EXCEPTION, new Long[]{elevenSeconds, null});
    error = assertExceptionPolicyDisagreement("11-12", "ss-1");
    Assertions.assertEquals("11-12", error.getStringWithError());

    String[] nonTerminalDigitInputs = {"111 PM", "1112 PM", null};
    assertParsedTimestamp(nonTerminalDigitInputs, "ss1 a",
        CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{expectedUs(1970, 1, 1, 12, 0, 11), null, null});
    assertParsedTimestamp(nonTerminalDigitInputs, "ss1 a",
        CastStrings.TIME_PARSER_POLICY_LEGACY, allNull);
    assertParsedTimestamp(nonTerminalDigitInputs, "ss1 a",
        CastStrings.TIME_PARSER_POLICY_EXCEPTION,
        new Long[]{expectedUs(1970, 1, 1, 12, 0, 11), null, null});

    String[] packedDigitInputs = {"11111", "111112", null};
    long packedTime = expectedUs(1970, 1, 1, 0, 11, 11);
    assertParsedTimestamp(packedDigitInputs, "mmss1",
        CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{packedTime, null, null});
    assertParsedTimestamp(packedDigitInputs, "mmss1",
        CastStrings.TIME_PARSER_POLICY_LEGACY, allNull);
    assertParsedTimestamp(packedDigitInputs, "mmss1",
        CastStrings.TIME_PARSER_POLICY_EXCEPTION,
        new Long[]{packedTime, null, null});
  }

  @Test
  void parseTimestampWithFormat_amPmExceptionPolicyDetectsLegacySuccess() {
    for (String input : new String[]{"PM ", "PMx", "PM1"}) {
      CastException error = assertExceptionPolicyDisagreement(input, "a");
      Assertions.assertEquals(0, error.getRowWithError());
      Assertions.assertEquals(input, error.getStringWithError());
    }
    for (String input : new String[]{"1:11 PM", " 11:11 PM", "11:11 PM1"}) {
      CastException error = assertExceptionPolicyDisagreement(input, "mm:ss a");
      Assertions.assertEquals(0, error.getRowWithError());
      Assertions.assertEquals(input, error.getStringWithError());
    }
    for (String[] testCase : new String[][]{
        {"a-", "PM-1"}, {"a-", "PM-x"},
        {"mm:ss a-", "11:11 PM-1"}, {"mm:ss a-", "11:11 PM-x"}}) {
      CastException error = assertExceptionPolicyDisagreement(testCase[1], testCase[0]);
      Assertions.assertEquals(0, error.getRowWithError());
      Assertions.assertEquals(testCase[1], error.getStringWithError());
    }
  }

  @Test
  void parseTimestampWithFormat_legacyLiteralEndedPatternAcceptsAnySuffix() {
    long date = expectedUs(2024, 5, 6, 0, 0, 0);
    String[] inputs = {"2024-05-06-", "2024-05-06-1", "2024-05-06-x", null};
    assertParsedTimestamp(inputs, "yyyy-MM-dd-", CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{date, null, null, null});
    assertParsedTimestamp(inputs, "yyyy-MM-dd-", CastStrings.TIME_PARSER_POLICY_LEGACY,
        new Long[]{date, date, date, null});
    CastException error =
        assertExceptionPolicyDisagreement("2024-05-06-1", "yyyy-MM-dd-");
    Assertions.assertEquals(0, error.getRowWithError());
    Assertions.assertEquals("2024-05-06-1", error.getStringWithError());
  }

  @Test
  void parseTimestampWithFormat_correctedFractionsAndOffsets() {
    String[] offsets = {"", "Z", "+08", "+0800", "+0830", "+08:30", "-05:30",
        "+00", "-0000", "+00:00", "+18:00", "-18:00", "+18:01", "+19:00",
        "+08:60", "+8:30", "+083", "+08:3", "+08:30:00", "+08:30:01", "+083001",
        "+000001", "+18:00:01", "-18:00:01", "+08:30:60", "z", "UTC"};
    for (String separator : new String[]{" ", "'T'"}) {
      for (int width = 0; width <= 9; ++width) {
        String fraction = width == 0 ? "" : "." + repeat('S', width);
        for (String offset : new String[]{"", "X", "XX", "XXX"}) {
          String format = "yyyy-MM-dd" + separator + "HH:mm:ss" + fraction + offset;
          List<String> inputs = new ArrayList<>();
          String dateTime = "1969-12-31" + (separator.equals(" ") ? " " : "T") + "23:59:59";
          List<String> fractions = new ArrayList<>(Arrays.asList("", ".", ".-1"));
          for (int digits = 1; digits <= 10; ++digits) {
            fractions.add("." + repeat('1', digits));
          }
          for (String digits : fractions) {
            for (String suffix : offsets) {
              inputs.add(dateTime + digits + suffix);
            }
          }
          // Calendar/time validity, full consumption, strict separators, and signed years.
          String suffix = width == 0 ? "" : "." + "123456789".substring(0, width);
          suffix += offset.isEmpty() ? "" : "Z";
          for (String date : new String[]{"2024-02-29", "2023-02-29", "0000-01-01",
              "-0001-01-01", "+10000-01-01", "10000-01-01", "+2024-01-01",
              "2024-1-01", "2024-01-32"}) {
            inputs.add(date + (separator.equals(" ") ? " " : "T") + "12:34:56" + suffix);
          }
          inputs.add(dateTime + suffix + "tail");
          inputs.add(" " + dateTime + suffix);
          inputs.add((dateTime + suffix).toLowerCase(Locale.ROOT));
          String zone = offset.isEmpty() ? "" : "Z";
          String literal = separator.equals(" ") ? " " : "T";
          for (String boundary : new String[]{"+294247-01-10 04:00:54.775",
              "+294247-01-10 04:00:54.776", "-290308-12-21 19:59:05.224",
              "-290308-12-21 19:59:05.225"}) {
            int dot = boundary.indexOf('.');
            String fractionDigits = width == 0 ? ""
                : "." + boundary.substring(dot + 1, dot + 1 + Math.min(width, 3));
            inputs.add(boundary.substring(0, dot).replace(" ", literal) + fractionDigits + zone);
          }
          inputs.add("");
          inputs.add(null);
          // Existing second-only expressions retain their established four-digit year behavior.
          if (format.equals("yyyy-MM-dd HH:mm:ss")) {
            continue;
          }
          assertParsedTimestampAgainstJdk(inputs, format);
        }
      }
    }
  }

  @Test
  void parseTimestampWithFormat_optionalOffsetComponentsLeaveLiteralSuffix() {
    for (String[] example : new String[][]{
        {"X1", "+011"}, {"X99", "+0199"},
        {"XX1", "+01001"}, {"XX99", "+010099"},
        {"XXX:", "+01:00:"}, {"XXX:1", "+01:00:1"}, {"XXX:99", "+01:00:99"}}) {
      String format = "yyyy-MM-dd HH:mm:ss" + example[0];
      String prefix = "1970-01-01 00:00:00";
      String positive = prefix + example[1];
      String negative = prefix + example[1].replace('+', '-');
      DateTimeFormatter formatter = timestampFormatter(format);
      // Require these samples to parse on the current JDK, rather than compare two nulls.
      assertEquals(-3600L, OffsetDateTime.parse(positive, formatter).toEpochSecond());
      assertEquals(3600L, OffsetDateTime.parse(negative, formatter).toEpochSecond());
      List<String> inputs = Arrays.asList(positive, negative, null);
      assertParsedTimestampAgainstJdk(inputs, format);
      assertParsedTimestampCheckedAgainstJdk(inputs, format, ZoneOffset.UTC);
    }
  }

  @Test
  void parseTimestampWithFormat_repeatedFractionsAndOffsets() {
    for (int width : new int[]{3, 9}) {
      String fraction = repeat('S', width);
      String format = "yyyy-MM-dd HH:mm:ss." + fraction + "/" + fraction;
      List<String> inputs = new ArrayList<>(Arrays.asList(
          "2024-01-01 00:00:00.123/123", "2024-01-01 00:00:00.123/456",
          "2024-01-01 00:00:00.123/123000", "2024-01-01 00:00:00.000/0", "", null));
      if (width == 9) {
        inputs.add("2024-01-01 00:00:00.1234567/1234567");
        inputs.add("2024-01-01 00:00:00.1234567/1234568");
        inputs.add("2024-01-01 00:00:00.123456789/1234567890");
      }
      assertParsedTimestampAgainstJdk(inputs, format);
      assertParsedTimestampCheckedAgainstJdk(inputs, format, ZoneOffset.UTC);
    }
    for (String[] offset : new String[][]{
        {"X", "+01", "+02", "+00"}, {"XX", "+0100", "+0200", "+0000"},
        {"XXX", "+01:00", "+02:00", "+00:00"}}) {
      String format = "yyyy-MM-dd HH:mm:ss" + offset[0] + " " + offset[0];
      String prefix = "2024-01-01 00:00:00";
      List<String> inputs = Arrays.asList(
          prefix + offset[1] + " " + offset[1], prefix + offset[1] + " " + offset[2],
          prefix + "Z " + offset[3], prefix + offset[3] + " Z", prefix + "Z Z", "", null);
      assertParsedTimestampAgainstJdk(inputs, format);
      assertParsedTimestampCheckedAgainstJdk(inputs, format, ZoneId.of("America/New_York"));
    }
  }

  @Test
  void parseTimestampWithFormat_repeatedNumericParts() {
    String[][] fields = {{"yyyy", "2024", "2025"}, {"MM", "01", "02"},
        {"dd", "02", "03"}, {"HH", "03", "04"}, {"mm", "04", "05"},
        {"ss", "05", "06"}};
    for (String[] syntax : new String[][]{
        {"yyyy-MM-dd HH:mm:ss.SSS", "2024-01-02 03:04:05.123"},
        {"yyyy-MM-dd HH:mm:ssXXX", "2024-01-02 03:04:05+00:00"},
        {"yyyy-MM-dd'T'HH:mm:ss", "2024-01-02T03:04:05"},
        {"yyyy-MM-dd HH:mm:ss", "2024-01-02 03:04:05"}}) {
      for (String[] field : fields) {
        String format = syntax[0] + "/" + field[0] + "/" + field[0];
        List<String> inputs = Arrays.asList(
            syntax[1] + "/" + field[1] + "/" + field[1],
            syntax[1] + "/" + field[1] + "/" + field[2],
            syntax[1] + "/" + field[2] + "/" + field[1], "", null);
        // Plain formats retain the old API's compatibility behavior. Every part uses
        // strict assignment in the new API, including patterns without S, X or 'T'.
        if (!syntax[0].equals("yyyy-MM-dd HH:mm:ss")) {
          assertParsedTimestampAgainstJdk(inputs, format);
        }
        assertParsedTimestampCheckedAgainstJdk(inputs, format, ZoneOffset.UTC);
        assertParsedTimestampCheckedAgainstJdk(inputs, format, ZoneId.of("America/New_York"));
      }
    }
  }

  @Test
  void parseTimestampWithFormat_conflictBeforeResolution() {
    // A later valid month cannot erase an earlier invalid value. Signed/padded year
    // representations compare by value, whereas fractions compare before truncation.
    assertParsedTimestampCheckedAgainstJdk(Arrays.asList(
        "2024-01-02 03:04:05.123/01", "2024-13-02 03:04:05.123/01"),
        "yyyy-MM-dd HH:mm:ss.SSS/MM", ZoneOffset.UTC);
    List<String> years = Arrays.asList(
        "2024-01-02 03:04:05.123/+02024", "+02024-01-02 03:04:05.123/2024",
        "2024-01-02 03:04:05.123/+02025", "+300001-01-02 03:04:05.123/2024");
    assertParsedTimestampAgainstJdk(years, "yyyy-MM-dd HH:mm:ss.SSS/yyyy");
    assertParsedTimestampCheckedAgainstJdk(years, "yyyy-MM-dd HH:mm:ss.SSS/yyyy",
        ZoneOffset.UTC);
  }

  @Test
  void parseTimestampWithFormat_variablePartEndsAdjacency() {
    for (String[] syntax : new String[][]{
        {"yyyyMMddyyyy-MM-dd HH:mm:ss.SSS", "20240102+02024-01-02 03:04:05.123"},
        {"yyyyMMddyyyy-MM-dd HH:mm:ss.SSS", "-00010102-0001-01-02 03:04:05.123"},
        {"yyyyMMdd/yyyy-MM-dd HH:mm:ss.SSS", "20240102/2024-01-02 03:04:05.123"}}) {
      List<String> inputs = Arrays.asList(syntax[1], null);
      assertParsedTimestampAgainstJdk(inputs, syntax[0]);
      assertParsedTimestampCheckedAgainstJdk(inputs, syntax[0], ZoneOffset.UTC);
    }
  }

  @Test
  void parseTimestampWithFormatChecked_strictSlashWidths() {
    assertParsedTimestampCheckedAgainstJdk(Arrays.asList(
        "2024/01/02 03:04:05", "2024/1/02 03:04:05", "2024/01/2 03:04:05"),
        "yyyy/MM/dd HH:mm:ss", ZoneOffset.UTC);
    try (ColumnVector input = ColumnVector.fromStrings(
        "1970/01/01", "1970/1/01", "1970/01/1");
        ColumnVector actual = CastStrings.parseTimestampWithFormatChecked(
            input, "yyyy/MM/dd", ZoneOffset.UTC);
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(0L, null, null)) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }
  }

  @Test
  void parseTimestampWithFormat_correctedPackedFractions() {
    for (String fraction : new String[]{"S", "SS", "SSS"}) {
      for (String separator : new String[]{"", "."}) {
        for (String offset : new String[]{"", "XXX"}) {
          String format = "yyyyMMddHHmmss" + separator + fraction + offset;
          String suffix = offset.isEmpty() ? "" : "Z";
          List<String> inputs = new ArrayList<>();
          for (String digits : new String[]{"", "1", "12", "123", "1234"}) {
            inputs.add("20240102030405" + separator + digits + suffix);
          }
          inputs.add("");
          inputs.add(null);
          assertParsedTimestampAgainstJdk(inputs, format);
          assertParsedTimestampCheckedAgainstJdk(inputs, format, ZoneOffset.UTC);
        }
      }
    }
  }

  @Test
  void parseTimestampWithFormat_correctedPackedOffsets() {
    for (String[] offset : new String[][]{
        {"X", "+08", "-0530", "+19"},
        {"XX", "+0830", "-0530", "+1900"},
        {"XXX", "+08:00", "-05:30", "+19:00"}}) {
      String format = "yyyyMMddHHmmss" + offset[0];
      List<String> inputs = Arrays.asList(
          "20240102030405Z", "20240102030405" + offset[1],
          "20240102030405" + offset[2],
          "00000102030405Z", "-00010102030405Z", "+100000102030405Z",
          // Each malformed row isolates an invalid year, date, or offset.
          "+20240102030405Z", "100000102030405Z", "-00000102030405Z",
          "20241302030405Z", "20240102030405" + offset[3],
          "20240102030405+", "20240102030405", "20240102030405Ztail", "", null);
      assertParsedTimestampAgainstJdk(inputs, format);
      assertParsedTimestampCheckedAgainstJdk(inputs, format, ZoneOffset.UTC);
    }
  }

  @Test
  void parseTimestampWithFormat_exactMicrosecondBoundsAndOffsets() {
    // Spark checks epoch seconds * 1_000_000 before adding the fractional microseconds.
    long minCheckedMicros = -9_223_372_036_854_000_000L;
    assertParsedTimestamp(
        new String[]{
            "+294247-01-10T04:00:54.775806Z",
            "+294247-01-10T04:00:54.775807Z",
            "+294247-01-10T04:00:54.775808Z",
            "-290308-12-21T19:59:05.224191Z",
            "-290308-12-21T19:59:05.224192Z",
            "-290308-12-21T19:59:05.224193Z",
            "-290308-12-21T19:59:05.999999Z",
            "-290308-12-21T19:59:06.000000Z",
            "-290308-12-21T19:59:06.000001Z",
            "+294247-01-10T05:00:54.775807+01:00",
            "+294247-01-10T04:00:54.775807-01:00",
            "-290308-12-21T18:59:06.000000-01:00",
            "-290308-12-21T19:59:06.000000+01:00"},
        "yyyy-MM-dd'T'HH:mm:ss.SSSSSSXXX", false,
        new Long[]{Long.MAX_VALUE - 1, Long.MAX_VALUE, null, null, null, null, null,
            minCheckedMicros, minCheckedMicros + 1, Long.MAX_VALUE, null, minCheckedMicros, null});
  }

  @Test
  void parseTimestampWithFormatChecked_plainSignedYears() {
    for (String[] syntax : new String[][]{
        {"yyyy-MM-dd HH:mm:ss", "-01-02 03:04:05"}, {"yyyyMMddHHmmss", "0102030405"}}) {
      List<String> inputs = new ArrayList<>(Arrays.asList(null, ""));
      // Normal years, invalid sign/width combinations, and valid years whose timestamps overflow.
      for (String year : new String[]{"2024", "0000", "-0001", "+10000",
          "+2024", "10000", "-0000", "+300001", "-300001"}) {
        inputs.add(year + syntax[1]);
      }
      for (String zone : new String[]{"UTC", "+08:00", "America/New_York"}) {
        assertParsedTimestampCheckedAgainstJdk(inputs, syntax[0], ZoneId.of(zone));
      }
    }
  }

  @Test
  void parseTimestampWithFormatChecked_requiresFourYearLetters() {
    try (ColumnVector input = ColumnVector.fromStrings(new String[0])) {
      for (String format : new String[]{"yy-MM-dd HH:mm:ss", "yyyyy-MM-dd HH:mm:ss"}) {
        Assertions.assertThrows(CudfException.class, () -> {
          try (ColumnVector ignored =
              CastStrings.parseTimestampWithFormatChecked(input, format, ZoneOffset.UTC)) {
            // Unsupported patterns must be rejected even when there are no rows to parse.
          }
        });
      }
    }
  }

  @Test
  void parseTimestampWithFormatChecked_timezonesAndBounds() {
    List<String> localInputs = Arrays.asList(null, "", "malformed",
        "2023-02-29 12:00:00.123456", "2024-01-01 00:00:00.123456",
        "1969-12-31 23:59:59.999999", "1965-04-25 01:59:59.999999",
        "1965-04-25 02:00:00.000000", "2021-03-14 02:30:00.123456",
        "2021-11-07 01:30:00.123456", "+294247-01-10 04:00:54.775807",
        "+294247-01-10 04:00:54.775808", "-290308-12-21 19:59:05.225000",
        "-290308-12-21 19:59:06.000000", "+300001-01-01 00:00:00.000000",
        "-300001-01-01 00:00:00.000000", "+999999999-01-01 00:00:00.000000",
        "-999999999-01-01 00:00:00.000000", "+1000000000-01-01 00:00:00.000000",
        "+999999999-02-29 00:00:00.000000");
    for (String zone : new String[]{"UTC", "+08:00", "-05:00", "America/New_York"}) {
      assertParsedTimestampCheckedAgainstJdk(localInputs, "yyyy-MM-dd HH:mm:ss.SSSSSS",
          ZoneId.of(zone));
      assertParsedTimestampCheckedAgainstJdk(Arrays.asList(null, "malformed",
          "2024-01-01T00:00:00.123456+08:30", "2024-01-01T00:00:00.123456Z",
          "+294247-01-10T12:30:54.775807+08:30",
          "+294247-01-10T04:00:54.775807-05:00",
          "-290308-12-21T14:59:06.000000-05:00",
          "-290308-12-21T19:59:05.225000Z"),
          "yyyy-MM-dd'T'HH:mm:ss.SSSSSSXXX", ZoneId.of(zone));
    }
    assertParsedTimestampCheckedAgainstJdk(new ArrayList<>(), "yyyy-MM-dd HH:mm:ss.SSS",
        ZoneOffset.UTC);
  }

  @Test
  void parseTimestampWithFormatChecked_offsetSecondsMatchJdk() {
    String prefix = "1970-01-01 00:00:00";
    for (String[] offsets : new String[][]{
        {"XX", "+0830", "+083001", "-083001", "+083060"},
        {"XXX", "+08:30", "+08:30:01", "-08:30:01", "+08:30:60"}}) {
      // JDK 8 accepts optional seconds for XX/XXX, while newer JDKs reject them.
      // The running JDK is the independent oracle for the checked JNI entry point.
      List<String> inputs = Arrays.asList(prefix + "Z", prefix + offsets[1],
          prefix + offsets[2], prefix + offsets[3], prefix + offsets[4], null);
      assertParsedTimestampCheckedAgainstJdk(inputs, "yyyy-MM-dd HH:mm:ss" + offsets[0],
          ZoneOffset.UTC);
    }
  }

  @Test
  void parseTimestampWithFormatChecked_coldTimezoneCache() {
    synchronized (GpuTimeZoneDB.class) {
      GpuTimeZoneDB.shutdown();
      try {
        assertParsedTimestampCheckedAgainstJdk(Arrays.asList(
            "2024-01-01 00:00:00.123", "2021-03-14 02:30:00.123",
            "2021-11-07 01:30:00.123"),
            "yyyy-MM-dd HH:mm:ss.SSS", ZoneId.of("America/New_York"));
      } finally {
        // Leave a valid cache for other tests even when the cold-cache assertion fails.
        GpuTimeZoneDB.shutdown();
        GpuTimeZoneDB.cacheDatabase();
      }
    }
  }

  @Test
  void parseTimestampWithFormatChecked_selectedTimezoneRow() {
    GpuTimeZoneDB.cacheDatabase();
    for (String zone : new String[]{"America/New_York", "Europe/Paris", "Asia/Kathmandu"}) {
      Integer index = GpuTimeZoneDB.getIndexToTransitionTable(zone);
      try (Table timezoneInfo = GpuTimeZoneDB.getTimezoneInfo(index)) {
        assertEquals(1, timezoneInfo.getRowCount());
      }
      List<String> inputs = Arrays.asList(
          "1900-01-01 00:00:00.123", "2021-03-14 02:30:00.123",
          "2021-11-07 01:30:00.123", "2030-01-01 00:00:00.123", null);
      assertParsedTimestampCheckedAgainstJdk(inputs, "yyyy-MM-dd HH:mm:ss.SSS", ZoneId.of(zone));
    }
  }

  @Test
  void parseTimestampWithFormatChecked_overflowInMixedBatch() {
    String[] inputs = new String[4097];
    Arrays.fill(inputs, "2024-01-01 00:00:00.123456");
    inputs[0] = null;
    inputs[1] = "malformed";
    inputs[inputs.length - 1] = "+294247-01-10 04:00:54.775808";
    try (ColumnVector column = ColumnVector.fromStrings(inputs)) {
      ArithmeticException error = Assertions.assertThrows(ArithmeticException.class, () -> {
        try (ColumnVector ignored = CastStrings.parseTimestampWithFormatChecked(column,
            "yyyy-MM-dd HH:mm:ss.SSSSSS", ZoneOffset.UTC)) {
          // The final row must report overflow even among valid and malformed rows.
        }
      });
      assertEquals(ArithmeticException.class, error.getClass());
      assertEquals("long overflow", error.getMessage());
    }
  }

  private static void assertParsedTimestampCheckedAgainstJdk(List<String> inputs, String format,
      ZoneId zoneId) {
    assertParsedTimestampAgainstJdk(inputs, format, zoneId, true);
  }

  private static void assertParsedTimestampAgainstJdk(List<String> inputs, String format) {
    assertParsedTimestampAgainstJdk(inputs, format, ZoneOffset.UTC, false);
  }

  private static void assertParsedTimestampAgainstJdk(List<String> inputs, String format,
      ZoneId zoneId, boolean checkOverflow) {
    DateTimeFormatter formatter = timestampFormatter(format);
    Function<ColumnView, ColumnVector> parse = column -> checkOverflow
        ? CastStrings.parseTimestampWithFormatChecked(column, format, zoneId)
        : CastStrings.parseTimestampWithFormat(column, format, false);
    List<String> nonOverflowInputs = new ArrayList<>();
    List<Long> expectedValues = new ArrayList<>();
    for (String input : inputs) {
      Long expected = null;
      try {
        expected = timestampMicrosFromJdk(input, format, formatter, zoneId);
      } catch (DateTimeException ignored) {
        // Malformed rows remain null, independently of arithmetic-overflow handling.
      } catch (ArithmeticException overflow) {
        if (checkOverflow) {
          try (ColumnVector column = ColumnVector.fromStrings(input)) {
            ArithmeticException error = Assertions.assertThrows(ArithmeticException.class, () -> {
              try (ColumnVector ignored = parse.apply(column)) {
                // Close an unexpected result before the assertion fails.
              }
            });
            assertEquals(ArithmeticException.class, error.getClass());
            assertEquals("long overflow", error.getMessage());
          }
          continue;
        }
      }
      nonOverflowInputs.add(input);
      expectedValues.add(expected);
    }
    try (ColumnVector column = ColumnVector.fromStrings(nonOverflowInputs.toArray(new String[0]));
        ColumnVector actual = parse.apply(column);
        HostColumnVector host = actual.copyToHost()) {
      assertEquals(expectedValues.size(), host.getRowCount());
      for (int i = 0; i < expectedValues.size(); ++i) {
        Long value = host.isNull(i) ? null : host.getLong(i);
        assertEquals(expectedValues.get(i), value,
            format + " zone: " + zoneId + " input: " + nonOverflowInputs.get(i));
      }
    }
  }

  private static DateTimeFormatter timestampFormatter(String format) {
    // Spark replaces yyyy with proleptic uuuu before building its strict Java formatter.
    String pattern = format.replace("yyyy", "uuuu");
    DateTimeFormatterBuilder builder = new DateTimeFormatterBuilder().parseCaseInsensitive();
    int previousEnd = 0;
    for (int start = pattern.indexOf('S'); start >= 0;
        start = pattern.indexOf('S', previousEnd)) {
      int end = start;
      while (end < pattern.length() && pattern.charAt(end) == 'S') {
        ++end;
      }
      // Spark's DateTimeFormatterHelper accepts 1..N fractional digits, unlike the
      // fixed width used by DateTimeFormatter.ofPattern under strict resolution.
      builder.appendPattern(pattern.substring(previousEnd, start))
          .appendFraction(ChronoField.NANO_OF_SECOND, 1, end - start, false);
      previousEnd = end;
    }
    builder.appendPattern(pattern.substring(previousEnd));
    return builder.toFormatter(Locale.US).withResolverStyle(ResolverStyle.STRICT);
  }

  private static Long timestampMicrosFromJdk(String input, String format,
      DateTimeFormatter formatter, ZoneId zoneId) {
    if (input == null) {
      return null;
    }
    Instant parsed = format.contains("X")
        ? OffsetDateTime.parse(input, formatter).toInstant()
        : LocalDateTime.parse(input, formatter).atZone(zoneId).toInstant();
    return Math.addExact(Math.multiplyExact(parsed.getEpochSecond(), 1_000_000L),
        parsed.getNano() / 1000);
  }

  @Test
  void parseTimestampWithFormat_reorderedAndTruncatedParts() {
    for (String[] sample : new String[][]{
        {"SSS/yyyy-MM-dd HH:mm:ssXXX", "123/2024-01-02 03:04:05+08:30"},
        {"XXX/yyyy-MM-dd HH:mm:ss.SSS", "+08:30/2024-01-02 03:04:05.123"},
        {"HHmmss/yyyyMMdd.SSSXX", "030405/20240102.123+0830"},
        {"MM-dd-yyyy HH:mm:ss.SSS", "01-02-2024 03:04:05.123"}}) {
      String format = sample[0];
      String complete = sample[1];
      Assertions.assertNotNull(timestampMicrosFromJdk(
          complete, format, timestampFormatter(format), ZoneOffset.UTC));
      List<String> inputs = new ArrayList<>(Arrays.asList(null, complete + "tail"));
      for (int length = 0; length <= complete.length(); ++length) {
        inputs.add(complete.substring(0, length));
      }
      assertParsedTimestampAgainstJdk(inputs, format);
      for (String zone : new String[]{"UTC", "America/New_York"}) {
        assertParsedTimestampCheckedAgainstJdk(inputs, format, ZoneId.of(zone));
      }
    }
  }

  @Test
  void parseTimestampWithFormat_extendedTokensRequireCorrected() {
    for (String[] sample : new String[][]{
        {"2024-01-01 00:00:00.123", "yyyy-MM-dd HH:mm:ss.SSS"},
        {"2024-01-01 00:00:00Z", "yyyy-MM-dd HH:mm:ssXXX"},
        {"2024-01-01T00:00:00", "yyyy-MM-dd'T'HH:mm:ss"}}) {
      try (ColumnVector input = ColumnVector.fromStrings(sample[0])) {
        for (int policy : new int[]{CastStrings.TIME_PARSER_POLICY_LEGACY,
            CastStrings.TIME_PARSER_POLICY_EXCEPTION}) {
          CudfException error = Assertions.assertThrows(CudfException.class, () -> {
            try (ColumnVector ignored = CastStrings.parseTimestampWithFormat(input, sample[1],
                policy)) {
              // Close an unexpected successful result before assertThrows reports a failure.
            }
          });
          assertEquals(CudfException.class, error.getClass());
        }
      }
    }
    try (ColumnVector input = ColumnVector.fromStrings("2024-01-01 00:00:00.123")) {
      for (String format : new String[]{"yyyy-MM-dd'T'HH:mm:ssXXXX",
          "yyyy-MM-dd'Q'HH:mm:ss", "yyyy-MM-dd HH:mm:ss.SSSSSSSSSS"}) {
        CudfException error = Assertions.assertThrows(CudfException.class,
            () -> CastStrings.parseTimestampWithFormat(input, format, false));
        assertEquals(CudfException.class, error.getClass());
      }
    }
  }

  @Test
  void parseTimestampWithFormat_correctedMMyyyyAndMMddyyyy() {
    // MMyyyy: 2-digit month then 4-digit year, no separator. Day defaults to 1.
    // Compiler treats both digit fields as packed (exact width) since they abut.
    assertParsedTimestamp(
        new String[]{"052024", "5052024", "12024"},
        "MMyyyy", false,
        new Long[]{expectedUs(2024, 5, 1, 0, 0, 0), null, null});

    // MM-dd-yyyy
    assertParsedTimestamp(
        new String[]{"05-06-2024", "5-6-2024"},
        "MM-dd-yyyy", false,
        new Long[]{expectedUs(2024, 5, 6, 0, 0, 0), null});

    // Day-first and slash-separated corrected formats.
    assertParsedTimestamp(
        new String[]{"06/05/2024", "6/05/2024", "06/5/2024"},
        "dd/MM/yyyy", false,
        new Long[]{expectedUs(2024, 5, 6, 0, 0, 0), null, null});
    assertParsedTimestamp(
        new String[]{"05/06/2024", "5/06/2024", "05/6/2024"},
        "MM/dd/yyyy", false,
        new Long[]{expectedUs(2024, 5, 6, 0, 0, 0), null, null});
  }

  @Test
  void parseTimestampWithFormat_legacyWhitespaceFold() {
    long y2024_05_06 = expectedUs(2024, 5, 6, 0, 0, 0);

    // LEGACY yyyy-MM-dd: variable-width fields, [ \t] skipped before each numeric field, and
    // any text after the pattern ignored.
    assertParsedTimestamp(
        new String[]{
            "2024-05-06",
            "2024-5-6",
            "2024- 05- 06",     // [ \t] skipped before month/day
            "2024-\t05-\t06",   // tabs skipped too
            "2024  -05-06",     // whitespace before the '-' literal is NOT skipped
            " 2024-05-06 ",     // space skipped before year, trailing space ignored
            "2024-05-06xxx",    // legacy trailing text ignored
            "2024-05-061",      // the terminal day reads 061, which is invalid
            "\n2024-05-06",     // the year field skips only space and tab
            // SimpleDateFormat skips only ' '/'\t', so other leading control bytes reject on CPU.
            "\r2024-05-06",
            "\f2024-05-06",
            "\u000B2024-05-06",
            "\b2024-05-06",
            null,
        },
        "yyyy-MM-dd", true,
        new Long[]{y2024_05_06, y2024_05_06, y2024_05_06, y2024_05_06,
                    null, y2024_05_06, y2024_05_06, null, null,
                    null, null, null, null, null});
  }

  @Test
  void parseTimestampWithFormat_legacyPackedAndDateTime() {
    long ts = expectedUs(2024, 12, 31, 23, 59, 58);

    // yyyyMMdd packed: year and month obey their pattern widths because another numeric field
    // follows, while the terminal day is variable-width under SimpleDateFormat.
    assertParsedTimestamp(
        new String[]{"20240506", "2024101", "202410001", "2024050", "202411", "20241",
                     "202405061", "20240506 ", " 20240506 "},
        "yyyyMMdd", true,
        new Long[]{expectedUs(2024, 5, 6, 0, 0, 0),
                    expectedUs(2024, 10, 1, 0, 0, 0),
                    expectedUs(2024, 10, 1, 0, 0, 0),
                    null, null, null, null,
                    expectedUs(2024, 5, 6, 0, 0, 0), null});

    // A packed run can start with a non-year field. A leading space consumes part of the
    // month's two-character window, so Spark 3.5.7 CPU returns null for " 05062024 ".
    assertParsedTimestamp(new String[]{"05062024", " 05062024 ", "05062024 ", null},
        "MMddyyyy", true,
        new Long[]{expectedUs(2024, 5, 6, 0, 0, 0), null, expectedUs(2024, 5, 6, 0, 0, 0),
                    null});

    // yyyyMMdd HH:mm:ss: 'T' separator rejected (literal space matches only ' ').
    assertParsedTimestamp(
        new String[]{"20241231 23:59:58", "20241231T23:59:58", "20241231 23:59:58Z"},
        "yyyyMMdd HH:mm:ss", true,
        new Long[]{ts, null, ts});

    // Slash-separated legacy timestamp path.
    assertParsedTimestamp(
        new String[]{"2024/12/31 23:59:58", "2024/12/31T23:59:58", "2024/12/31 23:59:58Z"},
        "yyyy/MM/dd HH:mm:ss", true,
        new Long[]{ts, null, ts});
  }

  @Test
  void parseTimestampWithFormat_legacyPackedVariableWidth() {
    assertParsedTimestamp(
        new String[]{"12024", "1224", "124", "012024", "1200024", "1212345",
                     "120000012345", "12024x"},
        "MMyyyy", true,
        new Long[]{expectedUs(24, 12, 1, 0, 0, 0),
                    expectedUs(24, 12, 1, 0, 0, 0),
                    expectedUs(4, 12, 1, 0, 0, 0),
                    expectedUs(2024, 1, 1, 0, 0, 0),
                    expectedUs(24, 12, 1, 0, 0, 0),
                    expectedUs(12345, 12, 1, 0, 0, 0),
                    expectedUs(12345, 12, 1, 0, 0, 0),
                    expectedUs(24, 12, 1, 0, 0, 0)});
  }

  @Test
  void parseTimestampWithFormat_legacyPackedWhitespaceUsesRawFieldWidth() {
    long y2024_05_06 = expectedUs(2024, 5, 6, 0, 0, 0);
    assertParsedTimestamp(
        new String[]{"202405 06", "202405\t06", "2024 506", "2024\t506", "20245 06",
                     "2024  506", " 2020506"},
        "yyyyMMdd", true,
        new Long[]{y2024_05_06, y2024_05_06, y2024_05_06, y2024_05_06, y2024_05_06,
                   null, expectedUs(202, 5, 6, 0, 0, 0)});
    assertParsedTimestamp(
        new String[]{"12 024", "12\t024", "1 2024", "1\t2024", " 12024", "  12024"},
        "MMyyyy", true,
        new Long[]{expectedUs(24, 12, 1, 0, 0, 0), expectedUs(24, 12, 1, 0, 0, 0),
                   expectedUs(2024, 1, 1, 0, 0, 0), expectedUs(2024, 1, 1, 0, 0, 0),
                   expectedUs(2024, 1, 1, 0, 0, 0), null});
    assertParsedTimestamp(
        new String[]{"202405 06", "2024 506"},
        "yyyyMMdd", false,
        new Long[]{null, null});
    assertParsedTimestamp(
        new String[]{"12 024", " 12024"},
        "MMyyyy", false,
        new Long[]{null, null});
  }

  @Test
  void parseTimestampWithFormat_legacyDelimitedFieldsAreVariableWidth() {
    assertParsedTimestamp(
        new String[]{"24-1-1", "0024-1-1", "20245-005-0001", "0000012345-1-1"},
        "yyyy-MM-dd", true,
        new Long[]{expectedUs(24, 1, 1, 0, 0, 0),
                    expectedUs(24, 1, 1, 0, 0, 0),
                    expectedUs(20245, 5, 1, 0, 0, 0),
                    expectedUs(12345, 1, 1, 0, 0, 0)});
  }

  @Test
  void parseTimestampWithFormat_legacyRejectsYearZero() {
    // Non-lenient SimpleDateFormat rejects year-of-era 0 for packed and delimited fields alike.
    assertParsedTimestamp(
        new String[]{"010", "01000", "010000", "011"},
        "MMyyyy", true,
        new Long[]{null, null, null, expectedUs(1, 1, 1, 0, 0, 0)});
    assertParsedTimestamp(
        new String[]{"00000101", "00010101"},
        "yyyyMMdd", true,
        new Long[]{null, expectedUs(1, 1, 1, 0, 0, 0)});
    assertParsedTimestamp(
        new String[]{"0000-01-01", "0-01-01", "0000000000-1-1"},
        "yyyy-MM-dd", true,
        new Long[]{null, null, null});
    // Neither parser accepts these rows, so EXCEPTION returns null instead of a disagreement.
    assertParsedTimestamp(
        new String[]{"010", "01000"},
        "MMyyyy", CastStrings.TIME_PARSER_POLICY_EXCEPTION,
        new Long[]{null, null});
  }

  @Test
  void parseTimestampWithFormat_legacyPackedWindowMustFitInput() {
    // SimpleDateFormat rejects a packed field whose raw window extends past the input.
    long y2 = expectedUs(2, 1, 1, 0, 0, 0);
    assertParsedTimestamp(
        new String[]{"2 1", "2 01", "  2 1", "20241"},
        "yyyyMM", true,
        new Long[]{null, y2, y2, expectedUs(2024, 1, 1, 0, 0, 0)});
    assertParsedTimestamp(new String[]{"3 2"}, "yyyydd", true, new Long[]{null});
    assertParsedTimestamp(new String[]{"8\t2"}, "yyyyHH", true, new Long[]{null});
    assertParsedTimestamp(
        new String[]{"2 1"}, "yyyyMM", CastStrings.TIME_PARSER_POLICY_EXCEPTION,
        new Long[]{null});
  }

  @Test
  void parseTimestampWithFormat_legacyNarrowsLongFieldsLikeIntValue() {
    // SimpleDateFormat parses a variable-width field as a long and keeps its low 32 bits. Values
    // that wrap negative, or exceed the long range, are rejected.
    long y2024 = expectedUs(2024, 1, 1, 0, 0, 0);
    assertParsedTimestamp(
        new String[]{"4294969320-1-1", "00000000004294969320-1-1", "2024-1-4294967297",
                     "2147483648-1-1", "9223372036854775807-1-1", "9223372036854777832-1-1",
                     "99999999999999999999-1-1", "4294967296-1-1", "9223372032559810536-1-1"},
        "yyyy-MM-dd", true,
        new Long[]{y2024, y2024, y2024, null, null, null, null, null, y2024});
    assertParsedTimestamp(
        new String[]{"2024054294967297", "014294969320"},
        "yyyyMMdd", true,
        new Long[]{expectedUs(2024, 5, 1, 0, 0, 0), null});
    assertParsedTimestamp(
        new String[]{"014294969320"},
        "MMyyyy", true,
        new Long[]{y2024});
    assertParsedTimestamp(
        new String[]{"2024-01-01 4294967306:00:00"},
        "yyyy-MM-dd HH:mm:ss", true,
        new Long[]{expectedUs(2024, 1, 1, 10, 0, 0)});
    CastException error = assertExceptionPolicyDisagreement("4294969320-01-01", "yyyy-MM-dd");
    Assertions.assertTrue(error.isTimeParserPolicyDisagreement());
    // The largest long below 2^63 whose low 32 bits are 2024.
    error = assertExceptionPolicyDisagreement("9223372032559810536-01-01", "yyyy-MM-dd");
    Assertions.assertTrue(error.isTimeParserPolicyDisagreement());
  }

  @Test
  void parseTimestampWithFormat_rejectsTwoDigitYearPatterns() {
    try (ColumnVector in = ColumnVector.fromStrings("24")) {
      for (String format : new String[]{"y", "yy", "yy-MM"}) {
        for (int policy : new int[]{CastStrings.TIME_PARSER_POLICY_CORRECTED,
                                    CastStrings.TIME_PARSER_POLICY_LEGACY,
                                    CastStrings.TIME_PARSER_POLICY_EXCEPTION}) {
          Assertions.assertThrows(CudfException.class,
              () -> CastStrings.parseTimestampWithFormat(in, format, policy));
        }
      }
    }
  }

  @Test
  void parseTimestampWithFormat_threeLetterYearRequiresLegacy() {
    // DateTimeFormatter reads yyy as a 3- to 19-digit year; SimpleDateFormat reads any width.
    try (ColumnVector in = ColumnVector.fromStrings("2024-05-06")) {
      for (int policy : new int[]{CastStrings.TIME_PARSER_POLICY_CORRECTED,
                                  CastStrings.TIME_PARSER_POLICY_EXCEPTION}) {
        Assertions.assertThrows(CudfException.class,
            () -> CastStrings.parseTimestampWithFormat(in, "yyy-MM-dd", policy));
      }
    }
    assertParsedTimestamp(new String[]{"2024-05-06", "20245-05-06"}, "yyy-MM-dd", true,
        new Long[]{expectedUs(2024, 5, 6, 0, 0, 0), expectedUs(20245, 5, 6, 0, 0, 0)});
  }

  @Test
  void parseTimestampWithFormat_legacyYearsPastTimestampRangeAreNull() {
    // Known deviation: Spark CPU LEGACY fails these rows with ArithmeticException from
    // millisToMicros. EXCEPTION matches Spark: neither parser accepts them, so the result is null.
    assertParsedTimestamp(
        new String[]{"294247-01-01", "294248-01-01", "300000-01-01", "300001-01-01"},
        "yyyy-MM-dd", true,
        new Long[]{expectedUs(294247, 1, 1, 0, 0, 0), null, null, null});
    assertParsedTimestamp(
        new String[]{"300000-01-01"},
        "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_EXCEPTION,
        new Long[]{null});
    CastException error = assertExceptionPolicyDisagreement("294247-01-01", "yyyy-MM-dd");
    Assertions.assertTrue(error.isTimeParserPolicyDisagreement());
    // With failOnError, LEGACY reports the out-of-range date as invalid input.
    try (ColumnVector in = ColumnVector.fromStrings("2024-05-06", "294248-01-01")) {
      CastException invalid = Assertions.assertThrows(CastException.class,
          () -> CastStrings.parseTimestampWithFormat(
              in, "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_LEGACY, true));
      Assertions.assertEquals(1, invalid.getRowWithError());
      Assertions.assertFalse(invalid.isTimeParserPolicyDisagreement());
    }
  }

  @Test
  void parseTimestampWithFormat_legacyDayFirstFormats() {
    long y2024_05_06 = expectedUs(2024, 5, 6, 0, 0, 0);
    assertParsedTimestamp(
        new String[]{"06-05-2024", "6-5-2024", "6- 5-2024", "06-05-2024x",
                     "06-05-  2024"},  // [ \t] skipped before a mid-format year field too
        "dd-MM-yyyy", true,
        new Long[]{y2024_05_06, y2024_05_06, y2024_05_06, y2024_05_06, y2024_05_06});
    assertParsedTimestamp(
        new String[]{"06/05/2024", "6/5/2024", "6/ 5/2024", "06/05/2024x"},
        "dd/MM/yyyy", true,
        new Long[]{y2024_05_06, y2024_05_06, y2024_05_06, y2024_05_06});
  }

  @Test
  void parseTimestampWithFormat_legacyLowerMmIsMinute() {
    // SimpleDateFormat reads lowercase mm as minute. yyyymmdd / yyyy-mm-dd parse the middle
    // 2 digits as minute-of-hour and produce a 00:mm:00 time on day 1 of January.
    long y2024_min41_day12 = expectedUs(2024, 1, 12, 0, 41, 0);
    assertParsedTimestamp(
        new String[]{"20244112", "20240812", "20246012", "20240199", "20240131"},
        "yyyymmdd", true,
        new Long[]{y2024_min41_day12,
                    expectedUs(2024, 1, 12, 0, 8, 0),
                    null,                                  // minute=60 rejected
                    null,                                  // day=99 rejected
                    expectedUs(2024, 1, 31, 0, 1, 0)});

    assertParsedTimestamp(
        new String[]{"2024-41-12", "2024-8-12", "2024-60-12", "2024-01-99"},
        "yyyy-mm-dd", true,
        new Long[]{y2024_min41_day12,
                    expectedUs(2024, 1, 12, 0, 8, 0),
                    null,
                    null});
  }

  @Test
  void parseTimestampWithFormat_invalidCalendarDates() {
    assertParsedTimestamp(
        new String[]{"2024-02-29", "2023-02-29", "2024-04-31", "2024-13-01"},
        "yyyy-MM-dd", false,
        new Long[]{expectedUs(2024, 2, 29, 0, 0, 0), null, null, null});
  }

  @Test
  void parseTimestampWithFormat_correctedOutOfRangeTime() {
    // CORRECTED mode: hour/minute/second range checks must reject overflow, including the
    // hour=24/minute=60/second=60 boundaries that look digit-shaped to the walker but are
    // wall-clock-invalid.
    assertParsedTimestamp(
        new String[]{
            "2024-05-06 24:00:00",
            "2024-05-06 23:60:00",
            "2024-05-06 23:59:60",
            "2024-05-06 99:00:00",
        },
        "yyyy-MM-dd HH:mm:ss", false,
        new Long[]{null, null, null, null});
  }

  @Test
  void parseTimestampWithFormat_legacyMultiTabFold() {
    // skip_ht_whitespace loops, so a whole run of tabs/spaces before a numeric field is consumed.
    long y2024_05_06 = expectedUs(2024, 5, 6, 0, 0, 0);
    assertParsedTimestamp(
        new String[]{"2024-\t\t05-\t \t06", "2024/  05/\t\t06"},
        "yyyy-MM-dd", true,
        new Long[]{y2024_05_06, null});
    assertParsedTimestamp(
        new String[]{"2024/  05/\t\t06"},
        "yyyy/MM/dd", true,
        new Long[]{y2024_05_06});
  }

  @Test
  void parseTimestampWithFormat_legacyWhitespaceBeforeEveryField() {
    // LEGACY skips [ \t] before each numeric field, so whitespace runs after the separator and
    // after ':' parse; whitespace before a literal, and a tab/'T' separator, still fail.
    long ts = expectedUs(1999, 12, 31, 11, 59, 59);
    assertParsedTimestamp(
        new String[]{
            "1999-12-31 11:59:59",     // single space
            "1999-12-31  11:59:59",    // double space after separator
            "1999-12-31   11:59:59",   // triple space
            "1999-12-31 \t 11:59:59",  // mixed space/tab run after separator
            "1999-12-31 11: 59: 59",   // whitespace after ':' before minute/second
            " 1999-12-31 11:59:59 ",   // space skipped before year, trailing space ignored
            "1999-12-31\t11:59:59",    // tab separator rejected (literal space != '\t')
            "1999-12-31T11:59:59",     // 'T' separator rejected (literal space != 'T')
            "1999-12-31 11 :59:59",    // whitespace before ':' literal rejected
        },
        "yyyy-MM-dd HH:mm:ss", true,
        new Long[]{ts, ts, ts, ts, ts, ts, null, null, null});
  }

  @Test
  void parseTimestampWithFormat_correctedSingleSeparatorOnly() {
    // CORRECTED keeps DateTimeFormatter semantics: exactly one separator, no whitespace fold,
    // and no leading whitespace (CORRECTED does not trim).
    long ts = expectedUs(1999, 12, 31, 11, 59, 59);
    assertParsedTimestamp(
        new String[]{"1999-12-31 11:59:59", "1999-12-31  11:59:59", "1999-12-31 11: 59:59",
                     "\n1999-12-31 11:59:59", " 1999-12-31 11:59:59"},
        "yyyy-MM-dd HH:mm:ss", false,
        new Long[]{ts, null, null, null, null});
  }

  @Test
  void parseTimestampWithFormat_integerPolicies() {
    long y2024_05_06 = expectedUs(2024, 5, 6, 0, 0, 0);
    assertParsedTimestamp(
        new String[]{"2024-05-06"}, "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_CORRECTED,
        new Long[]{y2024_05_06});
    assertParsedTimestamp(
        new String[]{"2024-5-6"}, "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_LEGACY,
        new Long[]{y2024_05_06});
  }

  @Test
  void parseTimestampWithFormat_exceptionPolicyCorrectedSuccessReturnsResult() {
    try (ColumnVector dateInput = ColumnVector.fromStrings("2024-05-06", null);
        ColumnVector dateActual = CastStrings.parseTimestampWithFormat(
            dateInput, "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_EXCEPTION);
        ColumnVector dateExpected = ColumnVector.timestampMicroSecondsFromBoxedLongs(
            expectedUs(2024, 5, 6, 0, 0, 0), null);
        ColumnVector timestampInput = ColumnVector.fromStrings("1999-12-31 11:59:59");
        ColumnVector timestampActual = CastStrings.parseTimestampWithFormat(timestampInput,
            "yyyy-MM-dd HH:mm:ss", CastStrings.TIME_PARSER_POLICY_EXCEPTION);
        ColumnVector timestampExpected = ColumnVector.timestampMicroSecondsFromBoxedLongs(
            expectedUs(1999, 12, 31, 11, 59, 59))) {
      AssertUtils.assertColumnsAreEqual(dateExpected, dateActual);
      AssertUtils.assertColumnsAreEqual(timestampExpected, timestampActual);
    }
  }

  @Test
  void parseTimestampWithFormat_exceptionPolicyCorrectedFailureLegacySuccessThrows() {
    // These cases are parser disagreements in Spark 3.3 through 4.1: the strict corrected parser
    // rejects them, while java.text.SimpleDateFormat accepts them.
    String[][] cases = {
        {"yyyy-MM-dd", "2024-05-06xxx"},
        {"yyyy-MM-dd", "2024-05-06\u0000x"},
        {"yyyy-MM-dd", " 2024-05-06 "},
        {"yyyy-MM-dd", "2024- 05- 06"},
        {"yyyy-MM-dd HH:mm:ss", "1999-12-31  11:59:59"},
        {"yyyy-MM-dd", "24-1-1"},
        {"yyyy/MM/dd", "2024/5/6"},
        {"yyyyMMdd", "2024101"},
        {"yyyyMMdd", "202410001"},
        {"yyyyMMdd", "202405 06"},
        {"yyyyMMdd", "2024 506"},
        {"MMyyyy", "12024"},
        {"MMyyyy", "1224"},
        {"MMyyyy", "124"},
        {"MMyyyy", "1212345"},
        {"MMyyyy", "12 024"},
        {"MMyyyy", " 12024"}
    };
    for (String[] testCase : cases) {
      CastException error = assertExceptionPolicyDisagreement(testCase[1], testCase[0]);
      Assertions.assertEquals(0, error.getRowWithError());
      Assertions.assertEquals(testCase[1], error.getStringWithError());
      Assertions.assertTrue(error.isTimeParserPolicyDisagreement());
    }
  }

  @Test
  void parseTimestampWithFormat_packedWhitespaceDisagreesWithFailOnError() {
    try (ColumnVector in = ColumnVector.fromStrings("202405 06")) {
      CastException error = Assertions.assertThrows(CastException.class,
          () -> CastStrings.parseTimestampWithFormat(
              in, "yyyyMMdd", CastStrings.TIME_PARSER_POLICY_EXCEPTION, true));
      Assertions.assertTrue(error.isTimeParserPolicyDisagreement());
    }
  }

  @Test
  void parseTimestampWithFormat_exceptionPolicyBothParsersFailUsesCorrectedNullBehavior() {
    // Spark returns null for these inputs under EXCEPTION when ANSI is disabled: either both
    // parsers reject the input, or the corrected parser returns an invalid-date result without
    // raising the parse exception that triggers Spark's legacy fallback.
    try (ColumnVector dateInput = ColumnVector.fromStrings(
            "invalid", "2024/05/06", "2024-05-061", "2023-02-29", "2024-13-01", null);
        ColumnVector dateActual = CastStrings.parseTimestampWithFormat(
            dateInput, "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_EXCEPTION);
        ColumnVector dateExpected = ColumnVector.timestampMicroSecondsFromBoxedLongs(
            null, null, null, null, null, null);
        ColumnVector timestampInput = ColumnVector.fromStrings(
            "invalid", "1999-12-31 25:61:61");
        ColumnVector timestampActual = CastStrings.parseTimestampWithFormat(timestampInput,
            "yyyy-MM-dd HH:mm:ss", CastStrings.TIME_PARSER_POLICY_EXCEPTION);
        ColumnVector timestampExpected =
            ColumnVector.timestampMicroSecondsFromBoxedLongs(null, null)) {
      AssertUtils.assertColumnsAreEqual(dateExpected, dateActual);
      AssertUtils.assertColumnsAreEqual(timestampExpected, timestampActual);
    }
  }

  @Test
  void parseTimestampWithFormat_exceptionPolicyReportsFirstDisagreement() {
    try (ColumnVector in = ColumnVector.fromStrings(
        "2024-05-06", "invalid", "2024-05-06xxx", " 2024-05-07 ")) {
      CastException error = Assertions.assertThrows(
          CastException.class,
          () -> CastStrings.parseTimestampWithFormat(
              in, "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_EXCEPTION));
      Assertions.assertEquals(2, error.getRowWithError());
      Assertions.assertEquals("2024-05-06xxx", error.getStringWithError());
    }
  }

  @Test
  void parseTimestampWithFormat_exceptionPolicyLeavesNonAsciiRowsToCaller() {
    // SimpleDateFormat reads any Unicode decimal digit, so callers check rows with multi-byte
    // characters on the JVM. Spark returns null for the first row, where LEGACY reads the day as
    // 39, and raises the upgrade error for the others; the caller decides all of them.
    try (ColumnVector in = ColumnVector.fromStrings(
            "2024-05-3\uff19", "2024-05-06\u00e9", "2024-05-06\ud83d\ude00",
            "\uff12\uff10\uff12\uff14-05-06");
        ColumnVector actual = CastStrings.parseTimestampWithFormat(
            in, "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_EXCEPTION);
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(
            null, null, null, null)) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }
    try (ColumnVector in = ColumnVector.fromStrings(
        "2024-05-3\uff19", "2024-05-06\u00e9", "2024-05-06xxx")) {
      CastException error = Assertions.assertThrows(CastException.class,
          () -> CastStrings.parseTimestampWithFormat(
              in, "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_EXCEPTION));
      Assertions.assertEquals(2, error.getRowWithError());
      Assertions.assertTrue(error.isTimeParserPolicyDisagreement());
    }
    try (ColumnVector in = ColumnVector.fromStrings("2024053\uff19", "20240506xxx")) {
      CastException error = Assertions.assertThrows(CastException.class,
          () -> CastStrings.parseTimestampWithFormat(
              in, "yyyyMMdd", CastStrings.TIME_PARSER_POLICY_EXCEPTION, true));
      Assertions.assertEquals(0, error.getRowWithError());
      Assertions.assertFalse(error.isTimeParserPolicyDisagreement());
    }
  }

  // ASCII text followed by raw bytes, which need not form valid UTF-8.
  private static byte[] withRawBytes(String ascii, int... bytes) {
    byte[] prefix = ascii.getBytes(java.nio.charset.StandardCharsets.US_ASCII);
    byte[] result = Arrays.copyOf(prefix, prefix.length + bytes.length);
    for (int i = 0; i < bytes.length; ++i) {
      result[prefix.length + i] = (byte) bytes[i];
    }
    return result;
  }

  @Test
  void parseTimestampWithFormat_exceptionPolicyReportsStrayUtf8LeadBytes() {
    // A lead byte without continuation bytes decodes to U+FFFD on the JVM, which
    // SimpleDateFormat reads as a non-digit with JDK 9+ default locale data
    // (NVIDIA/cudf-spark#16433 covers JDK 8). The caller does not check such a row because its
    // byte count equals its character count, so the parser decides it.
    byte[][] trailing = {
        withRawBytes("2024-05-06", 0xC3),
        withRawBytes("2024-05-06", 0xFF),
        withRawBytes("2024-05-06 Montr", 0xE9, 'a', 'l'),
    };
    for (byte[] row : trailing) {
      try (ColumnVector in = ColumnVector.fromUTF8Strings(withRawBytes("2024-05-06"), row)) {
        CastException error = Assertions.assertThrows(CastException.class,
            () -> CastStrings.parseTimestampWithFormat(
                in, "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_EXCEPTION));
        Assertions.assertEquals(1, error.getRowWithError());
        Assertions.assertTrue(error.isTimeParserPolicyDisagreement());
      }
    }
    // LEGACY reads day 0 from "0" + U+FFFD, so neither parser accepts the row.
    try (ColumnVector in = ColumnVector.fromUTF8Strings(withRawBytes("2024-05-0", 0xC3));
        ColumnVector actual = CastStrings.parseTimestampWithFormat(
            in, "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_EXCEPTION);
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(
            new Long[]{null})) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }
  }

  @Test
  void parseTimestampWithFormat_legacyIgnoresTextAfterLiteral() {
    // SimpleDateFormat.parse(String) ignores any text after the pattern, digits included.
    assertParsedTimestamp(
        new String[]{"2024-05-06 1", "2024-05-06 x", "2024-05-06"},
        "yyyy-MM-dd ", true,
        new Long[]{expectedUs(2024, 5, 6, 0, 0, 0), expectedUs(2024, 5, 6, 0, 0, 0), null});
    assertParsedTimestamp(new String[]{"03:04 5"}, "HH:mm ", true,
        new Long[]{expectedUs(1970, 1, 1, 3, 4, 0)});
    CastException error = assertExceptionPolicyDisagreement("2024-05-06 1", "yyyy-MM-dd ");
    Assertions.assertTrue(error.isTimeParserPolicyDisagreement());
  }

  @Test
  void parseTimestampWithFormat_legacyLeadingNewlineLiteral() {
    // A newline in the pattern matches a newline in the input, as in SimpleDateFormat.
    long y2024_05_06 = expectedUs(2024, 5, 6, 0, 0, 0);
    assertParsedTimestamp(new String[]{"\n2024-05-06"}, "\nyyyy-MM-dd", true,
        new Long[]{y2024_05_06});
    assertParsedTimestamp(new String[]{" \n2024-05-06"}, " \nyyyy-MM-dd", true,
        new Long[]{y2024_05_06});
    CastException error = assertExceptionPolicyDisagreement("\n2024-5-06", "\nyyyy-MM-dd");
    Assertions.assertTrue(error.isTimeParserPolicyDisagreement());
  }

  @Test
  void parseTimestampWithFormat_failOnErrorDistinguishesFirstInvalidFromDisagreement() {
    String[][] cases = {
        {"2024-05-06", "invalid", "2024-05-06xxx"},
        {"2024-05-06", "2024-05-06xxx", "invalid"}
    };
    boolean[] expectedDisagreement = {false, true};
    for (int i = 0; i < cases.length; ++i) {
      try (ColumnVector in = ColumnVector.fromStrings(cases[i])) {
        CastException error = Assertions.assertThrows(CastException.class,
            () -> CastStrings.parseTimestampWithFormat(
                in, "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_EXCEPTION, true));
        Assertions.assertEquals(1, error.getRowWithError());
        Assertions.assertEquals(cases[i][1], error.getStringWithError());
        Assertions.assertEquals(expectedDisagreement[i], error.isTimeParserPolicyDisagreement());
      }
    }
  }

  @Test
  void parseTimestampWithFormat_exceptionPolicyReportsSliceRelativeRow() {
    try (ColumnVector full = ColumnVector.fromStrings(
            "outside", "2024-05-06", "2024-05-06xxx", " 2024-05-07 ");
        ColumnVector in = full.subVector(1, 4)) {
      CastException error = Assertions.assertThrows(
          CastException.class,
          () -> CastStrings.parseTimestampWithFormat(
              in, "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_EXCEPTION));
      Assertions.assertEquals(1, error.getRowWithError());
      Assertions.assertEquals("2024-05-06xxx", error.getStringWithError());
    }
  }

  @Test
  void parseTimestampWithFormat_exceptionPolicyReportsFirstDisagreementAcrossBlocks() {
    String[] inputs = new String[4096];
    Arrays.fill(inputs, "invalid");
    inputs[17] = "2024-05-06xxx";
    inputs[4095] = " 2024-05-07 ";
    try (ColumnVector in = ColumnVector.fromStrings(inputs)) {
      CastException error = Assertions.assertThrows(
          CastException.class,
          () -> CastStrings.parseTimestampWithFormat(
              in, "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_EXCEPTION));
      Assertions.assertEquals(17, error.getRowWithError());
      Assertions.assertEquals(inputs[17], error.getStringWithError());
    }
  }

  @Test
  void parseTimestampWithFormat_failOnErrorReportsSliceRelativeRow() {
    String[][] cases = {
        {"outside", "2024-05-06", "invalid", "2024-05-06xxx"},
        {"outside", "2024-05-06", "2024-05-06xxx", "invalid"}
    };
    boolean[] expectedDisagreement = {false, true};
    for (int i = 0; i < cases.length; ++i) {
      try (ColumnVector full = ColumnVector.fromStrings(cases[i]);
          ColumnVector in = full.subVector(1, 4)) {
        CastException error = Assertions.assertThrows(CastException.class,
            () -> CastStrings.parseTimestampWithFormat(
                in, "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_EXCEPTION, true));
        Assertions.assertEquals(1, error.getRowWithError());
        Assertions.assertEquals(cases[i][2], error.getStringWithError());
        Assertions.assertEquals(expectedDisagreement[i], error.isTimeParserPolicyDisagreement());
      }
    }
  }

  @Test
  void parseTimestampWithFormat_failOnErrorReportsFirstErrorAcrossBlocks() {
    int numRows = 1 << 16;
    int[][] rows = {{1000, 60000}, {60000, 1000}};  // {invalid row, disagreement row}
    for (int[] errorRows : rows) {
      String[] inputs = new String[numRows];
      Arrays.fill(inputs, "2024-05-06");
      inputs[errorRows[0]] = "invalid";
      inputs[errorRows[1]] = "2024-05-06xxx";
      try (ColumnVector in = ColumnVector.fromStrings(inputs)) {
        CastException error = Assertions.assertThrows(CastException.class,
            () -> CastStrings.parseTimestampWithFormat(
                in, "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_EXCEPTION, true));
        Assertions.assertEquals(1000, error.getRowWithError());
        Assertions.assertEquals(errorRows[1] == 1000, error.isTimeParserPolicyDisagreement());
      }
    }
  }

  @Test
  void parseTimestampWithFormat_failOnErrorReportsInvalidInput() {
    int[] policies = {
        CastStrings.TIME_PARSER_POLICY_CORRECTED,
        CastStrings.TIME_PARSER_POLICY_LEGACY,
        CastStrings.TIME_PARSER_POLICY_EXCEPTION
    };
    for (int policy : policies) {
      try (ColumnVector in = ColumnVector.fromStrings(null, "invalid", "2024-05-06")) {
        CastException error = Assertions.assertThrows(
            CastException.class,
            () -> CastStrings.parseTimestampWithFormat(in, "yyyy-MM-dd", policy, true));
        Assertions.assertEquals(1, error.getRowWithError());
        Assertions.assertEquals("invalid", error.getStringWithError());
        Assertions.assertFalse(error.isTimeParserPolicyDisagreement());
      }
    }
  }

  @Test
  void parseTimestampWithFormat_failOnErrorWithDigitLiteralAfterNumericField() {
    // LEGACY never matches a digit literal right after a numeric field, so every non-null row is
    // invalid, and failOnError must still report the first one.
    try (ColumnVector in = ColumnVector.fromStrings(null, "11111");
         ColumnVector nulls = ColumnVector.fromStrings(null, null);
         ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(null, null)) {
      CastException error = Assertions.assertThrows(
          CastException.class,
          () -> CastStrings.parseTimestampWithFormat(
              in, "mmss1", CastStrings.TIME_PARSER_POLICY_LEGACY, true));
      Assertions.assertEquals(1, error.getRowWithError());
      Assertions.assertEquals("11111", error.getStringWithError());
      Assertions.assertFalse(error.isTimeParserPolicyDisagreement());
      try (ColumnVector actual = CastStrings.parseTimestampWithFormat(
              nulls, "mmss1", CastStrings.TIME_PARSER_POLICY_LEGACY, true)) {
        AssertUtils.assertColumnsAreEqual(expected, actual);
      }
    }
    // Under EXCEPTION the LEGACY probe accepts no row, so a CORRECTED failure is ordinary.
    try (ColumnVector in = ColumnVector.fromStrings("11111", "111112")) {
      CastException error = Assertions.assertThrows(
          CastException.class,
          () -> CastStrings.parseTimestampWithFormat(
              in, "mmss1", CastStrings.TIME_PARSER_POLICY_EXCEPTION, true));
      Assertions.assertEquals(1, error.getRowWithError());
      Assertions.assertFalse(error.isTimeParserPolicyDisagreement());
    }
  }

  @Test
  void parseTimestampWithFormat_failOnErrorAllowsValidAndNullInput() {
    long ts = expectedUs(2024, 5, 6, 0, 0, 0);
    // The slice excludes the parent's invalid and disagreeing rows.
    try (ColumnVector full = ColumnVector.fromStrings(
            "invalid", null, "2024-05-06", null, "2024-05-06", "2024-05-06xxx");
        ColumnVector in = full.subVector(1, 5);
        ColumnVector expected = ColumnVector.timestampMicroSecondsFromBoxedLongs(
            null, ts, null, ts)) {
      for (int policy : new int[]{CastStrings.TIME_PARSER_POLICY_CORRECTED,
                                  CastStrings.TIME_PARSER_POLICY_LEGACY,
                                  CastStrings.TIME_PARSER_POLICY_EXCEPTION}) {
        try (ColumnVector actual = CastStrings.parseTimestampWithFormat(
                in, "yyyy-MM-dd", policy, true)) {
          AssertUtils.assertColumnsAreEqual(expected, actual);
        }
      }
    }
  }

  @Test
  void parseTimestampWithFormat_rejectsInvalidIntegerPolicy() {
    try (ColumnVector in = ColumnVector.fromStrings("2024-05-06")) {
      Assertions.assertThrows(
          IllegalArgumentException.class,
          () -> CastStrings.parseTimestampWithFormat(in, "yyyy-MM-dd", -1));
      Assertions.assertThrows(
          IllegalArgumentException.class,
          () -> CastStrings.parseTimestampWithFormat(in, "yyyy-MM-dd", 3));
    }
  }

  @Test
  void parseTimestampWithFormat_emptyColumn() {
    try (ColumnVector in = ColumnVector.fromStrings(new String[]{});
        ColumnVector actual = CastStrings.parseTimestampWithFormat(in, "yyyy-MM-dd", false);
        ColumnVector exceptionPolicyActual = CastStrings.parseTimestampWithFormat(
            in, "yyyy-MM-dd", CastStrings.TIME_PARSER_POLICY_EXCEPTION);
        ColumnVector exp = ColumnVector.timestampMicroSecondsFromBoxedLongs(new Long[]{})) {
      AssertUtils.assertColumnsAreEqual(exp, actual);
      AssertUtils.assertColumnsAreEqual(exp, exceptionPolicyActual);
    }
    try (ColumnVector in = ColumnVector.fromStrings(new String[]{})) {
      Assertions.assertThrows(CudfException.class,
          () -> CastStrings.parseTimestampWithFormat(in, "", false));
    }
  }

  @Test
  void parseTimestampWithFormat_invalidPatternRejected() {
    try (ColumnVector in = ColumnVector.fromStrings("2024-05-06")) {
      // Run length 3 on a non-year letter is not a digit form (JDK MMM = month name).
      Assertions.assertThrows(CudfException.class,
          () -> CastStrings.parseTimestampWithFormat(in, "yyyy-MMM-dd", false));
      // AM/PM is supported only for a missing hour and only with its JDK width of one.
      Assertions.assertThrows(CudfException.class,
          () -> CastStrings.parseTimestampWithFormat(in, "aa", false));
      Assertions.assertThrows(CudfException.class,
          () -> CastStrings.parseTimestampWithFormat(in, "HH a", false));
      Assertions.assertThrows(CudfException.class,
          () -> CastStrings.parseTimestampWithFormat(in, "a HH", false));
      Assertions.assertThrows(CudfException.class,
          () -> CastStrings.parseTimestampWithFormat(in, "a a", false));
      for (String format : new String[]{"mm:mm a", "a mm:mm", "yyyy/yyyy a"}) {
        for (int policy : new int[]{CastStrings.TIME_PARSER_POLICY_CORRECTED,
            CastStrings.TIME_PARSER_POLICY_LEGACY, CastStrings.TIME_PARSER_POLICY_EXCEPTION}) {
          Assertions.assertThrows(CudfException.class, () -> {
            try (ColumnVector ignored =
                CastStrings.parseTimestampWithFormat(in, format, policy)) {
              // Close an unexpected successful result before reporting the failure.
            }
          });
        }
        Assertions.assertThrows(CudfException.class, () -> {
          try (ColumnVector ignored =
              CastStrings.parseTimestampWithFormatChecked(in, format, ZoneOffset.UTC)) {
            // Close an unexpected successful result before reporting the failure.
          }
        });
      }
      Assertions.assertThrows(CudfException.class,
          () -> CastStrings.parseCsvDate(in, "a", false, true));
      Assertions.assertThrows(CudfException.class,
          () -> CastStrings.parseCsvDate(in, "yyyy-MM-dd a", false, true));
      // A valid numeric run length must still reject unsupported fields.
      Assertions.assertThrows(CudfException.class, () -> {
        try (ColumnVector ignored =
            CastStrings.parseTimestampWithFormat(in, "yyyy-MM-dd QQ", false)) {
          // Close an unexpected successful result before reporting the failure.
        }
      });
      // A format with no datetime field should not silently parse to default 1970-01-01.
      Assertions.assertThrows(CudfException.class,
          () -> CastStrings.parseTimestampWithFormat(in, "", false));
      Assertions.assertThrows(CudfException.class,
          () -> CastStrings.parseTimestampWithFormat(in, "--", false));
    }
  }

  private static Float sparkCpuCsvParseFloat(
      String datum, String nanValue, String negativeInf, String positiveInf) {
    if (datum == null) {
      return null;
    }
    if (datum.equals(nanValue)) {
      return Float.NaN;
    }
    if (datum.equals(negativeInf)) {
      return Float.NEGATIVE_INFINITY;
    }
    if (datum.equals(positiveInf)) {
      return Float.POSITIVE_INFINITY;
    }
    try {
      return Float.parseFloat(datum);
    } catch (NumberFormatException e) {
      return null;
    }
  }

  private static Double sparkCpuCsvParseDouble(
      String datum, String nanValue, String negativeInf, String positiveInf) {
    if (datum == null) {
      return null;
    }
    if (datum.equals(nanValue)) {
      return Double.NaN;
    }
    if (datum.equals(negativeInf)) {
      return Double.NEGATIVE_INFINITY;
    }
    if (datum.equals(positiveInf)) {
      return Double.POSITIVE_INFINITY;
    }
    try {
      return Double.parseDouble(datum);
    } catch (NumberFormatException e) {
      return null;
    }
  }

  private static void assertParseCsvFloatMatchesSpark(
      String[] inputs, String nanValue, String negativeInf, String positiveInf) {
    Float[] expectedFloats = new Float[inputs.length];
    Double[] expectedDoubles = new Double[inputs.length];
    for (int i = 0; i < inputs.length; i++) {
      expectedFloats[i] = sparkCpuCsvParseFloat(inputs[i], nanValue, negativeInf, positiveInf);
      expectedDoubles[i] = sparkCpuCsvParseDouble(inputs[i], nanValue, negativeInf, positiveInf);
    }
    try (ColumnVector in = ColumnVector.fromStrings(inputs);
         ColumnVector actualFloat = CastStrings.parseCsvFloat(
             in, DType.FLOAT32, nanValue, negativeInf, positiveInf);
         ColumnVector actualDouble = CastStrings.parseCsvFloat(
             in, DType.FLOAT64, nanValue, negativeInf, positiveInf);
         ColumnVector expFloat = ColumnVector.fromBoxedFloats(expectedFloats);
         ColumnVector expDouble = ColumnVector.fromBoxedDoubles(expectedDoubles)) {
      AssertUtils.assertColumnsAreEqual(expFloat, actualFloat);
      AssertUtils.assertColumnsAreEqual(expDouble, actualDouble);
    }
  }

  @Test
  void parseCsvFloatDefaultAndCustomOptions() {
    String[] defaultInputs = new String[] {
        null, "", "   ", "NaN", "NAN", "nan", "+NaN", "-NaN", "+nan", "-nan",
        "Inf", "+Inf", "-Inf", "INF", "+INF", "-INF", "inf", "+inf", "-inf",
        "Infinity", "+Infinity", "-Infinity", "infinity", "INFINITY", "-infinity",
        " NaN ", " +NaN ", " -NaN ", " Inf ", " -Inf ", " Infinity ", " -Infinity ",
        "\u0000NaN\u001f", "\t-Infinity\r\n", "NaNf", "Infinityd",
        "0", "-0.0", "1.5", "-3.25e2", "3.4028236e38", "-3.4028236e38",
        "1e500", "-1e500", "+", "-", ".", "1.2f", "1.2d", "abc",
        repeat(' ', 30) + "NaN",
        repeat(' ', 30) + "-Infinity  ",
        repeat(' ', 31) + "-1.25",
        repeat(' ', 35) + "."
    };
    assertParseCsvFloatMatchesSpark(defaultInputs, "NaN", "-Inf", "Inf");

    // Custom ASCII, spaced, numeric-like, UTF-8 / supplementary-plane, and embedded-NUL tokens.
    String[] customInputs = new String[] {
        null, "", "N/A", " N/A ", "n/a", "neg\u0000inf", "pos\uD83D\uDE80inf",
        "NaN", "Inf", "-Inf", "Infinity", "-Infinity", "1.0", " 1.0 ", "-2.5"
    };
    assertParseCsvFloatMatchesSpark(customInputs, "N/A", "neg\u0000inf", "pos\uD83D\uDE80inf");
    assertParseCsvFloatMatchesSpark(customInputs, "1.0", "Infinity", "1.0");
    assertParseCsvFloatMatchesSpark(customInputs, "", "-Inf", "Inf");

    // Long tokens (>64 combined bytes) exercising device-buffer fallback.
    String longNan = repeat('N', 40);
    String longNeg = repeat('-', 35) + "INF";
    String longPos = repeat('+', 35) + "INF";
    assertParseCsvFloatMatchesSpark(
        new String[] {longNan, longNeg, longPos, longNan + "x", "3.14", null},
        longNan, longNeg, longPos);
  }

  @Test
  void parseCsvFloatValidation() {
    try (ColumnVector empty = ColumnVector.fromStrings();
         ColumnVector actual = CastStrings.parseCsvFloat(empty, DType.FLOAT32, "NaN", "-Inf", "Inf");
         ColumnVector expected = ColumnVector.fromBoxedFloats()) {
      AssertUtils.assertColumnsAreEqual(expected, actual);
    }
    try (ColumnVector numbers = ColumnVector.fromInts(1)) {
      Assertions.assertThrows(CudfException.class,
          () -> CastStrings.parseCsvFloat(numbers, DType.FLOAT32, "NaN", "-Inf", "Inf"));
    }
    try (ColumnVector in = ColumnVector.fromStrings("1.0")) {
      Assertions.assertThrows(NullPointerException.class,
          () -> CastStrings.parseCsvFloat(null, DType.FLOAT32, "NaN", "-Inf", "Inf"));
      Assertions.assertThrows(NullPointerException.class,
          () -> CastStrings.parseCsvFloat(in, null, "NaN", "-Inf", "Inf"));
      Assertions.assertThrows(NullPointerException.class,
          () -> CastStrings.parseCsvFloat(in, DType.FLOAT32, null, "-Inf", "Inf"));
      Assertions.assertThrows(NullPointerException.class,
          () -> CastStrings.parseCsvFloat(in, DType.FLOAT32, "NaN", null, "Inf"));
      Assertions.assertThrows(NullPointerException.class,
          () -> CastStrings.parseCsvFloat(in, DType.FLOAT32, "NaN", "-Inf", null));
      Assertions.assertThrows(CudfException.class,
          () -> CastStrings.parseCsvFloat(in, DType.INT32, "NaN", "-Inf", "Inf"));
    }
  }
}
