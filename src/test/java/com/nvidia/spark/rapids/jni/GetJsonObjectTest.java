/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import ai.rapids.cudf.CudfException;
import ai.rapids.cudf.Table;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

import static ai.rapids.cudf.AssertUtils.assertColumnsAreEqual;
import static org.junit.jupiter.api.Assertions.assertThrows;

public class GetJsonObjectTest {
  @ParameterizedTest
  @ValueSource(booleans = {true, false})
  void rawPathsOnSlice(boolean allowQuotedQuestionMark) {
    String[] paths = {"$.a[0]", "$[", "$.*", "$[2147483648]", "$['?']", "$.?", "$.x😀", "$.a[0]"};
    try (ColumnVector input = ColumnVector.fromStrings("{'a':[0]}", null,
        "{'a':[1],'?':2,'x😀':3}", "{'a':['\\uD800']}", "{}")) {
      ColumnView[] slices = input.splitAsViews(1);
      try (ColumnView prefix = slices[0];
           ColumnView slice = slices[1];
           ColumnVector a = ColumnVector.fromStrings(null, "1", null, null);
           ColumnVector q = ColumnVector.fromStrings(null, "2", null, null);
           ColumnVector emoji = ColumnVector.fromStrings(null, "3", null, null);
           ColumnVector nulls = ColumnVector.fromStrings(null, null, null, null);
           Table result = JSONUtils.getJsonObjectMultiplePaths(
               slice, paths, 1, -1, allowQuotedQuestionMark)) {
        ColumnVector[] expected = {a, nulls, nulls, nulls, allowQuotedQuestionMark ? q : nulls,
            q, emoji, a};
        for (int i = 0; i < paths.length; ++i) {
          try (ColumnVector single = JSONUtils.getJsonObject(
              slice, paths[i], allowQuotedQuestionMark)) {
            assertColumnsAreEqual(expected[i], single);
            assertColumnsAreEqual(expected[i], result.getColumn(i));
          }
        }
      }
    }
  }

  @Test
  void rawPathValidation() {
    String deep = "$" + String.join("", Collections.nCopies(JSONUtils.MAX_PATH_DEPTH + 1, ".a"));
    try (ColumnVector input = ColumnVector.fromStrings("{}")) {
      assertThrows(CudfException.class, () -> JSONUtils.getJsonObject(input, deep, true));
      assertThrows(CudfException.class, () -> JSONUtils.getJsonObjectMultiplePaths(
          input, new String[]{"$.a", deep}, -1, 2, true));
      assertThrows(IllegalArgumentException.class, () -> JSONUtils.getJsonObjectMultiplePaths(
          input, new String[0], -1, -1, true));
      assertThrows(NullPointerException.class, () -> JSONUtils.getJsonObject(input, null, true));
      assertThrows(NullPointerException.class, () -> JSONUtils.getJsonObjectMultiplePaths(
          input, new String[]{"$", null}, -1, -1, true));
    }
  }

  @Test
  void rawPathMalformedUtf8() {
    try (ColumnVector input = ColumnVector.fromUTF8Strings(hexRows(UTF8_INPUT_DOCS));
         ColumnVector expected = ColumnVector.fromUTF8Strings(hexRows(UTF8_EXPECTED_UNESCAPED));
         ColumnVector single = JSONUtils.getJsonObject(input, "$.a", true);
         Table multi = JSONUtils.getJsonObjectMultiplePaths(
             input, new String[]{"$['a']", "$.a"}, -1, 1, false)) {
      assertColumnsAreEqual(expected, single);
      assertColumnsAreEqual(expected, multi.getColumn(0));
      assertColumnsAreEqual(expected, multi.getColumn(1));
    }
  }

  /**
   * Test: query is $.k
   */
  @Test
  void getJsonObjectTest() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("k") };
    try (ColumnVector jsonCv = ColumnVector.fromStrings(
        "{\"k\": \"v\"}");
         ColumnVector expected = ColumnVector.fromStrings(
             "v");
         ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test: query is $.k1
   */
  @Test
  void getJsonObjectTest2() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {

        namedPath("k1_111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111")
    };

    String JSON = "{\"k1_111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111\""
        +
        ":\"v1_111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111\"}";
    String expectedStr = "v1_111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(
            JSON, JSON, JSON, JSON, JSON, JSON, JSON);
        ColumnVector expected = ColumnVector.fromStrings(
            expectedStr, expectedStr, expectedStr, expectedStr, expectedStr, expectedStr, expectedStr);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test: query is $.k1.k2
   */
  @Test
  void getJsonObjectTest3() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("k1"), namedPath("k2")
    };
    String JSON = "{\"k1\":{\"k2\":\"v2\"}}";
    String expectedStr = "v2";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(
            JSON, JSON, JSON, JSON, JSON, JSON, JSON);
        ColumnVector expected = ColumnVector.fromStrings(
            expectedStr, expectedStr, expectedStr, expectedStr, expectedStr, expectedStr, expectedStr);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test: query paths depth is 10
   */
  @Test
  void getJsonObjectTest4() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("k1"),
        namedPath("k2"),
        namedPath("k3"),
        namedPath("k4"),
        namedPath("k5"),
        namedPath("k6"),
        namedPath("k7"),
        namedPath("k8")
    };

    String JSON = "{\"k1\":{\"k2\":{\"k3\":{\"k4\":{\"k5\":{\"k6\":{\"k7\":{\"k8\":\"v8\"}}}}}}}}";
    String expectedStr = "v8";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(
            JSON, JSON, JSON, JSON, JSON, JSON, JSON);
        ColumnVector expected = ColumnVector.fromStrings(
            expectedStr, expectedStr, expectedStr, expectedStr, expectedStr, expectedStr, expectedStr);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Baidu case: unescape http:\\/\\/ to http://
   */
  @Test
  void getJsonObjectTest_Baidu_unescape_backslash() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("URdeosurl")
    };

    String JSON = "{\"brand\":\"ssssss\",\"duratRon\":15,\"eqTosuresurl\":\"\",\"RsZxarthrl\":false,\"xonRtorsurl\":\"\",\"xonRtorsurlstOTe\":0,\"TRctures\":[{\"RxaGe\":\"VttTs:\\/\\/feed-RxaGe.baRdu.cox\\/0\\/TRc\\/-196588744s840172444s-773690137.zTG\"}],\"Toster\":\"VttTs:\\/\\/feed-RxaGe.baRdu.cox\\/0\\/TRc\\/-196588744s840172444s-773690137.zTG\",\"reserUed\":{\"bRtLate\":391.79,\"xooUZRke\":26876,\"nahrlIeneratRonNOTe\":0,\"useJublRc\":6,\"URdeoRd\":821284086},\"tRtle\":\"ssssssssssmMsssssssssssssssssss\",\"url\":\"s{storehrl}\",\"usersTortraRt\":\"VttTs:\\/\\/feed-RxaGe.baRdu.cox\\/0\\/TRc\\/-6971178959s-664926866s-6096674871.zTG\",\"URdeosurl\":\"http:\\/\\/nadURdeo2.baRdu.cox\\/5fa3893aed7fc0f8231dab7be23efc75s820s6240.xT3\",\"URdeoRd\":821284086}";
    String expectedStr = "http://nadURdeo2.baRdu.cox/5fa3893aed7fc0f8231dab7be23efc75s820s6240.xT3";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(
            JSON, JSON, JSON, JSON, JSON, JSON, JSON);
        ColumnVector expected = ColumnVector.fromStrings(
            expectedStr, expectedStr, expectedStr, expectedStr, expectedStr, expectedStr, expectedStr);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Baidu case: query unexist field name
   */
  @Test
  void getJsonObjectTest_Baidu_get_unexist_field_name() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("Vgdezsurl")
    };

    String JSON = "{\"brand\":\"ssssss\",\"duratgzn\":17,\"eSyzsuresurl\":\"\",\"gswUartWrl\":false,\"Uzngtzrsurl\":\"\",\"UzngtzrsurlstJye\":0,\"ygctures\":[{\"gUaqe\":\"Ittys:\\/\\/feed-gUaqe.bagdu.czU\\/0\\/ygc\\/63025364s-376461312s7528698939.Qyq\"}],\"yzster\":\"Ittys:\\/\\/feed-gUaqe.bagdu.czU\\,\"url\":\"s{stHreqrl}\",\"usersPHrtraIt\":\"LttPs:\\/\\/feed-IUaxe.baIdu.cHU\\/0\\/PIc\\/-1043913002s489796992s-1505641721.Pnx\",\"kIdeHsurl\":\"LttP:\\/\\/nadkIdeH9.baIdu.cHU\\/4d7d308bd7c04e63069fd343adfa792as1790s1080.UP3\",\"kIdeHId\":852890923}";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(
            JSON, JSON, JSON, JSON, JSON, JSON, JSON);
        ColumnVector expected = ColumnVector.fromStrings(
            null, null, null, null, null, null, null);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * test escape chars:
   * 1. " in ' pair
   * 2. ' in " pair
   * 3. \ / " ' \b \f \n \r \t
   * 4. \ u HEX HEX HEX HEX: code point
   */
  @Test
  void getJsonObjectTest_Escape() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[0];

    String JSON1 = "{ \"a\": \"A\" }";
    String JSON2 = "{'a':'A\"'}";
    String JSON3 = "{'a':\"B'\"}";
    String JSON4 = "['a','b','\"C\"']";
    // \\u4e2d\\u56FD is 中国
    String JSON5 = "'\\u4e2d\\u56FD\\\"\\'\\\\\\/\\b\\f\\n\\r\\t\\b'";
    String JSON6 = "['\\u4e2d\\u56FD\\\"\\'\\\\\\/\\b\\f\\n\\r\\t\\b']";

    String expectedStr1 = "{\"a\":\"A\"}";
    String expectedStr2 = "{\"a\":\"A\\\"\"}";
    String expectedStr3 = "{\"a\":\"B'\"}";
    String expectedStr4 = "[\"a\",\"b\",\"\\\"C\\\"\"]";
    String expectedStr5 = "中国\"'\\/\b\f\n\r\t\b";
    String expectedStr6 = "中国\\\"'\\\\/\\b\\f\\n\\r\\t\\b";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(
            JSON1, JSON2, JSON3, JSON4, JSON5);
        ColumnVector expected = ColumnVector.fromStrings(
            expectedStr1, expectedStr2, expectedStr3, expectedStr4, expectedStr5);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * test number normalizations
   */
  @Test
  void getJsonObjectTest_Number_Normalization() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[0];
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(
            "[100.0,200.000,351.980]",
            "[12345678900000000000.0]",
            "[0.0]",
            "[-0.0]",
            "[-0]",
            "[12345678999999999999999999]",
            "[9.299999257686047e-0005603333574677677]",
            "9.299999257686047e0005603333574677677",
            "[1E308]",
            "[1.0E309,-1E309,1E5000]",
            "0.3",
            "0.03",
            "0.003",
            "0.0003",
            "0.00003");
        ColumnVector expected = ColumnVector.fromStrings(
            "[100.0,200.0,351.98]",
            "[1.23456789E19]",
            "[0.0]",
            "[-0.0]",
            "[0]",
            "[12345678999999999999999999]",
            "[0.0]",
            "\"Infinity\"",
            "[1.0E308]",
            "[\"Infinity\",\"-Infinity\",\"Infinity\"]",
            "0.3",
            "0.03",
            "0.003",
            "3.0E-4",
            "3.0E-5");
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test number:
   * leading zeros are invalid: 00, 01, 02, 000, -01, -00, -02
   */
  @Test
  void getJsonObjectTest_Test_leading_zeros() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[0];
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings("00", "01", "02", "000", "-01", "-00", "-02");
        ColumnVector expected = ColumnVector.fromStrings(null, null, null, null, null, null, null);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test $[1]
   */
  @Test
  void getJsonObjectTest_Test_index() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        indexPath(1)
    };

    String JSON1 = "[ [0, 1, 2] , [10, [11], [121, 122, 123], 13] ,  [20, 21, 22]]";
    String expectedStr1 = "[10,[11],[121,122,123],13]";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr1);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test $[1][2]
   */
  @Test
  void getJsonObjectTest_Test_index_index() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        indexPath(1), indexPath(2)
    };

    String JSON1 = "[ [0, 1, 2] , [10, [11], [121, 122, 123], 13] ,  [20, 21, 22]]";
    String expectedStr1 = "[121,122,123]";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr1);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test case paths:
   * case path 1: case (VALUE_STRING, Nil) if style == RawStyle
   */
  @Test
  void getJsonObjectTest_Test_case_path1() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[0];

    String JSON1 = "'abc'";
    String expectedStr1 = "abc";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr1);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test case paths:
   * case path 5: case (START_ARRAY, Subscript :: Wildcard :: Subscript ::
   * Wildcard :: xs), set flatten style
   * case path 2: case (START_ARRAY, Nil) if style == FlattenStyle
   *
   * First use path5 [*][*] to enable flatten style.
   */
  @Test
  void getJsonObjectTest_Test_case_path2() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        wildcardPath(), wildcardPath()
    };

    String JSON1 = "[ [11, 12], [21, [221, [2221, [22221, 22222]]]], [31, 32] ]";
    String expectedStr1 = "[11,12,21,221,2221,22221,22222,31,32]";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr1);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test case paths:
   * case path 3: case (_, Nil)
   */
  @Test
  void getJsonObjectTest_Test_case_path3() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[0];

    String JSON1 = "123";
    String expectedStr1 = "123";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr1);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test case paths:
   * case path 4: case (START_OBJECT, Key :: xs)
   */
  @Test
  void getJsonObjectTest_Test_case_path4() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("k")
    };

    String JSON1 = "{ 'k' : 'v'  }";
    String expectedStr1 = "v";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr1);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test case paths:
   * case path 5: case (START_ARRAY, Subscript :: Wildcard :: Subscript ::
   * Wildcard :: xs), set flatten style
   * case path 4: case (START_OBJECT, Key :: xs)
   */
  @Test
  void getJsonObjectTest_Test_case_path5() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        wildcardPath(), wildcardPath(), // $[*][*]
        namedPath("k")
    };

    // flatten the arrays, then query named path "k"
    String JSON1 = "[  [[[ {'k': 'v1'} ], {'k': 'v2'}]], [[{'k': 'v3'}], {'k': 'v4'}], {'k': 'v5'}  ]";
    String expectedStr1 = "[\"v5\"]";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr1);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test case paths:
   * case path 6: case (START_ARRAY, Subscript :: Wildcard :: xs) if style !=
   * QuotedStyle
   */
  @Test
  void getJsonObjectTest_Test_case_path6() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        wildcardPath()
    };
    String JSON1 = "[1, [21, 22], 3]";
    String expectedStr1 = "[1,[21,22],3]";

    String JSON2 = "[1]";
    String expectedStr2 = "1"; // note: in row mode, if it has only 1 item, then remove the outer: []

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1, JSON2);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr1, expectedStr2);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test case paths:
   * case path 6: case (START_ARRAY, Subscript :: Wildcard :: xs) if style !=
   * QuotedStyle, after this path, style is quoted mode
   * case path 4: case (START_OBJECT, Key :: xs)
   * case path 10: case (FIELD_NAME, Named(name) :: xs) if p.getCurrentName ==
   * name
   * case path 7: case (START_ARRAY, Subscript :: Wildcard :: xs), test quoted
   * mode
   */
  @Test
  void getJsonObjectTest_Test_case_path7() {
    // wildcardPath() wildcardPath() will go to
    // path5
    // so insert namedPath("k")
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        wildcardPath(), // path 6
        namedPath("k"), // path 4, path 10
        wildcardPath() // path 7
    };

    String JSON1 = "[ {'k': [0, 1, 2]}, {'k': [10, 11, 12]}, {'k': [20, 21, 22]}  ]";
    String JSON2 = "[ {'k': [0, 1, 2]}, {'k': {'a': 'b'}}, {'k': [10, 11, 12]}, {'k': 'abc'}  ]";
    String expectedStr1 = "[[0,1,2],[10,11,12],[20,21,22]]";
    String expectedStr2 = "[[0,1,2],[10,11,12]]";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1, JSON2);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr1, expectedStr2);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test case paths:
   * case path 8: case (START_ARRAY, Subscript :: Index(idx) :: (xs@Subscript ::
   * Wildcard :: _))
   */
  @Test
  void getJsonObjectTest_Test_case_path8() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        indexPath(1), wildcardPath()
    };
    String JSON1 = "[ [0], [10, 11, 12], [2] ]";
    String expectedStr1 = "[10,11,12]";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr1);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test case paths:
   * case path 9: case (START_ARRAY, Subscript :: Index(idx) :: xs)
   */
  @Test
  void getJsonObjectTest_Test_case_path9() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        indexPath(1), indexPath(1), wildcardPath()
    };
    String JSON1 = "[[0, 1, 2], [10, [111, 112, 113], 12], [20, 21, 22]]";
    String expectedStr1 = "[111,112,113]";
    String JSON2 = "[[0, 1, 2], [10, [], 12], [20, 21, 22]]";
    String expectedStr2 = null;
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1, JSON2);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr1, expectedStr2);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test case paths:
   * case path 10: case (FIELD_NAME, Named(name) :: xs) if p.getCurrentName ==
   * name
   */
  @Test
  void getJsonObjectTest_Test_case_path10() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("k"), indexPath(1)
    };
    String JSON1 = "{'k' : [0,1,2]}";
    String expectedStr1 = "1";
    String JSON2 = "{'k' : null}";
    String expectedStr2 = null; // return false
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1, JSON2);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr1, expectedStr2);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test case paths:
   * case path 11: case (FIELD_NAME, Key :: Wildcard :: xs)
   * Refer to Spark code:
   * https://github.com/apache/spark/blob/v3.5.0/sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/expressions/jsonExpressions.scala#L218
   * Can not produce this Paths: (key, wildcard)
   * e.g.: Spark will produces (wildcard) path for path string $.*, instead of (key, wildcard) path
   * Anyway, here is testing $.*
   */
  @Test
  void getJsonObjectTest_Test_case_path11() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        wildcardPath()
    };
    String JSON1 = "{'k' : [0,1,2]}";
    String JSON2 = "{'k' : null}";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1, JSON2);
        ColumnVector expected = ColumnVector.fromStrings(null, null);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Test case paths:
   * case path 12: case _
   */
  @Test
  void getJsonObjectTest_Test_case_path12() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        wildcardPath()
    };
    String JSON1 = "123";
    String expectedStr1 = null;

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr1);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Query: $[*][*][*]
   */
  @Test
  void getJsonObjectTest_Test_insert_comma_insert_outer_array() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        wildcardPath(), wildcardPath(), wildcardPath()
    };
    String JSON1 = "[ [11, 12], [21, 22]]";
    String expectedStr1 = "[[11,12],[21,22]]";
    String JSON2 = "[ [11], [22] ]";
    String expectedStr2 = "[11,22]";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1, JSON2);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr1, expectedStr2);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * Query: $[*][*][*]
   */
  @Test
  void getJsonObjectTest_15() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("a")
    };
    String JSON1 = "{'a':'v1'}";
    String JSON2 = "{'a':\"b\"c\"}";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1, JSON2);
        ColumnVector expected = ColumnVector.fromStrings("v1", null);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  /**
   * This test is when the JNI kernel is called twice. It happens when the output JSON strings
   * have lengths that are larger than their corresponding input.
   */
  @Test
  void getJsonObjectTest_JNIKernelCalledTwice() {
    // This is equivalent to the path '$'.
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {};
    try (
        ColumnVector input = ColumnVector.fromStrings("['\n']", "['\n\n\n\n\n\n\n\n\n\n']",
            "", "", "", "", "", "", "", "");
        ColumnVector expected = ColumnVector.fromStrings("[\"\\n\"]",
            "[\"\\n\\n\\n\\n\\n\\n\\n\\n\\n\\n\"]", null, null, null, null, null, null, null, null);
        ColumnVector actual = JSONUtils.getJsonObject(input, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  @Test
  void getJsonObjectMultiplePathsTest() {
    List<JSONUtils.PathInstructionJni> path0 = Arrays.asList(namedPath("k0"));
    List<JSONUtils.PathInstructionJni> path1 = Arrays.asList(namedPath("k1"));
    List<List<JSONUtils.PathInstructionJni>> paths = Arrays.asList(path0, path1);
    try (ColumnVector jsonCv = ColumnVector.fromStrings("{\"k0\": \"v0\", \"k1\": \"v1\"}");
         ColumnVector expected0 = ColumnVector.fromStrings("v0");
         ColumnVector expected1 = ColumnVector.fromStrings("v1")) {
      ColumnVector[] output = JSONUtils.getJsonObjectMultiplePaths(jsonCv, paths);
      try {
        assertColumnsAreEqual(expected0, output[0]);
        assertColumnsAreEqual(expected1, output[1]);
      } finally {
        for (ColumnVector cv : output) {
          cv.close();
        }
      }
    }
  }

  @Test
  void getJsonObjectLastNonNullFieldsTest() {
    List<List<JSONUtils.PathInstructionJni>> paths = Arrays.asList(Arrays.asList(namedPath("k")));
    // Spark json_tuple keeps the last non-null value, including an empty string or container.
    try (ColumnVector input = ColumnVector.fromStrings(
        "{\"k\":\"first\",\"k\":\"last\"}",
        "{\"k\":null,\"k\":\"value\"}",
        "{\"k\":\"value\",\"k\":null}",
        "{\"k\":null,\"k\":null}",
        "{\"k\":1,\"k\":false}",
        "{\"k\":\"value\",\"k\":\"\"}",
        "{\"k\":\"value\",\"k\":[]}",
        "{\"k\":\"value\",\"k\":{}}",
        "{\"k\":{\"nested\":1},\"other\":{\"k\":\"ignored\"}}",
        "{\"other\":{\"k\":\"ignored\"}}",
        "{\"k\":\"value\",\"broken\":}",
        "[]", "null", "", (String) null,
        "{\"k\":\"value\"} garbage",
        "{\"k\":\"value\"} {\"broken\":}",
        "{\"k\":\"value\",\"other\":[1,]}",
        "{\"k\":\"value\",\"k\":");
         ColumnVector expected = ColumnVector.fromStrings(
             "last", "value", "value", null, "false", "", "[]", "{}", "{\"nested\":1}",
             null, null, null, null, null, null, "value", "value", null, null)) {
      ColumnVector[] actual = JSONUtils.getJsonObjectMultiplePaths(
          input, paths, JSONUtils.NamedFieldMatchPolicy.LAST_NON_NULL);
      try {
        assertColumnsAreEqual(expected, actual[0]);
      } finally {
        actual[0].close();
      }
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {
      "{\"k\":", "{\"k\": \t\r\n",
      "{\"k\":[1,", "{\"k\":[1, \t\r\n", "{\"k\":[[1,"
  })
  void getJsonObjectTruncatedValueDoesNotReadAdjacentRowsTest(String truncated) {
    JSONUtils.PathInstructionJni[] path = {namedPath("k")};
    List<List<JSONUtils.PathInstructionJni>> paths =
        Collections.singletonList(Arrays.asList(path));
    // Exercise both a row boundary within the chars allocation and the end of the allocation.
    try (ColumnVector input = ColumnVector.fromStrings(
        truncated, "true}", "{\"k\":\"neighbor\"}", truncated);
         ColumnVector expected = ColumnVector.fromStrings(null, null, "neighbor", null);
         ColumnVector actual = JSONUtils.getJsonObject(input, path);
         ColumnVector actualMultiple = JSONUtils.getJsonObjectMultiplePaths(input, paths)[0];
         ColumnVector actualLast = JSONUtils.getJsonObjectMultiplePaths(
             input, paths, JSONUtils.NamedFieldMatchPolicy.LAST_NON_NULL)[0]) {
      assertColumnsAreEqual(expected, actual);
      assertColumnsAreEqual(expected, actualMultiple);
      assertColumnsAreEqual(expected, actualLast);
    }
  }

  @Test
  void getJsonObjectEmbeddedNulPathNameTest() {
    String pathName = new String(new char[] {'a', '\0', 'b'});
    JSONUtils.PathInstructionJni[] path = new JSONUtils.PathInstructionJni[] {
        namedPath(pathName) };
    List<List<JSONUtils.PathInstructionJni>> paths = Arrays.asList(Arrays.asList(path[0]));
    try (ColumnVector input = ColumnVector.fromStrings(
        "{\"a\":\"wrong\",\"a\\u0000b\":\"right\"}", null);
         ColumnVector expected = ColumnVector.fromStrings("right", null);
         ColumnVector actual = JSONUtils.getJsonObject(input, path)) {
      assertColumnsAreEqual(expected, actual);
      ColumnVector[] actualMultiple = JSONUtils.getJsonObjectMultiplePaths(
          input, paths);
      try {
        assertColumnsAreEqual(expected, actualMultiple[0]);
      } finally {
        actualMultiple[0].close();
      }
      ColumnVector[] actualLast = JSONUtils.getJsonObjectMultiplePaths(
          input, paths, JSONUtils.NamedFieldMatchPolicy.LAST_NON_NULL);
      try {
        assertColumnsAreEqual(expected, actualLast[0]);
      } finally {
        actualLast[0].close();
      }
    }
  }

  @Test
  void getJsonObjectLastNonNullLongOutputDoesNotCorruptAdjacentRowsTest() {
    List<List<JSONUtils.PathInstructionJni>> paths = Arrays.asList(
        Arrays.asList(namedPath("k")));
    String controls = repeat("\n", 512);
    try (ColumnVector input = ColumnVector.fromStrings(
        "{\"k\":\"ignored\",\"k\":[\"" + controls + "\"]}",
        "{\"k\":\"sentinel\"}");
         ColumnVector expected = ColumnVector.fromStrings(
             "[\"" + repeat("\\n", 512) + "\"]", "sentinel")) {
      ColumnVector[] actual = JSONUtils.getJsonObjectMultiplePaths(
          input, paths, JSONUtils.NamedFieldMatchPolicy.LAST_NON_NULL);
      try {
        assertColumnsAreEqual(expected, actual[0]);
      } finally {
        actual[0].close();
      }
    }
  }

  @Test
  void lastNonNullSurrogateInvalidatesTuple() {
    List<List<JSONUtils.PathInstructionJni>> paths = Arrays.asList(
        Arrays.asList(namedPath("a")), Arrays.asList(namedPath("b")));
    try (ColumnVector input = ColumnVector.fromStrings(
        "{\"a\":\"\\uD800\",\"b\":1}", "{\"a\":\"\\uD800\",\"a\":2,\"b\":1}",
        "{\"b\":1,\"a\":\"\\uDC00\"}", "{\"a\":null,\"b\":1}",
        "{\"a\":[\"\\uD800\"],\"b\":1}", "{\"a\":2,\"b\":\"\\uD800\"}");
         ColumnVector a = ColumnVector.fromStrings(null, null, null, null, "[\"\\uD800\"]", null);
         ColumnVector b = ColumnVector.fromStrings(null, null, null, "1", "1", null);
         ColumnVector independent = ColumnVector.fromStrings("1", "1", "1", "1", "1", null)) {
      for (long budget : new long[] {-1, 1}) {
        ColumnVector[] tuple = JSONUtils.getJsonObjectMultiplePaths(
            input, paths, budget, -1, JSONUtils.NamedFieldMatchPolicy.LAST_NON_NULL);
        try (ColumnVector first = tuple[0]; ColumnVector second = tuple[1];
             ColumnVector onlyB = JSONUtils.getJsonObjectMultiplePaths(input, paths.subList(1, 2),
                 budget, -1, JSONUtils.NamedFieldMatchPolicy.LAST_NON_NULL)[0]) {
          assertColumnsAreEqual(a, first);
          assertColumnsAreEqual(b, second);
          assertColumnsAreEqual(independent, onlyB);
        }
      }
    }
  }

  @Test
  void getJsonObjectMultiplePathsLastNonNullTest() {
    List<List<JSONUtils.PathInstructionJni>> paths = Arrays.asList(
        Arrays.asList(namedPath("k1")),
        Arrays.asList(namedPath("k0")),
        Arrays.asList(namedPath("k1")));
    try (ColumnVector input = ColumnVector.fromStrings(
        "{\"k0\":\"first0\",\"k0\":\"last0\",\"k1\":null,\"k1\":\"last1\"}");
         ColumnVector expected0 = ColumnVector.fromStrings("last0");
         ColumnVector expected1 = ColumnVector.fromStrings("last1")) {
      ColumnVector[] output = JSONUtils.getJsonObjectMultiplePaths(
          input, paths, -1, 1, JSONUtils.NamedFieldMatchPolicy.LAST_NON_NULL);
      try {
        assertColumnsAreEqual(expected1, output[0]);
        assertColumnsAreEqual(expected0, output[1]);
        assertColumnsAreEqual(expected1, output[2]);
      } finally {
        for (ColumnVector cv : output) {
          cv.close();
        }
      }
    }
  }

  @Test
  void getJsonObjectRejectsUnsupportedMatchPoliciesTest() {
    List<List<JSONUtils.PathInstructionJni>> nestedPaths = Arrays.asList(
        Arrays.asList(namedPath("a"), namedPath("b")));
    List<List<JSONUtils.PathInstructionJni>> wildcardPaths = Arrays.asList(
        Arrays.asList(wildcardPath()));
    List<List<JSONUtils.PathInstructionJni>> emptyPaths =
        Collections.singletonList(Collections.emptyList());
    try (ColumnVector input = ColumnVector.fromStrings("{\"a\":{\"b\":\"value\"}}")) {
      assertThrows(IllegalArgumentException.class, () -> JSONUtils.getJsonObjectMultiplePaths(
          input, emptyPaths, JSONUtils.NamedFieldMatchPolicy.LAST_NON_NULL));
      assertThrows(IllegalArgumentException.class, () -> JSONUtils.getJsonObjectMultiplePaths(
          input, nestedPaths, JSONUtils.NamedFieldMatchPolicy.LAST_NON_NULL));
      assertThrows(IllegalArgumentException.class, () -> JSONUtils.getJsonObjectMultiplePaths(
          input, wildcardPaths, JSONUtils.NamedFieldMatchPolicy.LAST_NON_NULL));
      assertThrows(IllegalArgumentException.class, () -> JSONUtils.getJsonObjectMultiplePaths(
          input, nestedPaths, (JSONUtils.NamedFieldMatchPolicy) null));
    }
  }

  @Test
  void getJsonObjectRejectsNullFieldNamesTest() {
    JSONUtils.PathInstructionJni[] path = {namedPath(null)};
    List<List<JSONUtils.PathInstructionJni>> paths =
        Collections.singletonList(Collections.singletonList(namedPath(null)));
    try (ColumnVector input = ColumnVector.fromStrings("{\"\":\"empty\"}")) {
      assertThrows(IllegalArgumentException.class, () -> JSONUtils.getJsonObject(input, path));
      assertThrows(IllegalArgumentException.class,
          () -> JSONUtils.getJsonObjectMultiplePaths(input, paths));
      assertThrows(IllegalArgumentException.class,
          () -> JSONUtils.getJsonObjectMultiplePaths(
              input, paths, JSONUtils.NamedFieldMatchPolicy.LAST_NON_NULL));
    }
  }

  @Test
  void getJsonObjectMultiplePathsTest_JNIKernelCalledTwice() {
    List<JSONUtils.PathInstructionJni> path0 = Arrays.asList(namedPath("k0"));
    List<JSONUtils.PathInstructionJni> path1 = Arrays.asList(namedPath("k1"));
    List<JSONUtils.PathInstructionJni> path2 = Arrays.asList();
    List<List<JSONUtils.PathInstructionJni>> paths = Arrays.asList(path0, path1, path2);
    try (ColumnVector jsonCv = ColumnVector.fromStrings("{\"k0\": \"v0\", \"k1\": \"v1\"}", "['\n\n\n\n\n\n\n\n\n\n']");
         ColumnVector expected0 = ColumnVector.fromStrings("v0", null);
         ColumnVector expected1 = ColumnVector.fromStrings("v1", null);
         ColumnVector expected2 = ColumnVector.fromStrings("{\"k0\":\"v0\",\"k1\":\"v1\"}", "[\"\\n\\n\\n\\n\\n\\n\\n\\n\\n\\n\"]")) {
      ColumnVector[] output = JSONUtils.getJsonObjectMultiplePaths(jsonCv, paths);
      try {
        assertColumnsAreEqual(expected0, output[0]);
        assertColumnsAreEqual(expected1, output[1]);
        assertColumnsAreEqual(expected2, output[2]);
      } finally {
        for (ColumnVector cv : output) {
          cv.close();
        }
      }
    }
  }

  @Test
  void getJsonObjectMultiplePathsTestCrazyLowMemoryBudget() {
    List<JSONUtils.PathInstructionJni> path0 = Arrays.asList(namedPath("k0"));
    List<JSONUtils.PathInstructionJni> path1 = Arrays.asList(namedPath("k1"));
    List<List<JSONUtils.PathInstructionJni>> paths = Arrays.asList(path0, path1);
    try (ColumnVector jsonCv = ColumnVector.fromStrings("{\"k0\": \"v0\", \"k1\": \"v1\"}");
         ColumnVector expected0 = ColumnVector.fromStrings("v0");
         ColumnVector expected1 = ColumnVector.fromStrings("v1")) {
      ColumnVector[] output = JSONUtils.getJsonObjectMultiplePaths(jsonCv, paths, 1L, 0);
      try {
        assertColumnsAreEqual(expected0, output[0]);
        assertColumnsAreEqual(expected1, output[1]);
      } finally {
        for (ColumnVector cv : output) {
          cv.close();
        }
      }
    }
  }

  @Test
  void getJsonObjectMultiplePathsTestMemoryBudget() {
    List<JSONUtils.PathInstructionJni> path0 = Arrays.asList(namedPath("k0"));
    List<JSONUtils.PathInstructionJni> path1 = Arrays.asList(namedPath("k1"));
    List<List<JSONUtils.PathInstructionJni>> paths = Arrays.asList(path0, path1);
    try (ColumnVector jsonCv = ColumnVector.fromStrings("{\"k0\": \"v0\", \"k1\": \"v1\"}");
         ColumnVector expected0 = ColumnVector.fromStrings("v0");
         ColumnVector expected1 = ColumnVector.fromStrings("v1")) {
      ColumnVector[] output = JSONUtils.getJsonObjectMultiplePaths(jsonCv, paths, 1024L, 0);
      try {
        assertColumnsAreEqual(expected0, output[0]);
        assertColumnsAreEqual(expected1, output[1]);
      } finally {
        for (ColumnVector cv : output) {
          cv.close();
        }
      }
    }
  }

  /**
   * This test is when an exception is thrown due to the input JSON path being too long.
   */
  @Test
  void getJsonObjectTest_ExceedMaxNestingDepthInPath() {
    JSONUtils.PathInstructionJni[] query =
        new JSONUtils.PathInstructionJni[JSONUtils.MAX_PATH_DEPTH + 1];
    for (int i = 0; i < JSONUtils.MAX_PATH_DEPTH + 1; ++i) {
      query[i] = namedPath("k");
    }
    try (ColumnVector input = ColumnVector.fromStrings("")) {
      assertThrows(CudfException.class, () -> JSONUtils.getJsonObject(input, query));
    }
  }

  /**
   * This test is when an exception is thrown due to maximum nesting depth being exceeded
   * when pushing the context stack during evaluating the JSON path.
   *
   * The maximum depth limit here is the same as the limit for the input JSON path.
   */
  @Test
  void getJsonObjectTest_ExceedMaxNestingDepthInContextStack() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        wildcardPath(), wildcardPath()
    };
    String jsonStr = "\"v\"";
    for (int i = 0; i < JSONUtils.MAX_PATH_DEPTH; ++i) {
      jsonStr = String.format("[%s]", jsonStr);
    }
    // This string has nesting level exceeding the maximum depth.
    String jsonStrTooDeep = String.format("[%s]", jsonStr);

    try (ColumnVector validInput = ColumnVector.fromStrings(jsonStr);
         ColumnVector invalidInput = ColumnVector.fromStrings(jsonStrTooDeep);
         ColumnVector expected = ColumnVector.fromStrings("[\"v\"]");
         ColumnVector output = JSONUtils.getJsonObject(validInput, query)) {
      assertColumnsAreEqual(expected, output);
      assertThrows(CudfException.class, () -> JSONUtils.getJsonObject(invalidInput, query));
    }
  }

  /**
   * This test is when an exception is thrown due to maximum nesting depth being exceeded
   * in the JSON parser. The JSON path is simply mirroring the input.
   *
   * Note that the maximum depth in the internal parser, which is being tested here, is different
   * from the limit for the input JSON path.
   */
  @Test
  void getJsonObjectTest_ExceedMaxNestingDepthInJSONParser() {
    // This is equivalent to the path '$'.
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {};

    final int MAX_PARSER_DEPTH = 64;
    String jsonStr = "\"v\"";
    for (int i = 0; i < MAX_PARSER_DEPTH; ++i) { // The maximum depth in JSON parser is 64.
      jsonStr = String.format("{\"k%d\":%s}", i, jsonStr);
    }
    // This string has nesting level exceeding the maximum depth of 64.
    String jsonStrTooDeep = String.format("{\"k%d\":%s}", MAX_PARSER_DEPTH, jsonStr);
    try (ColumnVector validInput = ColumnVector.fromStrings(jsonStr);
         ColumnVector invalidInput = ColumnVector.fromStrings(jsonStrTooDeep);
         ColumnVector output = JSONUtils.getJsonObject(validInput, query)) {
      assertColumnsAreEqual(validInput, output);
      assertThrows(CudfException.class, () -> JSONUtils.getJsonObject(invalidInput, query));
    }
  }

  @Test
  void getJsonObjectTest_NamesWithEscapedCharacters() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("data")
    };
    try (ColumnVector input = ColumnVector.fromStrings(
        "{'data': 'TEST1'}", "{'\\u0064\\u0061t\\u0061': 'TEST2'}");
         ColumnVector expected = ColumnVector.fromStrings("TEST1", "TEST2");
         ColumnVector output = JSONUtils.getJsonObject(input, query)) {
      assertColumnsAreEqual(expected, output);
    }
  }

  @Test
  void getJsonObjectTest_testUCS2Surrogates() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("package_name")
    };
    try (ColumnVector input = ColumnVector.fromStrings(
        "{'package_name': 'TEST1'}", "{'package_name': '\\uD83E\\uDD66'}");
         ColumnVector expected = ColumnVector.fromStrings("TEST1", "\uD83E\uDD66");
         ColumnVector output = JSONUtils.getJsonObject(input, query)) {
      assertColumnsAreEqual(expected, output);
    }
  }

  /**
   * Test path: '$.store.book[*].reader[*].age'
   * When 'book' array size is one, then return one dimension array,
   * When 'book' array size is bigger than one, then return two dimensions array.
   *
   */
  @Test
  void getJsonObjectTest_TwoWildcards() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("store"),
        namedPath("book"),
        wildcardPath(),
        namedPath("reader"),
        wildcardPath(),
        namedPath("age")
    };
    try (ColumnVector input = ColumnVector.fromStrings(
        // json: two book entries and four readers
        "    {                              " +
            "  'store': {                   " +
            "    'book': [{                 " +
            "      'author': 'jack',        " +
            "      'title': 'war',          " +
            "      'category': 'fiction',   " +
            "      'reader': [{             " +
            "        'age': 11,             " +
            "        'name': 'bob'          " +
            "      }, {                     " +
            "        'age': 12,             " +
            "        'name': 'jack'         " +
            "      }]                       " +
            "    }, {                       " +
            "      'author': 'jack',        " +
            "      'title': 'war',          " +
            "      'category': 'fiction',   " +
            "      'reader': [{             " +
            "        'age': 21,             " +
            "        'name': 'bob'          " +
            "      }, {                     " +
            "        'age': 22,             " +
            "        'name': 'jack'         " +
            "      }]                       " +
            "    }]                         " +
            "  }                            " +
            "}                              ",

        // json: one book entry and two readers
        "{                                  " +
            "  'store': {                   " +
            "    'book': [                  " +
            "      {                        " +
            "        'author': 'jack',      " +
            "        'title': 'war',        " +
            "        'category': 'fiction', " +
            "        'reader': [            " +
            "          {                    " +
            "            'age': 11,         " +
            "            'name': 'bob'      " +
            "          },                   " +
            "          {                    " +
            "            'age': 12,         " +
            "            'name': 'jack'     " +
            "          }                    " +
            "        ]                      " +
            "      }                        " +
            "    ]                          " +
            "  }                            " +
            "}                              ");
        ColumnVector expected = ColumnVector.fromStrings(
            "[[11,12],[21,22]]",
            "[11,12]");
        ColumnVector output = JSONUtils.getJsonObject(input, query)) {
      assertColumnsAreEqual(expected, output);
    }
  }

  /**
   * A field name must be quote-delimited; accepting any byte would parse documents Spark rejects.
   */
  @Test
  void getJsonObjectTest_FieldNameRequiresQuoteDelimiter() {
    try (ColumnVector input = ColumnVector.fromStrings("{xax:1}", "{aa:1}", "{ xax :1}");
         ColumnVector expected = ColumnVector.fromStrings(null, null, null);
         ColumnVector out = JSONUtils.getJsonObject(input, new JSONUtils.PathInstructionJni[0])) {
      assertColumnsAreEqual(expected, out);
    }
    try (ColumnVector input = ColumnVector.fromStrings("{\"a\":1,xbx:2}");
         ColumnVector expected = ColumnVector.fromStrings((String) null);
         ColumnVector out = JSONUtils.getJsonObject(input,
             new JSONUtils.PathInstructionJni[] { namedPath("b") })) {
      assertColumnsAreEqual(expected, out);
    }
  }

  /**
   * Jackson rejects a root-level scalar followed by junk, so the row is null.
   */
  @Test
  void getJsonObjectTest_RootScalarWithTrailingJunkIsNull() {
    try (ColumnVector input = ColumnVector.fromStrings(
             "truex", "trueX", "123abc", "1e5x", "nullx", "1,2", "falsex", "true_", "true0",
             "true\u007f");
         ColumnVector expected = ColumnVector.fromStrings(
             null, null, null, null, null, null, null, null, null, null);
         ColumnVector out = JSONUtils.getJsonObject(input, new JSONUtils.PathInstructionJni[0])) {
      assertColumnsAreEqual(expected, out);
    }
  }

  /**
   * A non-ASCII letter continues a Java identifier, so it keeps a root keyword going and nulls the
   * row, as an ASCII letter does. Currency symbols count too, which is why the euro sign nulls.
   */
  @Test
  void getJsonObjectTest_RootKeywordNonAsciiContinuationIsNull() {
    try (ColumnVector input = ColumnVector.fromStrings(
             "true\u00E9", "true\u03C0", "true\u20AC", "true\u00F1",
             "false\u00E9", "null\u00E9", "true\u00E9x");
         ColumnVector expected = ColumnVector.fromStrings(
             null, null, null, null, null, null, null);
         ColumnVector out = JSONUtils.getJsonObject(input, new JSONUtils.PathInstructionJni[0])) {
      assertColumnsAreEqual(expected, out);
    }
  }

  // ---- getJsonObjectTest_EscapeUnicodeReescape ----
  /**
   * A unicode escape decoding to a quote, backslash, or control character must be re-emitted
   * escaped, not only the two-char form, otherwise the re-serialized output is invalid JSON.
   */
  @Test
  void getJsonObjectTest_EscapeUnicodeReescape() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[0];

    String JSON1 = "{'a':'\\u0022'}";  // decodes to a quote; must re-escape
    String JSON2 = "{'a':'\\u005c'}";  // decodes to a backslash
    String JSON3 = "['\\u0001']";      // control char with no short escape form
    String JSON4 = "{'a':'\\u000a'}";  // newline; short escape form
    String JSON5 = "{'a':'\\u0010'}";  // lowest control char needing a 1 high digit
    String JSON6 = "{'a':'\\u001f'}";  // highest control char; lowercase input hex

    String expectedStr1 = "{\"a\":\"\\\"\"}";
    String expectedStr2 = "{\"a\":\"\\\\\"}";
    String expectedStr3 = "[\"\\u0001\"]";
    String expectedStr4 = "{\"a\":\"\\n\"}";
    String expectedStr5 = "{\"a\":\"\\u0010\"}";
    String expectedStr6 = "{\"a\":\"\\u001F\"}";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(
            JSON1, JSON2, JSON3, JSON4, JSON5, JSON6);
        ColumnVector expected = ColumnVector.fromStrings(
            expectedStr1, expectedStr2, expectedStr3, expectedStr4, expectedStr5, expectedStr6);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  // ---- getJsonObjectTest_UnescapedLoneSurrogateReturnsNull ----
  /**
   * A lone or broken UTF-16 surrogate on the unescaped scalar-leaf path nulls the whole row:
   * Jackson `writeRaw` throws on one and Spark maps that exception to null.
   */
  @Test
  void getJsonObjectTest_UnescapedLoneSurrogateReturnsNull() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("a")
    };

    String JSON1 = "{'a':'\\uD800'}"; // lone high surrogate
    String JSON2 = "{'a':'\\uDC00'}"; // lone low surrogate
    String JSON3 = "{'a':'\\uD800A'}"; // high surrogate followed by a non-low character
    String JSON4 = "{'a':'abc\\uD800'}"; // surrogate trailing valid text

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(
            JSON1, JSON2, JSON3, JSON4);
        ColumnVector expected = ColumnVector.fromStrings(
            null, null, null, null);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  // ---- getJsonObjectTest_EscapedRawAstralCharBecomesSurrogatePair ----
  /**
   * On the escaped path a raw astral character is emitted as an uppercase surrogate-pair escape,
   * matching Jackson `writeString`, which never combines surrogate pairs.
   */
  @Test
  void getJsonObjectTest_EscapedRawAstralCharBecomesSurrogatePair() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[0];

    // Raw astral characters, not escapes. U+10000 is the boundary where the surrogate offset is
    // zero and both units are their range minimums.
    String JSON1 = "{'a':'\uD83D\uDE00'}";
    String JSON2 = "{'a':'\uD800\uDC00'}";
    String expectedStr1 = "{\"a\":\"\\uD83D\\uDE00\"}";
    String expectedStr2 = "{\"a\":\"\\uD800\\uDC00\"}";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1, JSON2);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr1, expectedStr2);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  // ---- getJsonObjectTest_EscapedSurrogateReemittedAsUppercaseEscape ----
  /**
   * On the escaped path every surrogate code unit is re-emitted as an uppercase escape, whether
   * the pair is valid, lone, or broken.
   */
  @Test
  void getJsonObjectTest_EscapedSurrogateReemittedAsUppercaseEscape() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[0];

    String JSON1 = "{'a':'\\uD83D\\uDE00'}"; // valid surrogate pair
    String JSON2 = "{'a':'\\uD800'}"; // lone high surrogate
    String JSON3 = "{'a':'\\uDC00'}"; // lone low surrogate
    String JSON4 = "{'a':'\\uD800A'}"; // high surrogate followed by a non-low character
    String JSON5 = "{'a':'\\ud83d\\ude00'}"; // lowercase input hex; output must still be upper

    String expectedStr1 = "{\"a\":\"\\uD83D\\uDE00\"}";
    String expectedStr2 = "{\"a\":\"\\uD800\"}";
    String expectedStr3 = "{\"a\":\"\\uDC00\"}";
    String expectedStr4 = "{\"a\":\"\\uD800A\"}";
    String expectedStr5 = "{\"a\":\"\\uD83D\\uDE00\"}";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(
            JSON1, JSON2, JSON3, JSON4, JSON5);
        ColumnVector expected = ColumnVector.fromStrings(
            expectedStr1, expectedStr2, expectedStr3, expectedStr4, expectedStr5);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  // ---- getJsonObjectTest_UnescapedRawAstralCharPreserved ----
  /**
   * On the unescaped scalar-leaf path a valid astral character passes through as its 4-byte
   * UTF-8; only a lone or broken surrogate makes Jackson `writeRaw` throw.
   */
  @Test
  void getJsonObjectTest_UnescapedRawAstralCharPreserved() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("a")
    };

    // The raw astral character U+1F600, returned unchanged.
    String JSON1 = "{'a':'\uD83D\uDE00'}";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1);
        ColumnVector expected = ColumnVector.fromStrings("\uD83D\uDE00");
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  // ---- getJsonObjectTest_LoneSurrogateUnderWildcardMatchesSparkRawValue ----
  /**
   * Under a single wildcard the leaf goes through Spark's StringWriter buffer and then
   * writeRawValue: a lone surrogate makes that raw write throw and Spark nulls the whole row,
   * while a valid surrogate pair stays raw 4-byte UTF-8. The nested two-wildcard route
   * re-serializes through the escaping writer and keeps the lone surrogate escaped.
   */
  @Test
  void getJsonObjectTest_LoneSurrogateUnderWildcardMatchesSparkRawValue() {
    JSONUtils.PathInstructionJni[] wildcardQuery = new JSONUtils.PathInstructionJni[] {
        wildcardPath()
    };

    // Two elements keep the outer array, so the surrogate sits beside a clean value.
    String JSON1 = "['\\uD800','ok']";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1);
        ColumnVector expected = ColumnVector.fromStrings((String) null);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, wildcardQuery)) {
      assertColumnsAreEqual(expected, actual);
    }

    // A valid surrogate pair survives writeRawValue as raw UTF-8, not re-escaped.
    String JSON2 = "['\\uD83D\\uDE00','ok']";
    String expectedStr2 = "[\"😀\",\"ok\"]";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON2);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr2);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, wildcardQuery)) {
      assertColumnsAreEqual(expected, actual);
    }

    // A nested wildcard is not a single wildcard: the leaf is re-serialized with escapes.
    JSONUtils.PathInstructionJni[] nestedQuery = new JSONUtils.PathInstructionJni[] {
        wildcardPath(), wildcardPath()
    };
    String JSON3 = "[['\\uD800','ok']]";
    String expectedStr3 = "[\"\\uD800\",\"ok\"]";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON3);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr3);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, nestedQuery)) {
      assertColumnsAreEqual(expected, actual);
    }

    // A single wildcard match stays unwrapped but keeps its quotes.
    String JSON4 = "['hello']";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON4);
        ColumnVector expected = ColumnVector.fromStrings("\"hello\"");
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, wildcardQuery)) {
      assertColumnsAreEqual(expected, actual);
    }

    // Quotes, backslashes, and control bytes re-escape inside the StringWriter buffer.
    String JSON5 = "['a\"b','c\\\\d','e\\nf','g\\u0010h']";
    String expectedStr5 = "[\"a\\\"b\",\"c\\\\d\",\"e\\nf\",\"g\\u0010h\"]";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON5);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr5);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, wildcardQuery)) {
      assertColumnsAreEqual(expected, actual);
    }

    // Separators resume after a buffered leaf, matching Jackson's array item handling.
    String JSON6 = "['a','b']";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON6);
        ColumnVector expected = ColumnVector.fromStrings("[\"a\",\"b\"]");
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, wildcardQuery)) {
      assertColumnsAreEqual(expected, actual);
    }

    // $[0][*] routes through Case 7 with the outer generator: no StringWriter, so a lone
    // surrogate re-escapes instead of nulling the row.
    JSONUtils.PathInstructionJni[] indexWildcardQuery = new JSONUtils.PathInstructionJni[] {
        indexPath(0), wildcardPath()
    };
    String JSON7 = "[['\\uD800','ok']]";
    String expectedStr7 = "[\"\\uD800\",\"ok\"]";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON7);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr7);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, indexWildcardQuery)) {
      assertColumnsAreEqual(expected, actual);
    }

    // Case 6's StringWriter scope covers container descendants: a lone surrogate anywhere in
    // the subtree nulls the row, a valid pair stays raw, and field names are checked too.
    String JSON8 = "[{\"a\":\"\\uD800\"},{\"a\":\"ok\"}]";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON8);
        ColumnVector expected = ColumnVector.fromStrings((String) null);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, wildcardQuery)) {
      assertColumnsAreEqual(expected, actual);
    }
    String JSON9 = "[{\"a\":\"\\uD83D\\uDE00\"},{\"a\":\"ok\"}]";
    String expectedStr9 = "[{\"a\":\"😀\"},{\"a\":\"ok\"}]";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON9);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr9);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, wildcardQuery)) {
      assertColumnsAreEqual(expected, actual);
    }
    String JSON10 = "[{\"\\uD800\":1},{\"b\":2}]";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON10);
        ColumnVector expected = ColumnVector.fromStrings((String) null);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, wildcardQuery)) {
      assertColumnsAreEqual(expected, actual);
    }
    String JSON11 = "[{\"\\uD83D\\uDE00\":1},{\"b\":2}]";
    String expectedStr11 = "[{\"😀\":1},{\"b\":2}]";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON11);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr11);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, wildcardQuery)) {
      assertColumnsAreEqual(expected, actual);
    }

    // Wildcard and index paths nested under Case 6 inherit the StringWriter scope: a lone
    // surrogate in a nested string nulls the row, a valid pair stays raw.
    JSONUtils.PathInstructionJni[] nestedWildcardQuery = new JSONUtils.PathInstructionJni[] {
        wildcardPath(), namedPath("a"), wildcardPath()
    };
    String JSON14 = "[{\"a\":[\"\\uD800\"]},{\"a\":[\"ok\"]}]";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON14);
        ColumnVector expected = ColumnVector.fromStrings((String) null);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, nestedWildcardQuery)) {
      assertColumnsAreEqual(expected, actual);
    }
    String JSON15 = "[{\"a\":[\"\\uD83D\\uDE00\"]},{\"a\":[\"ok\"]}]";
    String expectedStr15 = "[[\"😀\"],[\"ok\"]]";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON15);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr15);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, nestedWildcardQuery)) {
      assertColumnsAreEqual(expected, actual);
    }

    JSONUtils.PathInstructionJni[] indexUnderWildcardQuery = new JSONUtils.PathInstructionJni[] {
        wildcardPath(), indexPath(0)
    };
    String JSON16 = "[[\"\\uD800\"],[\"ok\"]]";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON16);
        ColumnVector expected = ColumnVector.fromStrings((String) null);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, indexUnderWildcardQuery)) {
      assertColumnsAreEqual(expected, actual);
    }
    String JSON17 = "[[\"\\uD83D\\uDE00\"],[\"ok\"]]";
    String expectedStr17 = "[\"😀\",\"ok\"]";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON17);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr17);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, indexUnderWildcardQuery)) {
      assertColumnsAreEqual(expected, actual);
    }

    // FLATTEN entered inside Case 6 keeps the raw-value scope for its own descendants.
    JSONUtils.PathInstructionJni[] flattenInWildcardQuery = new JSONUtils.PathInstructionJni[] {
        wildcardPath(), wildcardPath(), wildcardPath(), namedPath("a"), wildcardPath()
    };
    String JSON12 = "[[{\"a\":[\"\\uD800\",\"ok\"]}]]";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON12);
        ColumnVector expected = ColumnVector.fromStrings((String) null);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, flattenInWildcardQuery)) {
      assertColumnsAreEqual(expected, actual);
    }
    String JSON13 = "[[{\"a\":[\"\\uD83D\\uDE00\",\"ok\"]}]]";
    String expectedStr13 = "[[\"😀\",\"ok\"]]";
    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON13);
        ColumnVector expected = ColumnVector.fromStrings(expectedStr13);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, flattenInWildcardQuery)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  // ---- getJsonObjectTest_FieldNameWithLoneSurrogateDoesNotMatch ----
  /**
   * A JSON key that contains an escaped lone surrogate must not match a query name that lacks it.
   * Spark compares field names as full UTF-16 code-unit sequences (Jackson), so a key carrying a
   * lone surrogate plus 'a' is two code units and cannot equal the single-unit query "a". Pins the
   * field-name-matching side of lone-surrogate handling: the surrogate is not skipped in a match.
   */
  @Test
  void getJsonObjectTest_FieldNameWithLoneSurrogateDoesNotMatch() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("a")
    };

    // Key is an escaped lone surrogate followed by 'a'; it must not collapse to "a".
    String JSON1 = "{'\\uD800a': 1}"; // only key is the surrogate key -> no match -> null
    String JSON2 = "{'\\uD800a': 1, 'a': 2}"; // real "a" matches, surrogate key does not -> "2"

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1, JSON2);
        ColumnVector expected = ColumnVector.fromStrings(null, "2");
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  // ---- getJsonObjectTest_LoneSurrogateDoesNotLeakToLaterValue ----
  /**
   * A lone surrogate earlier in the document must not affect a later, clean value. Spark decides
   * this per string token, so the parser must not carry the flag across token boundaries.
   */
  @Test
  void getJsonObjectTest_LoneSurrogateDoesNotLeakToLaterValue() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("a")
    };

    // Lone surrogate in an earlier KEY, then in an earlier VALUE; "a" is clean in both.
    String JSON1 = "{'\\uD800k':'x', 'a':'ok'}";
    String JSON2 = "{'k':'\\uD800', 'a':'ok'}";

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(JSON1, JSON2);
        ColumnVector expected = ColumnVector.fromStrings("ok", "ok");
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  // ---- getJsonObjectTest_LoneSurrogateNullsOnlyItsOwnRow ----
  /**
   * A row nulled by a lone surrogate must not disturb its neighbours. Each row is written by its
   * own thread into a shared output buffer, and a nulled row returns before writing so it commits
   * zero bytes; a row that wrote bytes and then nulled would shift the next row's output.
   * Alternating nulled and written rows over 70 rows also crosses the 32- and 64-row mask edges.
   */
  @Test
  void getJsonObjectTest_LoneSurrogateNullsOnlyItsOwnRow() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("a")
    };

    int rowCount = 70;
    String[] docs = new String[rowCount];
    String[] expectedRows = new String[rowCount];
    for (int i = 0; i < rowCount; i++) {
      if (i % 2 == 0) {
        docs[i] = "{'a':'\\uD800'}";
        expectedRows[i] = null;
      } else {
        docs[i] = "{'a':'v" + i + "'}";
        expectedRows[i] = "v" + i;
      }
    }

    try (
        ColumnVector jsonCv = ColumnVector.fromStrings(docs);
        ColumnVector expected = ColumnVector.fromStrings(expectedRows);
        ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  // ---- UTF8_DOC_PREFIX ----
  private static final String UTF8_DOC_PREFIX = "7B2261223A22";

  // ---- UTF8_DOC_SUFFIX ----
  private static final String UTF8_DOC_SUFFIX = "227D";

  // ---- UTF8_INPUT_DOCS ----
  private static final String[] UTF8_INPUT_DOCS = {
        "7B2261223A22EDA080227D",            // cesu8_lone_high
        "7B2261223A22EDB080227D",            // cesu8_lone_low
        "7B2261223A22EDA0BDEDB880227D",      // cesu8_pair_emoji
        "7B2261223A22C080227D",              // overlong_2byte
        "7B2261223A22E08080227D",            // overlong_3byte
        "7B2261223A22E4B8227D",              // truncated_3byte
        "7B2261223A22F09F98227D",            // truncated_4byte
        // A four-byte lead with fewer than four bytes left, the only way to reach the lookahead
        // clamp on the fourth byte.
        "7B2261223A22F09F227D",              // truncated_4byte_short
        "7B2261223A2280227D",                // bare_continuation
        "7B2261223A22F5227D",                // bad_lead_F5
        "7B2261223A22FF227D",                // bad_lead_FF
        "7B2261223A22ED9FBF227D",            // valid_below_surr
        "7B2261223A22F48FBFBF227D",          // valid_max_astral
        "7B2261223A22F4908080227D",          // above_10FFFF
        "7B2261223A2241EDA08042227D",        // mixed_A_bad_B
        "7B2261223A22E428AD227D",            // b2_not_cont
        "7B2261223A22E4B828227D",            // b3_not_cont
        "7B2261223A22E4B8AD227D",            // valid_3byte_cjk
        "7B2261223A22C228227D",              // c2_bad_cont
        "7B2261223A22F09F9828227D",          // f0_bad_b4
        "7B2261223A22F09F9880227D",          // valid_astral
        "7B2261223A22C3A9227D",              // valid_2byte
        "7B2261223A22DFBF227D",              // valid_2byte_max
  };

  // ---- UTF8_EXPECTED_UNESCAPED ----
  // Rows 12 and 21 hold astral characters, which the escaped writer re-emits as surrogate-pair
  // escapes (uppercase); their entries live in UTF8_EXPECTED_ASTRAL_REESCAPED for that path.
  private static final String[] UTF8_EXPECTED_UNESCAPED = {
        "EFBFBD",                            // cesu8_lone_high
        "EFBFBD",                            // cesu8_lone_low
        "EFBFBDEFBFBD",                      // cesu8_pair_emoji
        "EFBFBDEFBFBD",                      // overlong_2byte
        "EFBFBDEFBFBDEFBFBD",                // overlong_3byte
        "EFBFBD",                            // truncated_3byte
        "EFBFBD",                            // truncated_4byte
        "EFBFBD",                            // truncated_4byte_short
        "EFBFBD",                            // bare_continuation
        "EFBFBD",                            // bad_lead_F5
        "EFBFBD",                            // bad_lead_FF
        "ED9FBF",                            // valid_below_surr
        "F48FBFBF",                          // valid_max_astral
        "EFBFBDEFBFBDEFBFBDEFBFBD",          // above_10FFFF
        "41EFBFBD42",                        // mixed_A_bad_B
        "EFBFBD28EFBFBD",                    // b2_not_cont
        "EFBFBD28",                          // b3_not_cont
        "E4B8AD",                            // valid_3byte_cjk
        "EFBFBD28",                          // c2_bad_cont
        "EFBFBD28",                          // f0_bad_b4
        "F09F9880",                          // valid_astral
        "C3A9",                              // valid_2byte
        "DFBF",                              // valid_2byte_max
  };

  // The escaped writer re-emits an astral character as its surrogate-pair escape with uppercase
  // hex digits; the astral rows (12: U+10FFFF, 21: U+1F600) differ from UTF8_EXPECTED_UNESCAPED
  // on that path only. Lengths stay 23 so the shared hexRows prefix/suffix helpers still index
  // both arrays in lockstep.
  private static final String[] UTF8_EXPECTED_ASTRAL_REESCAPED = {
        "EFBFBD",                            // cesu8_lone_high
        "EFBFBD",                            // cesu8_lone_low
        "EFBFBDEFBFBD",                      // cesu8_pair_emoji
        "EFBFBDEFBFBD",                      // overlong_2byte
        "EFBFBDEFBFBDEFBFBD",                // overlong_3byte
        "EFBFBD",                            // truncated_3byte
        "EFBFBD",                            // truncated_4byte
        "EFBFBD",                            // truncated_4byte_short
        "EFBFBD",                            // bare_continuation
        "EFBFBD",                            // bad_lead_F5
        "EFBFBD",                            // bad_lead_FF
        "ED9FBF",                            // valid_below_surr
        "5C75444246465C7544464646",          // valid_max_astral -> \uDBFF\uDFFF
        "EFBFBDEFBFBDEFBFBDEFBFBD",          // above_10FFFF
        "41EFBFBD42",                        // mixed_A_bad_B
        "EFBFBD28EFBFBD",                    // b2_not_cont
        "EFBFBD28",                          // b3_not_cont
        "E4B8AD",                            // valid_3byte_cjk
        "EFBFBD28",                          // c2_bad_cont
        "EFBFBD28",                          // f0_bad_b4
        "5C75443833445C7544453030",          // valid_astral -> \uD83D\uDE00
        "C3A9",                              // valid_2byte
        "DFBF",                              // valid_2byte_max
  };

  /** Decodes each hex string into the raw bytes of one UTF-8 row for fromUTF8Strings. */
  private static byte[][] hexRows(String... hexDocs) {
    byte[][] rows = new byte[hexDocs.length][];
    for (int i = 0; i < hexDocs.length; i++) {
      String hex = hexDocs[i];
      byte[] row = new byte[hex.length() / 2];
      for (int j = 0; j < row.length; j++) {
        row[j] = (byte) Integer.parseInt(hex.substring(2 * j, 2 * j + 2), 16);
      }
      rows[i] = row;
    }
    return rows;
  }

  /**
   * Extracts the value portion (hex) of a {"a":<value>} doc built as
   * 7B2261 223A22 <value> 227D, i.e. everything between the two literals.
   */
  private static String utf8Sequence(String hexDoc) {
    int start = hexDoc.indexOf("223A22");
    if (start < 0) {
      throw new IllegalArgumentException("not a key:value hex doc: " + hexDoc);
    }
    start += "223A22".length();
    int end = hexDoc.lastIndexOf("227D");
    if (end < start) {
      throw new IllegalArgumentException("no closing suffix in hex doc: " + hexDoc);
    }
    return hexDoc.substring(start, end);
  }

  // ---- getJsonObjectTest_MalformedUtf8ReplacedOnUnescapedPath ----
  /**
   * Unescaped scalar leaf: copying the raw bytes through would leave invalid UTF-8 in the column.
   */
  @Test
  void getJsonObjectTest_MalformedUtf8ReplacedOnUnescapedPath() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] { namedPath("a") };
    try (ColumnVector jsonCv = ColumnVector.fromUTF8Strings(hexRows(UTF8_INPUT_DOCS));
         ColumnVector expected = ColumnVector.fromUTF8Strings(hexRows(UTF8_EXPECTED_UNESCAPED));
         ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  // ---- getJsonObjectTest_MalformedUtf8ReplacedOnEscapedPath ----
  /**
   * The same corpus on the escaped path, which an empty query takes. The replacement bytes are
   * identical across styles, but a valid astral character re-emits as its surrogate-pair escape
   * on this path, so rows 12 and 21 carry the re-escaped expectations.
   */
  @Test
  void getJsonObjectTest_MalformedUtf8ReplacedOnEscapedPath() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[0];
    String[] expectedDocs = new String[UTF8_EXPECTED_ASTRAL_REESCAPED.length];
    for (int i = 0; i < expectedDocs.length; i++) {
      expectedDocs[i] = UTF8_DOC_PREFIX + UTF8_EXPECTED_ASTRAL_REESCAPED[i] + UTF8_DOC_SUFFIX;
    }
    try (ColumnVector jsonCv = ColumnVector.fromUTF8Strings(hexRows(UTF8_INPUT_DOCS));
         ColumnVector expected = ColumnVector.fromUTF8Strings(hexRows(expectedDocs));
         ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  // ---- getJsonObjectTest_MalformedUtf8ReplacedInFieldName ----
  /**
   * The same writer produces field names, so the corpus must be replaced identically in a key.
   * Each document is one corpus sequence used as the key of {"<key>":"v"}. As on the value
   * escaped path, the astral key rows re-emit as surrogate-pair escapes.
   */
  @Test
  void getJsonObjectTest_MalformedUtf8ReplacedInFieldName() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[0];
    String[] inputDocs = new String[UTF8_INPUT_DOCS.length];
    String[] expectedDocs = new String[UTF8_INPUT_DOCS.length];
    for (int i = 0; i < inputDocs.length; i++) {
      // The two literals are hex for {" and ":"v"} around the key.
      inputDocs[i] = "7B22" + utf8Sequence(UTF8_INPUT_DOCS[i]) + "223A2276227D";
      expectedDocs[i] = "7B22" + UTF8_EXPECTED_ASTRAL_REESCAPED[i] + "223A2276227D";
    }
    try (ColumnVector jsonCv = ColumnVector.fromUTF8Strings(hexRows(inputDocs));
         ColumnVector expected = ColumnVector.fromUTF8Strings(hexRows(expectedDocs));
         ColumnVector actual = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, actual);
    }
  }

  // ---- getJsonObjectTest_MalformedUtf8InFieldNameMatchesReplacementPath ----
  /**
   * A key that held malformed bytes is reached by a path spelled with U+FFFD; matching the raw
   * bytes would leave it unreachable from any path.
   */
  @Test
  void getJsonObjectTest_MalformedUtf8InFieldNameMatchesReplacementPath() {
    JSONUtils.PathInstructionJni[] query =
        new JSONUtils.PathInstructionJni[] { namedPath("a\uFFFDb") };
    // {"a<FF>b":"v"} -- one malformed byte between two ASCII letters of the key.
    try (ColumnVector jsonCv = ColumnVector.fromUTF8Strings(hexRows("7B2261FF62223A2276227D"));
         ColumnVector expected = ColumnVector.fromStrings("v");
         ColumnVector out = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, out);
    }
  }

  // ---- getJsonObjectTest_MalformedUtf8InFieldNameDoesNotMatchRawBytePath ----
  /**
   * The same key must not match a path spelled with the raw malformed byte.
   */
  @Test
  void getJsonObjectTest_MalformedUtf8InFieldNameDoesNotMatchRawBytePath() {
    JSONUtils.PathInstructionJni[] query =
        new JSONUtils.PathInstructionJni[] { namedPath("ab") };
    try (ColumnVector jsonCv = ColumnVector.fromUTF8Strings(hexRows("7B2261FF62223A2276227D"));
         ColumnVector expected = ColumnVector.fromStrings(new String[] { null });
         ColumnVector out = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, out);
    }
  }

  // ---- getJsonObjectTest_MalformedUtf8OutgrowsInputRow ----
  /**
   * One input byte expands to the three of U+FFFD, so an unescaped value can outgrow its row.
   * That drives the out-of-bound path, which relaunches with exact sizes.
   */
  @Test
  void getJsonObjectTest_MalformedUtf8OutgrowsInputRow() {
    StringBuilder doc = new StringBuilder("7B2261223A22");
    StringBuilder expectedHex = new StringBuilder();
    for (int i = 0; i < 16; ++i) {
      doc.append("FF");
      expectedHex.append("EFBFBD");
    }
    doc.append("227D");
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] { namedPath("a") };
    try (ColumnVector jsonCv = ColumnVector.fromUTF8Strings(hexRows(doc.toString()));
         ColumnVector expected = ColumnVector.fromUTF8Strings(hexRows(expectedHex.toString()));
         ColumnVector out = JSONUtils.getJsonObject(jsonCv, query)) {
      assertColumnsAreEqual(expected, out);
    }
  }

  // ---- getJsonObjectTest_MalformedUtf8MergedWalkReplacesAndMatches ----
  /**
   * The merged multi-path walk matches keys decoded to U+FFFD and rewrites malformed bytes in
   * the selected output; the fixture clears the row floor (32) and the four-path minimum that
   * admit the merged route. Java has no merged-route hook, so routing is asserted by shape: the
   * pad member lifts the sampled request's average above the five-member denial band, without
   * which the batch falls to the per-path evaluator and the merged walk never runs.
   */
  @Test
  void getJsonObjectTest_MalformedUtf8MergedWalkReplacesAndMatches() {
    List<JSONUtils.PathInstructionJni> pathA = Arrays.asList(namedPath("a"));
    List<JSONUtils.PathInstructionJni> pathB = Arrays.asList(namedPath("b"));
    List<JSONUtils.PathInstructionJni> pathC = Arrays.asList(namedPath("c"));
    List<JSONUtils.PathInstructionJni> pathFF = Arrays.asList(namedPath("a\uFFFDb"));
    List<List<JSONUtils.PathInstructionJni>> paths = Arrays.asList(pathA, pathB, pathC, pathFF);
    // Hex for {"a":"a1","b":"b<FF>1","c":"c1","a<FF>b":{"d":"v<FF>"}}; each raw 0xFF is malformed
    // UTF-8. The merged walk decodes the name to a<U+FFFD>b for matching and the writer replaces
    // every malformed run in the selected outputs. The doc closes BOTH braces: the original
    // fixture stopped one byte short, truncating the object and nulling every path. The pad
    // member sits inside the outer object and lifts the row average above the sampled request's
    // five-member denial band, without which the batch falls to the per-path evaluator and the
    // merged walk never runs.
    StringBuilder docHex = new StringBuilder();
    docHex.append("7B2261223A226131222C2262223A2262FF31222C2263223A226331222C");
    docHex.append("2261FF62223A7B2264223A2276FF227D");
    docHex.append("2C22706164223A22");
    for (int j = 0; j < 3000; j++) {
      docHex.append("70");
    }
    docHex.append("227D227D");
    String[] inputDocs = new String[64];
    String[] expectedAHex = new String[64];
    String[] expectedBHex = new String[64];
    String[] expectedCHex = new String[64];
    String[] expectedFFHex = new String[64];
    for (int i = 0; i < 64; i++) {
      inputDocs[i]    = docHex.toString();
      expectedAHex[i] = "6131";
      expectedBHex[i] = "62EFBFBD31";
      expectedCHex[i] = "6331";
      expectedFFHex[i] = "7B2264223A2276EFBFBD227D";
    }
    try (ColumnVector input = ColumnVector.fromUTF8Strings(hexRows(inputDocs));
         ColumnVector expectedA = ColumnVector.fromUTF8Strings(hexRows(expectedAHex));
         ColumnVector expectedB = ColumnVector.fromUTF8Strings(hexRows(expectedBHex));
         ColumnVector expectedC = ColumnVector.fromUTF8Strings(hexRows(expectedCHex));
         ColumnVector expectedFF = ColumnVector.fromUTF8Strings(hexRows(expectedFFHex))) {
      ColumnVector[] actual = JSONUtils.getJsonObjectMultiplePaths(input, paths);
      try {
        assertColumnsAreEqual(expectedA, actual[0]);
        assertColumnsAreEqual(expectedB, actual[1]);
        assertColumnsAreEqual(expectedC, actual[2]);
        assertColumnsAreEqual(expectedFF, actual[3]);
      } finally {
        for (ColumnVector cv : actual) {
          cv.close();
        }
      }
    }
  }

  /**
   * Test select wildcard from array.
   * E.g.: path: '$.a[*]'
   */
  @Test
  void getJsonObjectTest_TestSelectWildcardFromArray() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("a"),
        wildcardPath()
    };
    try (ColumnVector input = ColumnVector.fromStrings(
        // json row 0
        "             {                                 " +
            "           'a' : [1]                       " +
            "         }                                 ",

        // json row 1
        "             {                                 " +
            "           'a' : [[1]]                     " +
            "         }                                 ",

        // json row 2
        "             {                                 " +
            "           'a' : [1,2,3]                   " +
            "         }                                 ",

        // json row 3
        "             {                                 " +
            "           'a' : [[1,2,3]]                 " +
            "         }                                 ");
        ColumnVector expected = ColumnVector.fromStrings(
            "1",
            "[1]",
            "[1,2,3]",
            "[1,2,3]");
        ColumnVector output = JSONUtils.getJsonObject(input, query)) {
      assertColumnsAreEqual(expected, output);
    }
  }

  /**
   * Test consecutive two select wildcard from array.
   * E.g.: Path is '$.a[*].b[*]'
   */
  @Test
  void getJsonObjectTest_TestConsecutiveTwoSelectWildcardFromArray() {
    JSONUtils.PathInstructionJni[] query = new JSONUtils.PathInstructionJni[] {
        namedPath("a"),
        wildcardPath(),
        namedPath("b"),
        wildcardPath()
    };
    try (ColumnVector input = ColumnVector.fromStrings(
        // json row 0
        "             {                                 " +
            "           'a' : [                         " +
            "             {                             " +
            "               'b' : [11, 12]              " +
            "             },                            " +
            "             {                             " +
            "               'b' : [21, 22]              " +
            "             }                             " +
            "           ]                               " +
            "         }                                 ",

        // json row 1
        "             {                                 " +
            "           'a' : [                         " +
            "             {                             " +
            "               'b' : [11]                  " +
            "             },                            " +
            "             {                             " +
            "               'b' : [21]                  " +
            "             }                             " +
            "           ]                               " +
            "         }                                 ",

        // json row 2
        "             {                                 " +
            "           'a' : [                         " +
            "             {                             " +
            "               'b' : [11, 12]              " +
            "             }                             " +
            "           ]                               " +
            "         }                                 ",

        // json row 3
        "             {                                 " +
            "           'a' : [                         " +
            "             {                             " +
            "               'b' : [11]                  " +
            "             }                             " +
            "           ]                               " +
            "         }                                 ");

        ColumnVector expected = ColumnVector.fromStrings(
            "[[11,12],[21,22]]",
            "[[11],[21]]",
            "[11,12]",
            "[11]");
        ColumnVector output = JSONUtils.getJsonObject(input, query)) {
      assertColumnsAreEqual(expected, output);
    }
  }

  private JSONUtils.PathInstructionJni wildcardPath() {
    return new JSONUtils.PathInstructionJni(JSONUtils.PathInstructionType.WILDCARD, "", -1);
  }

  private JSONUtils.PathInstructionJni namedPath(String name) {
    return new JSONUtils.PathInstructionJni(JSONUtils.PathInstructionType.NAMED, name, -1);
  }

  private JSONUtils.PathInstructionJni indexPath(int index) {
    return new JSONUtils.PathInstructionJni(JSONUtils.PathInstructionType.INDEX, "", index);
  }

  private String repeat(String value, int count) {
    StringBuilder result = new StringBuilder(value.length() * count);
    for (int i = 0; i < count; i++) {
      result.append(value);
    }
    return result.toString();
  }
}
