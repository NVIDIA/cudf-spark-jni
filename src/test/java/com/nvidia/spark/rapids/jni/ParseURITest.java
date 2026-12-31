/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import java.net.URI;
import java.net.URISyntaxException;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import ai.rapids.cudf.AssertUtils;
import ai.rapids.cudf.ColumnVector;

public class ParseURITest {
  void testProtocol(String[] testData) {
    String[] expectedProtocolStrings = new String[testData.length];
    for (int i=0; i<testData.length; i++) {
      String scheme = null;
      try {
        URI uri = new URI(testData[i]);
        scheme = uri.getScheme();
      } catch (URISyntaxException ex) {
        // leave the scheme null if URI is invalid
      } catch (NullPointerException ex) {
        // leave the scheme null if URI is null
      }
      expectedProtocolStrings[i] = scheme;
    }
    try (ColumnVector v0 = ColumnVector.fromStrings(testData);
      ColumnVector expectedProtocol = ColumnVector.fromStrings(expectedProtocolStrings);
      ColumnVector protocolResult = ParseURI.parseURIProtocol(v0, false)) {
      AssertUtils.assertColumnsAreEqual(expectedProtocol, protocolResult);
    }
  }

  void testHost(String[] testData) {
    String[] expectedHostStrings = new String[testData.length];
    for (int i=0; i<testData.length; i++) {
      String host = null;
      try {
        URI uri = new URI(testData[i]);
        host = uri.getHost();
      } catch (URISyntaxException ex) {
        // leave the host null if URI is invalid
      } catch (NullPointerException ex) {
        // leave the host null if URI is null
      }

      expectedHostStrings[i] = host;
    }
    try (ColumnVector v0 = ColumnVector.fromStrings(testData);
      ColumnVector expectedHost = ColumnVector.fromStrings(expectedHostStrings);
      ColumnVector hostResult = ParseURI.parseURIHost(v0, false)) {
      AssertUtils.assertColumnsAreEqual(expectedHost, hostResult);
    }
  }

  void testQuery(String[] testData) {
    String[] expectedQueryStrings = new String[testData.length];
    for (int i=0; i<testData.length; i++) {
      String query = null;
      try {
        URI uri = new URI(testData[i]);
        query = uri.getRawQuery();
      } catch (URISyntaxException ex) {
        // leave the query null if URI is invalid
      } catch (NullPointerException ex) {
        // leave the query null if URI is null
      }

      expectedQueryStrings[i] = query;
    }
    try (ColumnVector v0 = ColumnVector.fromStrings(testData);
      ColumnVector expectedQuery = ColumnVector.fromStrings(expectedQueryStrings);
      ColumnVector queryResult = ParseURI.parseURIQuery(v0, false)) {
      AssertUtils.assertColumnsAreEqual(expectedQuery, queryResult);
    }
  }

  void testQuery(String[] testData, String param) {
    String[] expectedQueryStrings = new String[testData.length];
    for (int i=0; i<testData.length; i++) {
      String query = null;
      try {
        URI uri = new URI(testData[i]);
        query = uri.getRawQuery();
      } catch (URISyntaxException ex) {
        // leave the query null if URI is invalid
      } catch (NullPointerException ex) {
        // leave the query null if URI is null
      }

      String subquery = null;

      if (query != null) {
        String[] pairs = query.split("&");
        for (String pair : pairs) {
          int idx = pair.indexOf("=");
          if (idx > 0 && pair.substring(0, idx).equals(param)) {
            subquery = pair.substring(idx + 1);
            break;
          }
        }
      }
      expectedQueryStrings[i] = subquery;
    }
    try (ColumnVector v0 = ColumnVector.fromStrings(testData);
      ColumnVector expectedQuery = ColumnVector.fromStrings(expectedQueryStrings);
      ColumnVector queryResult = ParseURI.parseURIQueryWithLiteral(v0, param, false)) {
      AssertUtils.assertColumnsAreEqual(expectedQuery, queryResult);
    }
  }

  void testQuery(String[] testData, String[] params) {
    String[] expectedQueryStrings = new String[testData.length];
    for (int i=0; i<testData.length; i++) {
      String query = null;
      try {
        URI uri = new URI(testData[i]);
        query = uri.getRawQuery();
      } catch (URISyntaxException ex) {
        // leave the query null if URI is invalid
      } catch (NullPointerException ex) {
        // leave the query null if URI is null
      }

      String subquery = null;

      if (query != null) {
        String[] pairs = query.split("&");
        for (String pair : pairs) {
          int idx = pair.indexOf("=");
          if (idx >= 0 && pair.substring(0, idx).equals(params[i])) {
            subquery = pair.substring(idx + 1);
            break;
          }
        }
      }
      expectedQueryStrings[i] = subquery;
    }
    try (ColumnVector v0 = ColumnVector.fromStrings(testData);
      ColumnVector p0 = ColumnVector.fromStrings(params);
      ColumnVector expectedQuery = ColumnVector.fromStrings(expectedQueryStrings);
      ColumnVector queryResult = ParseURI.parseURIQueryWithColumn(v0, p0, false)) {
      AssertUtils.assertColumnsAreEqual(expectedQuery, queryResult);
    }
  }

  void testPath(String[] testData) {
    String[] expectedPathStrings = new String[testData.length];
    for (int i=0; i<testData.length; i++) {
      String path = null;
      try {
        URI uri = new URI(testData[i]);
        path = uri.getRawPath();
      } catch (URISyntaxException ex) {
        // leave the path null if URI is invalid
      } catch (NullPointerException ex) {
        // leave the path null if URI is null
      }
      expectedPathStrings[i] = path;
    }
    try (ColumnVector v0 = ColumnVector.fromStrings(testData);
      ColumnVector expectedPath = ColumnVector.fromStrings(expectedPathStrings);
      ColumnVector pathResult = ParseURI.parseURIPath(v0, false)) {
      AssertUtils.assertColumnsAreEqual(expectedPath, pathResult);
    }
  }

  @Test
  void parseURIAnsiModeTest() {
    String[] validTestData = {
        "https://www.nvidia.com:443/path?query=value#fragment",
        "https://valid.com/path"
    };
    
    String[] invalidTestData = {
        "https://www.nvidia.com:443/path?query=value#fragment",
        "invalid://[bad:IPv6]",
        "https://valid.com/path",
        null
    };
    
    // Test protocol parsing with ANSI mode on valid data
    try (ColumnVector validData = ColumnVector.fromStrings(validTestData);
         ColumnVector protocolResult = ParseURI.parseURIProtocol(validData, true)) {
      try (ColumnVector expectedProtocol = ColumnVector.fromStrings(new String[]{"https", "https"})) {
        AssertUtils.assertColumnsAreEqual(expectedProtocol, protocolResult);
      }
    }
    
    try (ColumnVector invalidData = ColumnVector.fromStrings(invalidTestData)) {
      
      // Non-ANSI mode should work without exception, returning nulls for invalid URLs
      try (ColumnVector protocolResult = ParseURI.parseURIProtocol(invalidData, false);
           ColumnVector expectedProtocol = ColumnVector.fromStrings(new String[]{"https", null, "https", null})) {
        AssertUtils.assertColumnsAreEqual(expectedProtocol, protocolResult);
      }
      
      // ANSI mode should throw exception when encountering invalid URLs
      assertThrows(com.nvidia.spark.rapids.jni.ExceptionWithRowIndex.class, () -> {
        try (ColumnVector protocolResult = ParseURI.parseURIProtocol(invalidData, true)) {
          // Should not reach here
        }
      }, "Expected ExceptionWithRowIndex for invalid URLs in ANSI mode");
    }
  }

  @Test
  void parseURIMissingQueryParamTest() {
    // Test the specific case where query parameter is missing
    String[] testData = {
        "https://secure.payment.com/process?amount=100&currency=USD",  // has 'amount'
        "http://analytics.site.com/track?event=click&user=456",        // no 'amount'
        "ftp://backup.server.com/files/data.csv"                       // no query at all
    };
    
    // Test with non-ANSI mode - should return nulls for missing params
    try (ColumnVector v0 = ColumnVector.fromStrings(testData);
         ColumnVector result = ParseURI.parseURIQueryWithLiteral(v0, "amount", false)) {
      String[] expected = {"100", null, null};
      try (ColumnVector expectedCV = ColumnVector.fromStrings(expected)) {
        AssertUtils.assertColumnsAreEqual(expectedCV, result);
      }
    }
    
    // Test with different missing parameter to make sure it also returns nulls
    try (ColumnVector v0 = ColumnVector.fromStrings(testData);
         ColumnVector result = ParseURI.parseURIQueryWithLiteral(v0, "nonexistent", false)) {
      String[] expected = {null, null, null};
      try (ColumnVector expectedCV = ColumnVector.fromStrings(expected)) {
        AssertUtils.assertColumnsAreEqual(expectedCV, result);
      }
    }
    
    // Test with ANSI mode - should ALSO return nulls for missing params, not throw exceptions
    try (ColumnVector v0 = ColumnVector.fromStrings(testData);
         ColumnVector result = ParseURI.parseURIQueryWithLiteral(v0, "amount", true)) {
      String[] expected = {"100", null, null};
      try (ColumnVector expectedCV = ColumnVector.fromStrings(expected)) {
        AssertUtils.assertColumnsAreEqual(expectedCV, result);
      }
    }
    
    // Test that ANSI mode still throws for truly invalid URLs
    String[] invalidData = {"://completely-malformed"};
    try (ColumnVector v0 = ColumnVector.fromStrings(invalidData)) {
      assertThrows(com.nvidia.spark.rapids.jni.ExceptionWithRowIndex.class, () -> {
        try (ColumnVector result = ParseURI.parseURIQueryWithLiteral(v0, "param", true)) {
          // Should not reach here
        }
      }, "Expected ExceptionWithRowIndex for invalid URL in ANSI mode");
    }
  }

  @Test
  void parseURINullInputTest() {
    // Test that NULL inputs return NULL outputs, not exceptions
    String[] testData = {
        "http://www.abc.com",
        null
    };
    
    // Test HOST parsing with NULL input - non-ANSI mode
    try (ColumnVector v0 = ColumnVector.fromStrings(testData);
         ColumnVector result = ParseURI.parseURIHost(v0, false)) {
      String[] expected = {"www.abc.com", null};
      try (ColumnVector expectedCV = ColumnVector.fromStrings(expected)) {
        AssertUtils.assertColumnsAreEqual(expectedCV, result);
      }
    }
    
    // Test HOST parsing with NULL input - ANSI mode
    try (ColumnVector v0 = ColumnVector.fromStrings(testData);
         ColumnVector result = ParseURI.parseURIHost(v0, true)) {
      String[] expected = {"www.abc.com", null};
      try (ColumnVector expectedCV = ColumnVector.fromStrings(expected)) {
        AssertUtils.assertColumnsAreEqual(expectedCV, result);
      }
    }
  }

  @Test
  void parseURIQueryWithNullKeyAnsiTest() {
    try (ColumnVector urls = ColumnVector.fromStrings("http://", "http://h/?a=1", null);
         ColumnVector keys = ColumnVector.fromStrings(null, "a", "a");
         ColumnVector result = ParseURI.parseURIQueryWithColumn(urls, keys, true);
         ColumnVector expected = ColumnVector.fromStrings(null, "1", null)) {
      AssertUtils.assertColumnsAreEqual(expected, result);
    }

    try (ColumnVector urls = ColumnVector.fromStrings("http://", "http://[::G]/p");
         ColumnVector keys = ColumnVector.fromStrings(null, "a")) {
      ExceptionWithRowIndex error = assertThrows(ExceptionWithRowIndex.class,
          () -> ParseURI.parseURIQueryWithColumn(urls, keys, true).close());
      assertEquals(1, error.getRowIndex());
    }
  }

  @Test
  void parseURIQueryWithEmbeddedNulKeyTest() {
    testQuery(new String[]{"http://example.com/?a=1"}, "a\0b");
  }

  @Test
  void parseURIEdgeCasesTest() {
    String[] testData = {
      "http://user@[::1]:8080/p?q=1", "http://@host/p", "http://@[::1]:80/p",
      "http://u:p@[fe80::1%eth0]:80/p", "http://@/p",
      "http://host:abc/p", "http://user@host:x/p?y=1", "http://host:/p",
      "http://host:65536/p", "http://host:2147483647/p", "http://host:2147483648/p",
      "http://host:0000000000000001/p", "http://host:%31/p", "http://host:１２/p",
      "http://a.1b./p", "http://a.1./p", "http://1.2.3.4./p",
      "http://1/p", "http://1./p", "http://a.1b.c./p", "http://1.2.3.4/p",
      "http://[::1]:x/p", "http://[::1]:2147483648/p", "http://[::1]:/p",
      "http://[::G]/p", "http://[::F]/p", "http://host:[/p",
      "http://h/p?q=\"1\"", "http://h/p?q=%221%22", "p?a=b:c", "?a=b:c",
      "http://", "http://?", "http://#", "http:///p", "//",
      // The next row's leading slash must not turn a single slash into an authority.
      "/", "/p"
    };
    testProtocol(testData);
    testHost(testData);
    testPath(testData);
    testQuery(testData);
    testQuery(testData, "a");
  }

  @Test
  void parseURIEdgeCasesAnsiTest() {
    for (String invalid : new String[]{"http://[::1]:x/p", "http://[::G]/p",
        "http://h/p?q=\"1\"", "http://", "http://user@[1%eth0]/p", "http://host/p?q=a\u2029b"}) {
      try (ColumnVector urls = ColumnVector.fromStrings("http://user@[::1]:8080/p",
          "p?a=b:c", "http://host:abc/p", "http://host:2147483648/p", invalid)) {
        ExceptionWithRowIndex error = assertThrows(ExceptionWithRowIndex.class,
            () -> ParseURI.parseURIHost(urls, true).close(), invalid);
        assertEquals(4, error.getRowIndex(), invalid);
      }
    }
  }

  @Test
  void parseURISparkTest() {
    String[] testData = {
      "https://nvidia.com/https&#://nvidia.com",
      "https://http://www.nvidia.com",
      // commented out until https://github.com/NVIDIA/cudf-spark/issues/10036 is fixed
      //"http://www.nvidia.com/object.php?object=ะก-Ð%9Fะฑ-ะฟ-ะกÑ%82Ñ%80ะตะปÑ%8Cะฝะฐ-Ñ%83ะป-Ð%97ะฐะฒะพะดÑ%81ะบะฐÑ%8F.htm",
      "http://www.nvidia.com/object.php?object=ะก-Ðะฑ-ะฟ-ะกÑÑะตะปÑ%20ะฝะฐ-Ñะป-ÐะฐะฒะพะดÑะบะฐÑ.htm",
      "filesystemmagicthing://bob.yaml",
      "nvidia.com:8080",
      "http://thisisinvalid.data/due/to-the_character%s/inside*the#url`~",
      "file:/absolute/path",
      "//www.nvidia.com",
      "#bob",
      "#this%doesnt#make//sense://to/me",
      "HTTP:&bob",
      "/absolute/path",
      "http://%77%77%77.%4EV%49%44%49%41.com",
      "https:://broken.url",
      "https://www.nvidia.com/q/This%20is%20a%20query",
      "http:/www.nvidia.com",
      "http://:www.nvidia.com/",
      "http:///nvidia.com/q",
      "https://www.nvidia.com:8080/q",
      "https://www.nvidia.com#8080",
      "file://path/to/cool/file",
      "http//www.nvidia.com/q",
      "http://?",
      "http://#",
      "http://??",
      "http://??/",
      "http://user:pass@host/file;param?query;p2",
      "http://foo.bar/abc/\\\\\\http://foo.bar/abc.gif\\\\\\",
      "nvidia.com:8100/servlet/impc.DisplayCredits?primekey_in=2000041100:05:14115240636",
      "https://nvidia.com/2Ru15Ss ",
      "http://www.nvidia.com/xmlrpc//##",
      "www.nvidia.com:8080/expert/sciPublication.jsp?ExpertId=1746&lenList=all",
      "www.nvidia.com:8080/hrcxtf/view?docId=ead/00073.xml&query=T.%20E.%20Lawrence&query-join=and",
      "www.nvidia.com:81/Free.fr/L7D9qw9X4S-aC0&amp;D4X0/Panels&amp;solutionId=0X54a/cCdyncharset=UTF-8&amp;t=01wx58Tab&amp;ps=solution/ccmd=_help&amp;locale0X1&amp;countrycode=MA/",
      "http://www.nvidia.com/tags.php?%2F88\323\351\300ึณวน\331\315\370%2F",
      "http://www.nvidia.com//wp-admin/includes/index.html#9389#123",
      "http://[1:2:3:4:5:6:7::]",
      "http://[::2:3:4:5:6:7:8]",
      "http://[fe80::7:8%eth0]",
      "http://[fe80::7:8%1]",
      "http://www.nvidia.com/picshow.asp?id=106&mnid=5080&classname=\271\253ืฐฦช",
      "http://-.~_!$&'()*+,;=:%40:80%2f::::::@nvidia.com:443",
      "http://userid:password@nvidia.com:8080/",
      "https://www.nvidia.com/path?param0=1&param2=3&param4=5%206",
      "https:// /?params=5&cloth=0&metal=1",
      "https://[2001:db8::2:1]:443/parms/in/the/uri?a=b",
      "https://[::1]/?invalid=param&f„⁈.=7",
      "https://[::1]/?invalid=param&~.=!@&^",
      "userinfo@www.nvidia.com/path?query=1#Ref",
      "",
      null,
      "https://www.nvidia.com/?cat=12",
      "www.nvidia.com/vote.php?pid=50",
      "https://www.nvidia.com/vote.php?=50",
      "https://www.nvidia.com/vote.php?query=50"
    };

      String[] queries = {
        "a",
        "h",
        // commented out until https://github.com/NVIDIA/cudf-spark/issues/10036 is fixed
        //"object",
        "object",
        "a",
        "h",
        "a",
        "f",
        "g",
        "a",
        "a",
        "f",
        "g",
        "a",
        "a",
        "b",
        "a",
        "",
        "a",
        "a",
        "a",
        "a",
        "b",
        "a",
        "q",
        "b",
        "a",
        "query",
        "a",
        "primekey_in",
        "a",
        "q",
        "ExpertId",
        "query",
        "solutionId",
        "f",
        "param",
        "",
        "q",
        "a",
        "f",
        "mnid=5080",
        "f",
        "a",
        "param4",
        "cloth",
        "a",
        "invalid",
        "invalid",
        "query",
        "a",
        "f",
        "query",
        "query",
        "",
        ""
      };

    testProtocol(testData);
    testHost(testData);
    testQuery(testData);
    testQuery(testData, "query");
    testQuery(testData, queries);
    testPath(testData);
  }

  @Test
  void parseURIUTF8Test() {
    String[] testData = {
      "http://host/p?q=a\u2029b",
      "http://host/a\u2029b",
      "http://host/a%E2%80%A9b",
      "https:// /path/to/file",
      "https://nvidia.com/%4EV%49%44%49%41",
      "http://%77%77%77.%4EV%49%44%49%41.com",
      "http://✪↩d⁚f„⁈.ws/123"};

    testProtocol(testData);
    testHost(testData);
    testQuery(testData);
    testQuery(testData, "query");
    testPath(testData);
  }

  @Test
  void parseURIIP4Test() {
    String[] testData = {
      "https://192.168.1.100/",
      "https://192.168.1.100:8443/",
      "https://192.168.1.100.5/",
      "https://192.168.1/",
      "https://280.100.1.1/",
      "https://182.168..100/path/to/file"};

    testProtocol(testData);
    testHost(testData);
    testQuery(testData);
    testQuery(testData, "query");
    testPath(testData);
  }

  @Test
  void parseURIIP6Test() {
    String[] testData = {
      "https://[fe80::]",
      "https://[2001:0db8:85a3:0000:0000:8a2e:0370:7334]",
      "https://[2001:0DB8:85A3:0000:0000:8A2E:0370:7334]",
      "https://[2001:db8::1:0]",
      "http://[2001:db8::2:1]",
      "https://[::1]",
      "https://[2001:db8:85a3:8d3:1319:8a2e:370:7348]:443",
      "https://[2001:db8:3333:4444:5555:6666:1.2.3.4]/path/to/file",
      "https://[2001:db8:3333:4444:5555:6666:7777:8888:1.2.3.4]/path/to/file",
      "https://[::db8:3333:4444:5555:6666:1.2.3.4]/path/to/file]",
      "https://[2001:db8:85a3:8d3:1319:8a2e:370:7348]:443",
      "https://[2001:]db8:85a3:8d3:1319:8a2e:370:7348/",
      "https://[][][][]nvidia.com/",
      "https://[2001:db8:85a3:8d3:1319:8a2e:370:7348:2001:db8:85a3]/path",
      "http://[1:2:3:4:5:6:7::]",
      "http://[::2:3:4:5:6:7:8]",
      "http://[fe80::7:8%eth0]",
      "http://[fe80::7:8%1]",
      "http://user@[1%eth0]/p",
      "http://user@[1:2:3:4:5:6:7%eth0]/p",
      "http://user@[1:2:3:4:5:6:7:8%eth0]/p",
      "http://user@[1:2:3:4:5:6:7::8%eth0]/p",
      "http://user@[::1%eth0]/p",
      "http://user@[::ffff:192.0.2.1%eth0]/p",
      "http://user@[::ffff:192.0.2%eth0]/p",
      "http://user@[fe80::1%]/p",
    };
    
    testProtocol(testData);
    testHost(testData);
    testQuery(testData);
    testQuery(testData, "query");
    testPath(testData);
  }
}
